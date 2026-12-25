"""One offline Community-1 worker. The NAS never authors ASR or analysis.

Only the paired processing host can deposit verified, bounded mono FLAC work.
The isolated worker sees a spool and read-only model cache, not the archive,
credentials, application database, or network.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, BinaryIO

MAX_SECONDS = 3 * 3600
# Two scheduled two-hour refreshes plus seam overlap. Count the whole
# in-flight clip, even when part is already processed. No second model.
MAX_PAIR_SECONDS = 4 * 3600 + 15 * 60
MAX_BYTES = 320 * 1024 * 1024
MAX_WAIT = 75 * 60
ROUTE = "/api/lan/v1/speakers/"
PROFILE = "community-1:2:8:v1"
_lock = threading.Lock()


@dataclass(frozen=True)
class PreparedSpeakers:
    audio_sha256: str
    offset: float
    elapsed: float
    turns: list
    accepted_at: float = 0
    worker_started_at: float = 0
    worker_finished_at: float = 0
    collected_at: float = 0

    def metadata(self) -> dict:
        result = {"execution": "nas-cpu", "elapsed_seconds": self.elapsed}
        if self.accepted_at:
            result.update(offered_at=self.accepted_at, collected_at=self.collected_at)
        if 0 < self.worker_started_at <= self.worker_finished_at:
            result.update(worker_started_at=self.worker_started_at, worker_finished_at=self.worker_finished_at)
        return result


def _marker(audio: Path) -> Path:
    return audio.parent / "transcripts" / f".{audio.stem}.speaker-job"


def pending(audio: Path, *, include_expired: bool = False) -> dict | None:
    """Keep the offered recording stable across scheduler turns, not the raw downloads."""
    try:
        data = json.loads(_marker(audio).read_bytes())
        stat = audio.stat()
        if (isinstance(data, dict) and data.get("state") == "running"
                and data["stamp"] == [stat.st_size, stat.st_mtime_ns]
                and (include_expired or 0 <= time.time() - data["started"] <= MAX_WAIT)):
            return data
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return None


def _verified_result(result: dict, job: dict) -> PreparedSpeakers:
    from .transcription import SpeakerTurn
    duration = float(result["duration"])
    elapsed = float(result["elapsed"])
    if (result["profile"] != PROFILE or result["sha256"] != job["sha256"]
            or not 0 < duration <= MAX_SECONDS or duration != job["duration"]
            or not 0 < elapsed <= MAX_WAIT or len(result["turns"]) > 100000):
        raise ValueError("Mismatched speaker result.")
    turns = []
    for row in result["turns"]:
        turn = SpeakerTurn(**row)
        if (not 0 <= turn.start < turn.end <= duration + .1
                or not re.fullmatch(r"SPEAKER_[0-9]{2}", turn.speaker)
                or (turns and turn.start < turns[-1].start)):
            raise ValueError("Invalid speaker times or labels.")
        turns.append(turn)
    return PreparedSpeakers(job["audio"], job["offset"], elapsed, turns,
                            job.get("started", 0), float(result.get("worker_started_at", 0)),
                            float(result.get("worker_finished_at", 0)), time.time())


def _capacity(status: dict) -> float:
    if status["state"] == "available":
        return MAX_SECONDS
    if status["state"] == "busy":
        return min(float(status.get("queue_seconds", 0)), MAX_SECONDS)
    return 0


def _poll(session: Any, endpoint: str, digest: str, *, probe: bool = False) -> dict:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("Invalid clip ID.")
    with session.get(endpoint + digest + ("?ready=1" if probe else ""),
                     timeout=(0.5, 1) if probe else (1, 3), allow_redirects=False,
                     stream=True) as response:
        limit = 2048 if probe else 8_000_000
        if response.status_code != 200 or not 0 < int(response.headers.get("Content-Length", 0)) <= limit:
            raise ValueError("Unavailable worker.")
        data = response.json()
        if not isinstance(data, dict) or data.get("profile") != PROFILE or data.get("sha256") != digest:
            raise ValueError("Unpaired worker.")
        return data


def _waiting_clips(jobs: list[dict]):
    for row in jobs:
        if row.get("status") != "waiting_processing" or row.get("control"):
            continue
        scope = row.get("scope") or {}
        feed = str(scope.get("feed_id"))
        if row.get("owner") == "desktop" and scope.get("start_date") == scope.get("end_date"):
            yield feed, str(scope.get("start_date"))
        elif row.get("owner") == "master":
            estimate = (row.get("scope_progress") or {}).get("estimate") or {}
            for stage in estimate.get("stages", []):
                if stage.get("stage") == "nas_speakers":
                    yield feed, str(stage.get("day"))


def ready_day(root: Path, jobs: list[dict], url: str, key: str) -> tuple[str, str]:
    """A local scheduler hint only. Never claim work or accept labels from a probe."""
    import requests
    from .lan_sync import normalize_peer_url

    if not url:
        return "", ""
    try:
        with requests.Session() as session:
            session.trust_env = False
            if key:
                session.headers["X-Radio-Archive-LAN-Key"] = key
            checked = 0
            for feed, date in _waiting_clips(jobs):
                if not re.fullmatch(r"[0-9]+", feed) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", date):
                    continue
                day = date.replace("-", "")
                audio = root / feed / day / f"combined_{feed}_{day}.mp3"
                if audio.resolve() != audio or _marker(audio).resolve() != _marker(audio):
                    continue
                job = pending(audio)
                if not job:
                    continue
                result = _poll(session, normalize_peer_url(url) + ROUTE, job["sha256"], probe=True)
                if result["state"] in {"complete", "failed"}:
                    return feed, date
                checked += 1
                if checked == 2:  # the bounded NAS pair
                    break
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, requests.RequestException):
        pass  # Normal scheduler retry/overflow remains authoritative.
    return "", ""


def offer(audio: Path, checker: Any, url: str, key: str, *,
          collect_digest: str = "") -> PreparedSpeakers | str | None:
    """One short poll or transfer. Never hold a scheduling turn for inference."""
    import requests
    from .audio import find_ffmpeg
    from .lan_sync import normalize_peer_url
    from .transcription import _combined_source_signature, _speech_prefix, stable_file_sha256

    marker = _marker(audio)
    # A timed-out job must not be admitted again under a fresh deadline.
    job = pending(audio, include_expired=True)
    if collect_digest and (not job or job.get("sha256") != collect_digest):
        return None
    try:
        endpoint = normalize_peer_url(url) + ROUTE
        with requests.Session() as session:
            session.trust_env = False
            if key:
                session.headers["X-Radio-Archive-LAN-Key"] = key

            def poll(digest: str) -> dict:
                return _poll(session, endpoint, digest)

            if job:
                if not re.fullmatch(r"[0-9a-f]{64}", job["sha256"]):
                    return None
                result = poll(job["sha256"])
                if result["state"] == "running":
                    return "pending" if 0 <= time.time() - job["started"] <= MAX_WAIT else None
                if result["state"] == "complete" and job["audio"] == stable_file_sha256(audio):
                    return _verified_result(result, job)
                return None
            slot = poll("0" * 64)
            capacity = _capacity(slot)
            # Prefer the low-power worker when free. If a second clip would
            # queue behind substantial work, use idle CUDA before uploading.
            # Never migrate a clip already offered, even after a restart.
            if (slot["state"] == "busy" and slot.get("wait_seconds", 0) >= 60
                    and checker.diarization_device in {"auto", "cuda"}):
                from .workflow_eta import gpu_sample
                gpu = gpu_sample(checker.device_index)
                if gpu and gpu["load_pct"] < 35 and gpu["free_mib"] >= 8192:
                    return None
            if not capacity:
                return None
            signature = _combined_source_signature(audio)
            if not signature:
                return None
            transcript = audio.parent / "transcripts" / f"{audio.stem}.json"
            prefix = _speech_prefix(transcript, signature, checker.processing_fingerprint)
            offset = prefix.offset if prefix else 0.0
            end = signature["sources"][-1]
            if end["combined_start_seconds"] + end["trimmed_duration_seconds"] - offset > capacity:
                return None
            with tempfile.TemporaryDirectory(prefix="nas-speakers-") as work:
                clip = Path(work) / "input.flac"
                stamp = audio.stat()
                subprocess.run([
                    str(find_ffmpeg()), "-nostdin", "-loglevel", "error", "-ss", str(offset),
                    "-i", str(audio), "-vn", "-ac", "1", "-ar", "16000", str(clip),
                ], check=True, timeout=90, capture_output=True)
                if not 0 < clip.stat().st_size <= MAX_BYTES:
                    return None
                digest = stable_file_sha256(clip)
                with clip.open("rb") as f:
                    duration = _duration(f.read(26))
                job = dict(sha256=digest, audio=stable_file_sha256(audio), offset=offset,
                           stamp=[stamp.st_size, stamp.st_mtime_ns], duration=duration,
                           worker_rate=slot.get("worker_rate"), queue_wait=slot.get("wait_seconds", 0),
                           started=time.time(), state="running")
                if job["stamp"] != [audio.stat().st_size, audio.stat().st_mtime_ns]:
                    return None
                result = poll(digest)
                if duration <= _capacity(result):
                    with clip.open("rb") as f, session.post(
                        endpoint + digest, data=f, headers={"Content-Type": "audio/flac"},
                        timeout=(3, 15), allow_redirects=False,
                    ) as response:
                        if response.status_code != 200:
                            return None
                        result = response.json()
                if result["state"] == "complete":
                    return _verified_result(result, job)
                if result["state"] == "running" and result["sha256"] == digest:
                    marker.parent.mkdir(exist_ok=True)
                    _write(marker, job)
                    return "pending"
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, subprocess.SubprocessError,
            requests.RequestException):
        return None
    return None


def finish(audio: Path) -> None:
    if _marker(audio).is_file():
        _write(_marker(audio), {"state": "finished"})


def _write(path: Path, data: dict[str, Any]) -> None:
    pending = path.with_suffix(".partial")
    pending.write_text(json.dumps(data, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    pending.replace(path)


def _duration(header: bytes) -> float:
    # STREAMINFO, 16 kHz mono, with a declared sample count.
    if (len(header) < 26 or header[:4] != b"fLaC" or header[4] & 127
            or int.from_bytes(header[5:8], "big") != 34):
        raise ValueError("Invalid lossless clip.")
    field = int.from_bytes(header[18:26], "big")
    duration = (field & ((1 << 36) - 1)) / 16000
    if field >> 44 != 16000 or (field >> 41) & 7 or not 0 < duration <= MAX_SECONDS:
        raise ValueError("Unsupported speech clip.")
    return duration


def status(root: Path, digest: str, *, probe: bool = False) -> dict[str, Any]:
    if not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("Invalid clip ID.")
    result = root / f"{digest}.json"
    if probe:
        # Publication is atomic. The consumer still retrieves and validates the
        # full result (including terminal failures) before deciding on overflow.
        return {"profile": PROFILE, "sha256": digest,
                "state": "complete" if result.is_file() and not result.is_symlink() else "running"}
    if result.is_file() and not result.is_symlink():
        return json.loads(result.read_bytes())
    heartbeat = root / "heartbeat"
    info: dict[str, Any] = {"state": "available", "profile": PROFILE, "sha256": digest}
    speed = root / "speed"
    if speed.is_file() and not speed.is_symlink():
        try:
            rate = float(json.loads(speed.read_bytes())["seconds_per_audio_second"])
            if 0 < rate < 1:
                info["worker_rate"] = rate
        except (OSError, ValueError, TypeError, KeyError):
            pass
    if not heartbeat.exists() or time.time() - heartbeat.stat().st_mtime > 45:
        info["state"] = "offline"
    elif clips := list(root.glob("*.flac")):
        if (root / f"{digest}.flac") in clips:
            info["state"] = "running"
        elif len(clips) > 1:
            info["state"] = "queued"
        else:
            info["state"] = "busy"
            try:
                active = clips[0]
                if not active.is_symlink() and 0 <= time.time() - active.stat().st_mtime < MAX_WAIT:
                    with active.open("rb") as src:
                        seconds = _duration(src.read(26))
                    info["queue_seconds"] = MAX_PAIR_SECONDS - seconds
                    if "worker_rate" in info:
                        age = time.time() - active.stat().st_mtime
                        info["wait_seconds"] = max(0, round(seconds * info["worker_rate"] - age))
            except (OSError, ValueError):
                # Occupied or changing under us: prefer desktop overflow.
                pass
    return info


def submit(root: Path, digest: str, stream: BinaryIO, length: int) -> dict[str, Any]:
    if not 0 < length <= MAX_BYTES:
        raise ValueError("Invalid clip size.")
    if not _lock.acquire(blocking=False):
        return {"state": "busy"}
    try:
        current = status(root, digest)
        capacity = _capacity(current)
        if not capacity:
            return current
        with tempfile.TemporaryDirectory(dir=root) as scratch:
            path = Path(scratch) / "upload"
            check = hashlib.sha256()
            with path.open("xb") as out:
                while length:
                    chunk = stream.read(min(length, 256 * 1024))
                    if not chunk:
                        raise ValueError("Incomplete speech clip.")
                    check.update(chunk)
                    out.write(chunk)
                    length -= len(chunk)
            if check.hexdigest() != digest:
                raise ValueError("Speech clip changed in transit.")
            with path.open("rb") as clip:
                if _duration(clip.read(26)) > capacity:
                    return {"state": "busy"}
            path.replace(root / f"{digest}.flac")
        return {"state": "running", "profile": PROFILE, "sha256": digest}
    finally:
        _lock.release()


class _ActiveSpeakerEmbedding:
    """WeSpeaker TSTP: a zero-weight row always pools to zero statistics.

    Preserve the network's actual post-pooling bias for those rows. Every
    nonempty mask (even one frame) still goes through the original model.
    """
    def __init__(self, embedding):
        self.embedding = embedding
        self.empty = None

    def __getattr__(self, name):
        return getattr(self.embedding, name)

    def _embed(self, waveforms, masks):
        """Reuse identical adjacent crops, never the speaker-specific pooling."""
        import torch

        # Community-1 supplies each chunk once per local speaker. Only
        # equal samples may share the filter bank and ResNet frame pass.
        keep = [0]
        expand = [0]
        for i in range(1, len(waveforms)):
            if not torch.equal(waveforms[i - 1], waveforms[i]):
                keep.append(i)
            expand.append(len(keep) - 1)
        device = self.embedding.device
        # With 10 s crops the CUDA layer-3 convolution can request >8 GiB
        # of temporary storage at 8–28 rows. Bound just the frame pass;
        # speaker-specific pooling still sees the full original batch.
        split = device.type == "cuda" and len(keep) > 7
        if not split and len(keep) == len(waveforms):
            return self.embedding(waveforms, masks=masks)
        with torch.inference_mode():
            model = self.embedding.model_
            crops = waveforms[keep].to(device)
            if split:
                frames = torch.cat([model.forward_frames(part) for part in crops.split(7)])
            else:
                frames = model.forward_frames(crops)
            return model.forward_embedding(frames[expand], weights=masks.to(device)).cpu().numpy()

    def __call__(self, waveforms, masks=None):
        import numpy as np
        if (masks is None or masks.ndim != 2 or masks.device.type != "cpu"
                or waveforms.device.type != "cpu" or not len(waveforms)):
            return self.embedding(waveforms, masks=masks)
        active = masks.ne(0).any(dim=1)
        rows = active.numpy()
        if rows.all():
            return self._embed(waveforms, masks)
        if self.empty is None:
            i = int(np.flatnonzero(~rows)[0])
            self.empty = self.embedding(waveforms[i:i+1], masks=masks[i:i+1])[0]
        output = np.broadcast_to(self.empty, (len(rows), len(self.empty))).copy()
        if rows.any():
            output[rows] = self._embed(waveforms[active], masks[active])
        return output


def optimize_community_embeddings(pipeline) -> None:
    """Share frame work on the desktop and NAS, only for the verified model."""
    from importlib.metadata import PackageNotFoundError, version

    embedding = getattr(pipeline, "_embedding", None)
    if isinstance(embedding, _ActiveSpeakerEmbedding):
        return
    model = getattr(embedding, "model_", None)
    pool = getattr(getattr(model, "resnet", None), "pool", None)
    try:
        if version("pyannote.audio") != "4.0.7":
            return
    except PackageNotFoundError:
        return
    device = getattr(getattr(embedding, "device", None), "type", None)
    if (type(model).__name__ == "WeSpeakerResNet34"
            and type(pool).__name__ == "TSTP" and not model.training
            and device in {"cpu", "cuda"}
            and getattr(getattr(model, "hparams", None), "dither", None) == 0
            and callable(getattr(model, "forward_frames", None))
            and callable(getattr(model, "forward_embedding", None))):
        import torch

        # Keep FP32 and the original speaker masks. Favor the convolution
        # layout optimized by oneDNN on CPU.
        if device == "cpu" and torch.backends.mkldnn.is_available():
            model.resnet.to(memory_format=torch.channels_last)
        object.__setattr__(pipeline, "_embedding", _ActiveSpeakerEmbedding(embedding))


def run_worker(root: Path) -> None:
    from dataclasses import asdict
    from .transcription import LocalTranscriber, stable_file_sha256

    def heartbeat() -> None:
        while True:
            (root / "heartbeat").touch()
            time.sleep(10)

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
    engine = LocalTranscriber(
        model_name="turbo", device="cpu", diarize=True, diarization_device="cpu",
        min_speakers=2, max_speakers=8, load_asr=False, batch_size=8,
    )
    threading.Thread(target=heartbeat, daemon=True).start()
    while True:
        path = min(root.glob("*.flac"), key=lambda p: p.lstat().st_mtime_ns, default=None)
        if path is None:
            time.sleep(2)
            continue
        digest = path.stem
        if path.is_symlink() or not re.fullmatch("[a-f0-9]{64}", digest):
            raise ValueError("Unsafe speech spool entry.")
        target = root / f"{digest}.json"
        if target.is_file():
            # Only the staged transfer is transient; never touch source audio.
            path.unlink()
            continue
        started = time.monotonic()
        result = {"sha256": digest, "profile": PROFILE, "worker_started_at": time.time()}
        try:
            if stable_file_sha256(path) != digest:
                raise ValueError("Input digest mismatch.")
            with path.open("rb") as clip:
                duration = _duration(clip.read(26))
            with tempfile.TemporaryDirectory(dir=root) as work:
                source = Path(work) / path.name
                os.link(path, source)
                turns = engine._diarize(source)
            result.update(state="complete", duration=duration,
                          worker_finished_at=time.time(),
                          turns=[asdict(turn) for turn in turns],
                          elapsed=round(time.monotonic() - started, 2))
            _write(target, result)
            if duration >= 60:
                try:
                    _write(root / "speed", {"seconds_per_audio_second": result["elapsed"] / duration})
                except OSError:
                    pass  # Timing cannot invalidate an already delivered result.
            print(f"Completed {duration:.1f}s in {result['elapsed']}s ({len(turns)} turns)", flush=True)
        except Exception as exc:
            print(f"Desktop fallback: {type(exc).__name__}", flush=True)
            _write(target, {"state": "failed", "profile": PROFILE, "sha256": digest})


if __name__ == "__main__":
    run_worker(Path(os.environ["BROADCASTIFY_SPEAKER_SPOOL"]).resolve(strict=True))
