from __future__ import annotations

import shutil
import subprocess
import tempfile
import os
import json
import re
import math
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .workfiles import work_file_owner_token
from .workflow_eta import measure, skip_sample


class AudioCombineError(RuntimeError):
    pass


class AudioClipError(RuntimeError):
    pass


COMBINED_PUBLISH_ATTEMPTS = 20
COMBINED_PUBLISH_RETRY_SECONDS = 0.1


_EVIDENCE_WORD = re.compile(r"[a-z0-9]+")
_EVIDENCE_STOP_WORDS = {
    "about",
    "after",
    "again",
    "been",
    "before",
    "being",
    "from",
    "have",
    "into",
    "near",
    "report",
    "reported",
    "that",
    "their",
    "there",
    "they",
    "this",
    "units",
    "were",
    "with",
}


_DLL_DIRECTORY_HANDLES: list[object] = []
MANIFEST_TIMELINE_VERSION = 2


def _winget_ffmpeg_bin_directories() -> list[Path]:
    local_app_data = os.getenv("LOCALAPPDATA")
    if not local_app_data:
        return []
    package_root = Path(local_app_data) / "Microsoft" / "WinGet" / "Packages"
    patterns = (
        "Gyan.FFmpeg.Shared_*/*/bin",
        "Gyan.FFmpeg_*/*/bin",
    )
    directories: list[Path] = []
    for pattern in patterns:
        try:
            candidates = package_root.glob(pattern)
            for candidate in candidates:
                try:
                    if candidate.is_dir():
                        directories.append(candidate)
                except OSError:
                    continue
        except OSError:
            # Sandboxed workers and locked-down service accounts may not be
            # allowed to enumerate another process's WinGet package cache.
            continue
    return directories


def configure_ffmpeg_runtime() -> None:
    """Expose FFmpeg shared DLLs to TorchCodec in an existing process."""
    if os.name != "nt":
        return
    for bin_directory in _winget_ffmpeg_bin_directories():
        if not any(bin_directory.glob("avcodec-*.dll")):
            continue
        value = str(bin_directory)
        path_parts = os.environ.get("PATH", "").split(os.pathsep)
        if value not in path_parts:
            os.environ["PATH"] = value + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            _DLL_DIRECTORY_HANDLES.append(os.add_dll_directory(value))
        break


def find_ffmpeg() -> str | None:
    configured = os.getenv("FFMPEG_PATH")
    if configured and Path(configured).is_file():
        return configured

    discovered = shutil.which("ffmpeg")
    if discovered:
        return discovered

    # WinGet updates the user's PATH, but an already-running desktop app does
    # not see that change until restart. Find Gyan.FFmpeg in its stable WinGet
    # package root so combining works immediately after setup.
    for bin_directory in _winget_ffmpeg_bin_directories():
        candidate = bin_directory / "ffmpeg.exe"
        if candidate.is_file():
            return str(candidate)
    return None


def _evidence_keywords(value: object) -> set[str]:
    return {
        word
        for word in _EVIDENCE_WORD.findall(str(value or "").lower())
        if len(word) >= 3 and word not in _EVIDENCE_STOP_WORDS
    }


def select_incident_evidence_window(
    incident: Mapping[str, Any],
    *,
    context_before_seconds: float = 8.0,
    context_after_seconds: float = 12.0,
    maximum_duration_seconds: float = 120.0,
) -> tuple[float, float]:
    """Choose a compact window around the citation that best explains an incident.

    Incident extraction can cite follow-up traffic many minutes after the first
    dispatch. Using the full minimum-to-maximum citation span either creates an
    oversized clip or leaves the useful citation outside it. Prefer the cited
    transcript segment with the strongest title/summary/location overlap, then
    add a small amount of radio context around that exact segment.
    """

    evidence: list[tuple[float, float, str]] = []
    for raw in incident.get("evidence", []):
        if not isinstance(raw, Mapping):
            continue
        try:
            start = max(0.0, float(raw.get("start_seconds", 0.0)))
            end = max(start + 0.001, float(raw.get("end_seconds", start)))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(start) or not math.isfinite(end):
            continue
        evidence.append((start, end, str(raw.get("text") or "").strip()))

    if evidence:
        title_words = _evidence_keywords(incident.get("title"))
        summary_words = _evidence_keywords(incident.get("summary"))
        location_words = _evidence_keywords(incident.get("location"))

        def relevance(segment: tuple[float, float, str]) -> tuple[int, int, int, float]:
            words = _evidence_keywords(segment[2])
            weighted_overlap = (
                3 * len(words & title_words)
                + len(words & summary_words)
                + 4 * len(words & location_words)
            )
            all_overlap = len(words & (title_words | summary_words | location_words))
            # Prefer the earlier citation only when its descriptive value ties.
            return weighted_overlap, all_overlap, len(words), -segment[0]

        anchor_start, anchor_end, _ = max(evidence, key=relevance)
    else:
        try:
            anchor_start = max(0.0, float(incident.get("start_seconds", 0.0)))
            anchor_end = max(
                anchor_start + 1.0,
                float(incident.get("end_seconds", anchor_start + 1.0)),
            )
        except (TypeError, ValueError):
            anchor_start, anchor_end = 0.0, 1.0

    start = max(0.0, anchor_start - max(0.0, context_before_seconds))
    end = max(start + 1.0, anchor_end + max(0.0, context_after_seconds))
    return start, min(end, start + max(1.0, maximum_duration_seconds))


def select_incident_context_window(
    incident: Mapping[str, Any],
    *,
    preceding_seconds: float = 300.0,
    following_seconds: float = 60.0,
    maximum_duration_seconds: float = 480.0,
) -> tuple[float, float]:
    """Return optional surrounding radio traffic without calling it cited evidence.

    The compact evidence clip remains the auditable citation. This wider window
    is useful when an extraction cites a recovery or disposition several minutes
    after the initial dispatch, as often happens in scanner traffic.
    """

    evidence_start, evidence_end = select_incident_evidence_window(incident)
    start = max(0.0, evidence_start - max(0.0, preceding_seconds))
    end = max(evidence_end, evidence_end + max(0.0, following_seconds))
    if end - start > max(1.0, maximum_duration_seconds):
        start = max(0.0, end - max(1.0, maximum_duration_seconds))
    return start, end


def list_source_mp3s(directory: str | Path) -> list[Path]:
    root = Path(directory)
    return sorted(
        path
        for path in root.glob("*.mp3")
        if not path.name.lower().startswith("combined_")
    )


def archive_start_from_filename(path: str | Path) -> datetime | None:
    match = re.match(r"^(\d{12})-", Path(path).name)
    if not match:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d%H%M")
    except ValueError:
        return None


def combined_output_is_current(
    output: Path, manifest_path: Path, source_files: Sequence[Path | os.DirEntry[str]]
) -> bool:
    if not output.is_file() or output.stat().st_size == 0 or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = [str(value["source_file"]) for value in manifest["sources"]]
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False
    if recorded != [value.name for value in source_files]:
        return False
    output_mtime = min(output.stat().st_mtime, manifest_path.stat().st_mtime)
    return all(value.stat().st_mtime <= output_mtime for value in source_files)


def _probe_audio_duration(source: Path, ffmpeg: str) -> float:
    ffmpeg_path = Path(ffmpeg)
    sibling_name = "ffprobe.exe" if ffmpeg_path.suffix.lower() == ".exe" else "ffprobe"
    sibling = ffmpeg_path.with_name(sibling_name)
    ffprobe = str(sibling) if sibling.is_file() else shutil.which("ffprobe")
    if not ffprobe:
        raise AudioCombineError(
            f"FFprobe was not found; the timeline duration of {source.name} cannot be measured."
        )
    process = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(source),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        duration = float(process.stdout.strip())
    except (AttributeError, TypeError, ValueError) as exc:
        raise AudioCombineError(
            process.stderr.strip() or f"FFprobe could not measure {source.name}."
        ) from exc
    if process.returncode != 0 or not math.isfinite(duration) or duration <= 0:
        raise AudioCombineError(
            process.stderr.strip() or f"FFprobe returned an invalid duration for {source.name}."
        )
    return duration


def _source_durations(
    files: list[Path], source_starts: list[datetime | None], ffmpeg: str
) -> tuple[list[float | None], list[float]]:
    trim_durations: list[float | None] = []
    timeline_durations: list[float] = []
    for index, (source, source_start) in enumerate(zip(files, source_starts)):
        next_start = source_starts[index + 1] if index + 1 < len(files) else None
        interval = (
            (next_start - source_start).total_seconds()
            if source_start is not None and next_start is not None
            else None
        )
        # Normal archives are approximately 30 minutes. Trim small encoder
        # overlaps, but do not stretch a file across a genuine feed outage.
        trim_duration = interval if interval is not None and 0 < interval <= 2_700 else None
        trim_durations.append(trim_duration)
        timeline_durations.append(
            trim_duration
            if trim_duration is not None
            else _probe_audio_duration(source, ffmpeg)
        )
    return trim_durations, timeline_durations


def _write_manifest(
    manifest_path: Path,
    output: Path,
    feed_id: str,
    archive_date: date,
    files: list[Path],
    source_starts: list[datetime | None],
    trim_durations: list[float | None],
    timeline_durations: list[float],
    feed_name: str = "",
) -> None:
    combined_offset = 0.0
    manifest_sources: list[dict[str, object]] = []
    for source, source_start, trim_duration, timeline_duration in zip(
        files, source_starts, trim_durations, timeline_durations
    ):
        manifest_sources.append(
            {
                "source_file": source.name,
                "archive_start": source_start.isoformat() if source_start else None,
                "combined_start_seconds": combined_offset,
                "trimmed_duration_seconds": timeline_duration,
                "duration_source": (
                    "archive_interval" if trim_duration is not None else "media_probe"
                ),
            }
        )
        combined_offset += timeline_duration
    payload: dict[str, object] = {
        "timeline_version": MANIFEST_TIMELINE_VERSION,
        "feed_id": feed_id,
        "archive_date": archive_date.isoformat(),
        "combined_file": output.name,
        "sources": manifest_sources,
    }
    if normalized_name := str(feed_name or "").strip():
        payload["feed_name"] = normalized_name
    _write_manifest_payload(manifest_path, payload)


def _write_manifest_payload(manifest_path: Path, payload: dict[str, object]) -> None:
    partial = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(partial, manifest_path)


def _publish_combined_audio(partial: Path, output: Path) -> None:
    """Atomically publish a refreshed recording after short-lived readers close."""

    for attempt in range(COMBINED_PUBLISH_ATTEMPTS):
        try:
            os.replace(partial, output)
            return
        except PermissionError as exc:
            if attempt + 1 >= COMBINED_PUBLISH_ATTEMPTS:
                raise AudioCombineError(
                    "The existing combined recording is still open in another "
                    "player. Stop playback and retry the archive job; the previous "
                    "recording was preserved."
                ) from exc
            time.sleep(COMBINED_PUBLISH_RETRY_SECONDS)


def _concat_source(source: Path) -> str:
    escaped = source.resolve().as_posix().replace("'", "'\\''")
    return f"file '{escaped}'\n"


def _encode_audio(
    ffmpeg: str, files: Sequence[Path], trims: Sequence[float | None],
    destination: Path, skip_samples: int = 0,
) -> None:
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".ffconcat", delete=False, encoding="utf-8", newline="\n"
    ) as plan:
        plan.write("ffconcat version 1.0\n")
        for source, duration in zip(files, trims):
            plan.write(_concat_source(source))
            if duration is not None:
                plan.write(f"outpoint {duration:.3f}\nduration {duration:.3f}\n")
    try:
        filters = f"atrim=start_sample={skip_samples}," if skip_samples else ""
        # Raw blocks have independent clocks. Always normalize their audio;
        # never concatenate provider streams directly for ASR or playback.
        process = subprocess.run(
            [
                ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", plan.name,
                "-map", "0:a:0", "-af", filters + "asetpts=N/SR/TB",
                "-ar", "16000", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "16k",
                "-y", str(destination),
            ],
            capture_output=True, text=True, check=False,
        )
        if process.returncode != 0:
            raise AudioCombineError(process.stderr.strip() or "FFmpeg failed to combine audio.")
        if not destination.is_file() or not destination.stat().st_size:
            raise AudioCombineError("FFmpeg did not produce a valid combined MP3.")
    finally:
        Path(plan.name).unlink(missing_ok=True)


# The growing-day fast path only accepts the exact MPEG-2 mono formats we
# produce and receive. A different encoder/tag layout just takes the normal
# path. An output frame is 576 samples at 16 kHz and 16 kbit/s.
_MP3_FRAME_BYTES = 72
_MP3_FRAME_SECONDS = 576 / 16_000
_MP3_HEADER_BYTES = 225  # 45 bytes of ID3 and the 180-byte FFmpeg Info frame


def _matching_join(old: Path, tail: Path, offset: int) -> int | None:
    """Find a frame-aligned overlap including both sides of the bit reservoir."""
    with old.open("rb") as a, tail.open("rb") as b:
        for handle in (a, b):
            header = handle.read(_MP3_HEADER_BYTES + 4)
            if header[58:62] != b"Info" or header[-4:] != b"\xff\xf3\x28\xc4":
                return None
        # Compare about one second at a time, allowing the encoder to
        # warm up. Place the seam inside identical encoded audio.
        frames = 32
        a.seek(_MP3_HEADER_BYTES + offset * _MP3_FRAME_BYTES)
        b.seek(_MP3_HEADER_BYTES)
        for start in range(0, 3_200, frames):
            block = b.read(frames * _MP3_FRAME_BYTES)
            if len(block) != frames * _MP3_FRAME_BYTES:
                return None
            if a.read(len(block)) == block:
                return start + frames // 2
    return None


def _joined_frames_match(
    old: Path, tail: Path, joined: Path, offset: int, seam: int,
) -> bool:
    """Check every packet: even one skipped or duplicated frame invalidates a seek."""
    if joined.stat().st_size != tail.stat().st_size + offset * _MP3_FRAME_BYTES:
        return False
    with joined.open("rb") as result:
        result.seek(_MP3_HEADER_BYTES)
        for source, start, length in (
            (old, 0, (offset + seam) * _MP3_FRAME_BYTES),
            (tail, seam, tail.stat().st_size - _MP3_HEADER_BYTES - seam * _MP3_FRAME_BYTES),
        ):
            with source.open("rb") as expected:
                expected.seek(_MP3_HEADER_BYTES + start * _MP3_FRAME_BYTES)
                while length > 0:
                    chunk = expected.read(min(length, 1024 * 1024))
                    if not chunk or chunk != result.read(len(chunk)):
                        return False
                    length -= len(chunk)
        return not result.read(1)


def _append_verified_audio(
    ffmpeg: str, files: list[Path], trims: list[float | None], output: Path, destination: Path,
) -> bool:
    """Encode only the changed tail of a previously transcribed recording."""
    from .transcription import stable_file_sha256

    transcript = output.parent / "transcripts" / f"{output.stem}.json"
    if not output.is_file() or not transcript.is_file():
        return False
    try:
        saved = json.loads(transcript.read_bytes())
        signature = saved["source_signature"]
        retained = signature["sources"]
        if (signature["combined_file"] != output.name
                or signature["timeline_version"] != MANIFEST_TIMELINE_VERSION
                or not 3 <= len(retained) < len(files)
                or saved["audio_sha256"] != stable_file_sha256(output)):
            return False
        # Re-encode the old last block because the next publication can
        # shorten it. Earlier gaps, repairs and nonstandard formats must
        # never shift the timeline of retained words or evidence clips.
        cut = len(retained) - 1
        frames = 0
        for i, previous in enumerate(retained):
            path, duration = files[i], trims[i]
            if (duration is None or duration < 180 or previous["source_file"] != path.name
                    or path.stat().st_size < duration * 2_000
                    or previous["source_sha256"] != stable_file_sha256(path)):
                return False
            with path.open("rb") as source:
                if source.read(4) not in (b"\xff\xf3\x20\xc4", b"\xff\xf3\x22\xc4"):
                    return False
            if i < cut:
                if previous["trimmed_duration_seconds"] != duration:
                    return False
                frames += math.ceil(duration * 22_050 / 576)

        # FFmpeg trims at packet boundaries. At 22050 -> 16000 Hz exactly
        # 441 input frames span 320 output frames. Start the tail on that
        # common clock; otherwise the resampler/encoder phases won't match.
        with tempfile.TemporaryDirectory(prefix="combine-tail-") as directory:
            tail = Path(directory) / "tail.mp3"
            # The MP3 bit reservoir can settle differently depending on the
            # starting signal. Probe short sections, 11.52 seconds apart on
            # the common clock, before encoding a potentially multi-hour tail.
            # All probes end inside the old last block (at least 180 s).
            for attempt in range(8):
                skip = (-frames % 441) + attempt * 441
                offset = (frames + skip) * 320 // 441
                probe_end = skip * 576 / 22_050 + 32
                _encode_audio(ffmpeg, [files[cut]], [probe_end], tail, skip * 576)
                if _matching_join(output, tail, offset) is not None:
                    break
            else:
                return False
            _encode_audio(ffmpeg, files[cut:], trims[cut:], tail, skip * 576)
            seam = _matching_join(output, tail, offset)
            if seam is None:
                return False
            plan = Path(directory) / "join.ffconcat"
            # Select the last included and first retained packet without
            # rounding a timestamp exactly on their shared boundary.
            plan.write_text(
                "ffconcat version 1.0\n"
                + _concat_source(output)
                + f"outpoint {(offset + seam) * _MP3_FRAME_SECONDS - 0.010:.6f}\n"
                + _concat_source(tail)
                + f"inpoint {seam * _MP3_FRAME_SECONDS + 0.001:.6f}\n",
                encoding="utf-8", newline="\n",
            )
            result = subprocess.run(
                [ffmpeg, "-nostdin", "-v", "error", "-xerror", "-f", "concat",
                 "-safe", "0", "-i", str(plan), "-map", "0:a:0", "-c:a", "copy",
                 "-y", str(destination)],
                capture_output=True, check=False,
            )
            return result.returncode == 0 and _joined_frames_match(output, tail, destination, offset, seam)
    except (OSError, ValueError, KeyError, TypeError, AudioCombineError):
        return False


def combine_mp3_files(directory, feed_id, archive_date, *, source_files=None,
                      delete_sources=False, feed_name=""):
    files = list(source_files) if source_files is not None else list_source_mp3s(Path(directory))
    units = sum(Path(p).stat().st_size for p in files if Path(p).is_file())
    with measure("combine", units, archive_date):
        return _combine_mp3_files(directory, feed_id, archive_date, source_files=files,
                                  delete_sources=delete_sources, feed_name=feed_name)


def _combine_mp3_files(
    directory: str | Path,
    feed_id: str,
    archive_date: date,
    source_files: Iterable[str | Path] | None = None,
    delete_sources: bool = False,
    feed_name: str = "",
) -> Path | None:
    root = Path(directory)
    files = sorted(Path(path) for path in (source_files or list_source_mp3s(root)))
    files = [path for path in files if path.exists() and path.suffix.lower() == ".mp3"]
    if not files:
        return None

    output = root / f"combined_{feed_id}_{archive_date.strftime('%Y%m%d')}.mp3"
    manifest_path = output.with_suffix(".manifest.json")
    source_starts = [archive_start_from_filename(path) for path in files]
    current = combined_output_is_current(output, manifest_path, files)
    if current:
        skip_sample()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Combined manifest must be a JSON object.")
            if int(manifest.get("timeline_version", 0)) >= MANIFEST_TIMELINE_VERSION:
                normalized_name = str(feed_name or "").strip()
                if normalized_name and str(manifest.get("feed_name") or "") != normalized_name:
                    manifest["feed_name"] = normalized_name
                    _write_manifest_payload(manifest_path, manifest)
                return output
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioCombineError("FFmpeg was not found on PATH.")
    trim_durations, timeline_durations = _source_durations(
        files, source_starts, ffmpeg
    )
    if current:
        # Older manifests omitted the real duration of the last block and of
        # blocks followed by a feed outage. Repair only the metadata; the
        # continuously re-encoded MP3 itself is already correct.
        _write_manifest(
            manifest_path,
            output,
            feed_id,
            archive_date,
            files,
            source_starts,
            trim_durations,
            timeline_durations,
            feed_name,
        )
        return output

    partial_output: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            # Include the worker PID so a concurrent Library refresh can
            # distinguish a slow active combine from an abandoned partial.
            prefix=(
                f".{output.stem}.{work_file_owner_token()}."
                f"{os.getpid()}."
            ),
            suffix=f".part{output.suffix}",
            dir=root,
            delete=False,
        ) as temporary_output:
            partial_output = Path(temporary_output.name)

        if not _append_verified_audio(ffmpeg, files, trim_durations, output, partial_output):
            _encode_audio(ffmpeg, files, trim_durations, partial_output)

        _publish_combined_audio(partial_output, output)

        _write_manifest(
            manifest_path,
            output,
            feed_id,
            archive_date,
            files,
            source_starts,
            trim_durations,
            timeline_durations,
            feed_name,
        )

        if delete_sources:
            for source in files:
                if source.resolve() != output.resolve():
                    source.unlink()
        return output
    finally:
        if partial_output and partial_output.exists():
            partial_output.unlink()


def extract_audio_clip(
    source_file: str | Path,
    output_file: str | Path,
    start_seconds: float,
    end_seconds: float,
) -> Path:
    """Create a small, seekable MP3 evidence clip from retained combined audio."""
    source = Path(source_file)
    output = Path(output_file)
    if not source.is_file():
        raise AudioClipError(f"Source audio does not exist: {source}")
    start = max(0.0, float(start_seconds))
    end = max(start + 1.0, float(end_seconds))
    duration = min(120.0, end - start)
    if output.is_file() and output.stat().st_size > 0:
        if output.stat().st_mtime_ns >= source.stat().st_mtime_ns:
            return output

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioClipError("FFmpeg was not found; the transcript quote is still available.")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(f".part{output.suffix}")
    try:
        process = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-ss",
                f"{start:.3f}",
                "-i",
                str(source),
                "-t",
                f"{duration:.3f}",
                "-map",
                "0:a:0",
                "-ar",
                "16000",
                "-ac",
                "1",
                "-c:a",
                "libmp3lame",
                "-b:a",
                "32k",
                "-y",
                str(partial),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if process.returncode != 0 or not partial.is_file() or partial.stat().st_size == 0:
            raise AudioClipError(process.stderr.strip() or "FFmpeg did not create the evidence clip.")
        os.replace(partial, output)
        return output
    finally:
        if partial.exists():
            partial.unlink()
