from __future__ import annotations

import shutil
import subprocess
import tempfile
import os
import json
import re
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, BinaryIO, Iterable, Mapping, Sequence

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
MANIFEST_TIMELINE_VERSION = 3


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


def rapid_word_loop(text: str, seconds: float) -> bool:
    """Only an exact cycle at an implausible rate, not repeated radio traffic."""
    if len(text) < 22 or not math.isfinite(seconds) or seconds < 0:
        return False
    tokens = re.findall(r"\w+", text.casefold())
    n = len(tokens)
    if n < max(12, 8 * seconds):
        return False
    # The decoder can repeat an entire sentence, not just a short phrase.
    return any(tokens[size:] == tokens[:-size] for size in range(1, min(24, n // 4) + 1))


def loop_citation(segment: Mapping[str, Any]) -> bool:
    """Missing timing is not proof that speech was too fast."""
    try:
        seconds = float(segment["end_seconds"]) - float(segment["start_seconds"])
    except (KeyError, TypeError, ValueError):
        return False
    return rapid_word_loop(str(segment.get("text") or segment.get("quote") or ""), seconds)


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
        if not isinstance(raw, Mapping) or loop_citation(raw):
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
    if not output.is_file() or not manifest_path.is_file():
        return False
    try:
        audio_stat = output.stat()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        recorded = [str(value["source_file"]) for value in manifest["sources"]]
        if not audio_stat.st_size or manifest.get("combined_size", audio_stat.st_size) != audio_stat.st_size:
            return False
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return False
    if recorded != [value.name for value in source_files]:
        return False
    output_mtime = min(audio_stat.st_mtime, manifest_path.stat().st_mtime)
    for row, source in zip(manifest["sources"], source_files):
        stamp = source.stat()
        if stamp.st_mtime > output_mtime or row.get("source_size", stamp.st_size) != stamp.st_size:
            return False
    return True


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


def _legacy_source_durations(
    files: list[Path], source_starts: list[datetime | None], ffmpeg: str
) -> tuple[list[float | None], list[float]]:
    """Only reconstruct metadata for pre-v2 recordings, never cut new audio."""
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


# Headerless MPEG-2 Layer III, 22,050 Hz, mono, 16 kb/s. The provider may
# end a block partway through a frame. A proven overlap supplies its missing
# bytes; never drop that partial frame at the end of the current recording.
_SOURCE_FRAME = rb"\xff\xf3(?:\x20\xc4.{48}|\x22\xc4.{49})"
_FRAME = re.compile(_SOURCE_FRAME, re.DOTALL)
_FRAME_BATCH = re.compile(rb"(?:" + _SOURCE_FRAME + rb"){256}", re.DOTALL)
_FRAME_SECONDS = 576 / 22_050
_MATCH_WINDOW = 400_000  # 200 seconds, bounded independently of the day size
_ANCHOR = 16_384


@dataclass(frozen=True)
class _AudioPart:
    seconds: float
    method: str
    keep_bytes: int = 0


def _frame_count(data: bytes, end: int, *, allow_partial: bool) -> int:
    """Count only this exact frame profile. Reject interior tags and broken sync."""
    pos = count = 0
    while match := _FRAME_BATCH.match(data, pos, end):
        pos = match.end()
        count += 256
    while match := _FRAME.match(data, pos, end):
        pos = match.end()
        count += 1
    if pos == end:
        return count
    if allow_partial and count and end - pos < 53:
        fragment = data[pos:end][:4]
        if b"\xff\xf3\x20\xc4".startswith(fragment) or b"\xff\xf3\x22\xc4".startswith(fragment):
            return count + 1
    return 0


def _read_source_frames(path: Path) -> tuple[bytes, int]:
    # Do not load arbitrary imports or full-day recordings into memory.
    if path.stat().st_size > 8 * 1024 * 1024:
        return b"", 0
    data = path.read_bytes()
    if data[13:17] in (b"Info", b"Xing") or data[36:40] == b"VBRI":
        return b"", 0  # An embedded per-file index isn't part of a continuous stream.
    count = _frame_count(data, len(data), allow_partial=True)
    return (data, count) if count else (b"", 0)


def _verified_overlap(left: bytes, right: bytes) -> _AudioPart | None:
    """Find a unique, information-rich anchor, then prove *all* common bytes."""
    tail = left[-_MATCH_WINDOW:]
    head = right[:_MATCH_WINDOW]
    for start in range(0, min(len(head), len(tail)) - _ANCHOR + 1, _ANCHOR):
        anchor = head[start:start + _ANCHOR]
        # Encoder silence can repeat dozens of times. Look beyond it, but
        # never pick a cut just because a stretch of silence lines up.
        if len(set(anchor)) < 180:
            continue
        hit = tail.find(anchor)
        if hit < start:
            return None
        if hit != tail.rfind(anchor) or head.find(anchor) != head.rfind(anchor):
            continue
        overlap = len(tail) - hit + start
        cut = len(left) - overlap
        if cut <= 0 or overlap >= len(right) or left[cut:] != right[:overlap]:
            return None
        frames = _frame_count(left, cut, allow_partial=False)
        if frames:
            return _AudioPart(frames * _FRAME_SECONDS, "exact_overlap", cut)
        return None
    return None


def _require_ffmpeg() -> str:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise AudioCombineError("FFmpeg was not found on PATH.")
    return ffmpeg


def _source_boundaries(files: list[Path], starts: list[datetime | None]):
    """One streaming pass, shared by live assembly and read-only historical review."""
    data, frames = _read_source_frames(files[0])
    for i in range(len(files)):
        following, next_frames = _read_source_frames(files[i + 1]) if i + 1 < len(files) else (b"", 0)
        part = None
        if frames and next_frames and starts[i] and starts[i + 1]:
            # A filename can rule out neighbors (e.g. an outage), but its
            # minute precision cannot establish a safe edit point.
            if 0 < (starts[i + 1] - starts[i]).total_seconds() <= 2700:
                part = _verified_overlap(data, following)
        yield part, frames, data
        data, frames = following, next_frames


def _plan_audio(files: list[Path], starts: list[datetime | None]) -> list[_AudioPart]:
    parts = []
    ffmpeg = None
    for path, (part, frames, data) in zip(files, _source_boundaries(files, starts)):
        if part is None and frames:
            part = _AudioPart(frames * _FRAME_SECONDS, "source_frames", len(data))
        if part is None:
            ffmpeg = ffmpeg or _require_ffmpeg()
            part = _AudioPart(_probe_audio_duration(path, ffmpeg), "media_probe")
        parts.append(part)
    return parts


def compare_archive_cuts(files: list[Path], sources: list[dict]) -> tuple[dict, dict[str, str]]:
    """Estimate timing differences, not lost speech. Ambiguous joins are never guessed."""
    import hashlib
    starts = [archive_start_from_filename(path) for path in files]
    digests = {}
    differences = []
    checked = uncertain = 0
    for i, (part, frames, data) in enumerate(_source_boundaries(files, starts)):
        if frames:
            digests[files[i].name] = hashlib.sha256(data).hexdigest()
        else:
            digest = hashlib.sha256()
            with files[i].open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            digests[files[i].name] = digest.hexdigest()
        if i + 1 == len(files) or sources[i].get("duration_source") != "archive_interval":
            continue
        if part is None:
            uncertain += 1
            continue
        checked += 1
        # A clock cut beyond EOF cannot have repeated more than the available audio.
        previous = min(float(sources[i]["trimmed_duration_seconds"]), frames * _FRAME_SECONDS)
        delta = part.seconds - previous
        if abs(delta) > _FRAME_SECONDS:
            differences.append({
                "after_block": i + 1,
                "old_end": round(float(sources[i]["combined_start_seconds"]) + previous, 3),
                "original_at": round(float(sources[i]["combined_start_seconds"]) + min(previous, part.seconds), 3),
                "delta_seconds": round(delta, 3),
            })
    return {
        "verified": checked, "uncertain": uncertain, "changes": differences,
        "short_seconds": round(sum(max(0, row["delta_seconds"]) for row in differences), 2),
        "repeat_seconds": round(sum(max(0, -row["delta_seconds"]) for row in differences), 2),
    }, digests


def _join_source_stream(files: list[Path], parts: list[_AudioPart], destination: Path) -> None:
    """Assemble without re-encoding. Every input must be present, byte for byte."""
    with destination.open("wb") as output:
        for source, part in zip(files, parts):
            with source.open("rb") as handle:
                output.write(handle.read(part.keep_bytes))
    with destination.open("rb") as result:
        offset = 0
        for source, part in zip(files, parts):
            result.seek(offset)
            data = source.read_bytes()
            if result.read(len(data)) != data:
                raise AudioCombineError("Combined audio failed source verification; retry the job.")
            offset += part.keep_bytes
        if result.tell() != offset or result.read(1):
            raise AudioCombineError("Combined audio length changed during verification.")


def _write_manifest(
    manifest_path: Path,
    output: Path,
    feed_id: str,
    archive_date: date,
    files: list[Path],
    source_starts: list[datetime | None],
    parts: list[_AudioPart],
    layout: str,
    feed_name: str = "",
) -> None:
    combined_offset = 0.0
    source_start = None
    manifest_sources: list[dict[str, object]] = []
    for i, (source, reported, part) in enumerate(zip(files, source_starts, parts)):
        if i == 0 or parts[i - 1].method != "exact_overlap":
            source_start = reported
        elif source_start is not None:
            # A proven continuous stream has one clock. Do not jump back to
            # minute-rounded filename timestamps at every block boundary.
            source_start += timedelta(seconds=parts[i - 1].seconds)
        manifest_sources.append(
            {
                "source_file": source.name,
                "source_size": source.stat().st_size,
                "archive_start": source_start.isoformat() if source_start else None,
                "combined_start_seconds": combined_offset,
                "trimmed_duration_seconds": part.seconds,
                "duration_source": part.method,
            }
        )
        combined_offset += part.seconds
    payload: dict[str, object] = {
        "timeline_version": 2 if layout == "legacy" else MANIFEST_TIMELINE_VERSION,
        "audio_layout": layout,
        "feed_id": feed_id,
        "archive_date": archive_date.isoformat(),
        "combined_file": output.name,
        "combined_size": output.stat().st_size,
        "sources": manifest_sources,
    }
    if normalized_name := str(feed_name or "").strip():
        payload["feed_name"] = normalized_name
    _write_manifest_payload(manifest_path, payload)


def _write_manifest_payload(manifest_path: Path, payload: dict[str, object]) -> None:
    partial = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    partial.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(partial, manifest_path)


def _replace_shared_recording(partial: Path, output: Path) -> bool:
    """Publish to a delete-shared Windows path without closing a listener's handle."""
    import ctypes as ct
    from ctypes import wintypes as wt

    # MoveFileEx (os.replace) rejects an open destination even if the reader
    # granted FILE_SHARE_DELETE. FileRenameInfoEx can atomically switch names;
    # it still respects non-sharing readers and never unlinks the target first.
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, wt.LPVOID,
                       wt.DWORD, wt.DWORD, wt.HANDLE]
    create.restype = wt.HANDLE
    rename = kernel.SetFileInformationByHandle
    rename.argtypes = [wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD]
    rename.restype = wt.BOOL
    kernel.CloseHandle.argtypes = [wt.HANDLE]
    target = os.path.abspath(output).encode("utf-16-le")

    class RenameInfo(ct.Structure):
        _fields_ = [("flags", wt.DWORD), ("root", wt.HANDLE), ("size", wt.DWORD),
                    ("name", ct.c_char * (len(target) + 2))]

    info = RenameInfo(0x1 | 0x2, None, len(target))  # REPLACE_IF_EXISTS | POSIX_SEMANTICS
    ct.memmove(ct.addressof(info) + RenameInfo.name.offset, target, len(target))
    handle = create(str(partial), 0x10000, 7, None, 3, 0, None)  # DELETE, share all, OPEN_EXISTING
    if handle in (None, wt.HANDLE(-1).value):
        return False
    try:
        return bool(rename(handle, 22, ct.byref(info), ct.sizeof(info)))  # FileRenameInfoEx
    finally:
        kernel.CloseHandle(handle)


def _publish_combined_audio(partial: Path, output: Path) -> None:
    """Atomically publish a refreshed recording after short-lived readers close."""

    for attempt in range(COMBINED_PUBLISH_ATTEMPTS):
        try:
            os.replace(partial, output)
            return
        except PermissionError as exc:
            if (os.name == "nt" and getattr(exc, "winerror", None) in (5, 32)
                    and _replace_shared_recording(partial, output)):
                return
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
                # The outpoint is exclusive. Rounding a frame boundary up even
                # a microsecond includes the following packet a second time.
                plan.write(f"outpoint {duration - 0.001:.6f}\nduration {duration:.6f}\n")
    try:
        filters = f"atrim=start_sample={skip_samples}," if skip_samples else ""
        # Independent or unproven streams need a continuous decoding clock.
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


def _seek_normalized_audio(stream: BinaryIO, frame: int = 0) -> None:
    """Seek past FFmpeg's ID3v2.4 tag and Info frame to a verified packet offset."""
    # Even the length of the encoder version varies between FFmpeg builds.
    # ID3 stores its payload length in four seven-bit bytes, excluding this header.
    tag = stream.read(10)
    if tag[:6] != b"ID3\x04\x00\x00" or len(tag) != 10 or any(b & 0x80 for b in tag[6:]):
        raise AudioCombineError("Unrecognized MP3 tag layout.")
    size = 0
    for byte in tag[6:]:
        size = (size << 7) | byte
    stream.seek(10 + size)
    info = stream.read(180)
    if (info[:4] != b"\xff\xf3\x58\xc0" or info[13:17] != b"Info"
            or stream.read(4) != b"\xff\xf3\x28\xc4"):
        raise AudioCombineError("Unrecognized normalized MP3 frame layout.")
    stream.seek(10 + size + len(info) + frame * _MP3_FRAME_BYTES)


def _matching_join(old: Path, tail: Path, offset: int) -> int | None:
    """Find a frame-aligned overlap including both sides of the bit reservoir."""
    with old.open("rb") as a, tail.open("rb") as b:
        # Compare about one second at a time, allowing the encoder to
        # warm up. Place the seam inside identical encoded audio.
        frames = 32
        _seek_normalized_audio(a, offset)
        _seek_normalized_audio(b)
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
    with old.open("rb") as a, tail.open("rb") as b, joined.open("rb") as result:
        _seek_normalized_audio(a)
        _seek_normalized_audio(b, seam)
        _seek_normalized_audio(result)
        prefix = (offset + seam) * _MP3_FRAME_BYTES
        suffix = tail.stat().st_size - b.tell()
        if suffix <= 0 or joined.stat().st_size - result.tell() != prefix + suffix:
            return False
        for expected, length in ((a, prefix), (b, suffix)):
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
                or signature.get("audio_layout") != "normalized"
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
                    or path.stat().st_size + 53 < duration * 2_000
                    or previous["source_sha256"] != stable_file_sha256(path)):
                return False
            with path.open("rb") as source:
                if source.read(4) not in (b"\xff\xf3\x20\xc4", b"\xff\xf3\x22\xc4"):
                    return False
            if i < cut:
                if previous["trimmed_duration_seconds"] != duration:
                    return False
                frames += round(duration / _FRAME_SECONDS)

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
            # Do not invalidate completed days or relabel their old audio.
            # A new or repaired source set will get the new timeline.
            if int(manifest.get("timeline_version", 0)) >= 2:
                normalized_name = str(feed_name or "").strip()
                if normalized_name and str(manifest.get("feed_name") or "") != normalized_name:
                    manifest["feed_name"] = normalized_name
                    _write_manifest_payload(manifest_path, manifest)
                return output
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass

    if current:
        # Older manifests omitted the real duration of the last block and of
        # blocks followed by a feed outage. Repair only the metadata; the
        # continuously re-encoded MP3 itself is already correct.
        trims, durations = _legacy_source_durations(files, source_starts, _require_ffmpeg())
        parts = [_AudioPart(seconds, "archive_interval" if trim is not None else "media_probe")
                 for trim, seconds in zip(trims, durations)]
        _write_manifest(manifest_path, output, feed_id, archive_date, files,
                        source_starts, parts, "legacy", feed_name)
        return output

    def source_stamps():
        return [(s.st_ino, s.st_size, s.st_mtime_ns) for s in (path.stat() for path in files)]

    stamps = source_stamps()
    parts = _plan_audio(files, source_starts)
    direct = parts[-1].method == "source_frames" and all(
        part.method == "exact_overlap" for part in parts[:-1]
    )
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

        if direct:
            _join_source_stream(files, parts, partial_output)
        else:
            # Unknown boundaries keep the complete block, including possible
            # repeats. A filename interval must never erase an utterance.
            ffmpeg = _require_ffmpeg()
            trims = [part.seconds if part.keep_bytes else None for part in parts]
            if not _append_verified_audio(ffmpeg, files, trims, output, partial_output):
                _encode_audio(ffmpeg, files, trims, partial_output)

        if source_stamps() != stamps:
            raise AudioCombineError("Source audio changed while combining; retry the job.")
        _publish_combined_audio(partial_output, output)

        _write_manifest(
            manifest_path,
            output,
            feed_id,
            archive_date,
            files,
            source_starts,
            parts,
            "source_stream" if direct else "normalized",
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
