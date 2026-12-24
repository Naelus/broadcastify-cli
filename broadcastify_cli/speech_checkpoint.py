"""Private faster-whisper output while the paired worker processes the same clip."""
from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def words_path(audio: Path) -> Path:
    # Not a transcript, a peer artifact, or an input to the analysis index.
    return audio.parent / "transcripts" / ".cache" / f".{audio.stem}.pending-words"


def digest(value) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


@dataclass
class TimedSpeech:
    words: list
    segments: list
    duration: float
    language: str
    probability: float | None
    backend: str
    device: str
    compute: str
    started: float
    finished: float

    def save(self, audio: Path, identity: str) -> None:
        path = words_path(audio)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"identity": identity, "speech": asdict(self)}
        payload = json.dumps({**data, "digest": digest(data)}, allow_nan=False, separators=(",", ":"))
        temporary = path.with_suffix(f".{os.getpid()}.pending-words.part")
        try:
            temporary.write_text(payload, encoding="utf-8")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, audio: Path, identity: str) -> TimedSpeech | None:
        path = words_path(audio)
        try:
            if path.is_symlink() or not 0 < path.stat().st_size <= 32 * 1024 * 1024:
                return None
            data = json.loads(path.read_bytes())
            check = data.pop("digest")
            if data["identity"] != identity or digest(data) != check:
                return None
            value = cls(**data["speech"])
            if not 0 < value.duration <= 3 * 3600 + 1 or not math.isfinite(value.duration):
                return None
            for start, end, text in (*value.words, *value.segments):
                if not 0 <= start <= end <= value.duration + 1 or not isinstance(text, str):
                    return None
            return value
        except (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
            return None
