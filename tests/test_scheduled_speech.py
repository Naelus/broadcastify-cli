"""Exercise an actual lossless handoff, re-entry, and desktop overflow without models."""
import json
from pathlib import Path
import subprocess
import threading
from types import SimpleNamespace

import pytest
import requests

from broadcastify_cli import nas_speech
from broadcastify_cli.audio import find_ffmpeg
from broadcastify_cli.transcription import LocalTranscriber, SpeakerTurn
from broadcastify_cli.web_app import create_server


def recording(day: Path, blocks: int) -> Path:
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        pytest.skip("Real lossless boundary needs FFmpeg")
    path = day / "combined_90001_20260303.flac"
    subprocess.run([
        ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=sample_rate=16000:channel_layout=mono",
        "-t", str(300 * blocks), str(path),
    ], check=True)
    sources = []
    for i in range(blocks):
        raw = day / f"block{i}.mp3"
        if not raw.exists():
            raw.write_bytes(bytes([i]))
        sources.append(dict(source_file=raw.name, combined_start_seconds=i * 300, trimmed_duration_seconds=300))
    path.with_suffix(".manifest.json").write_text(json.dumps(dict(
        combined_file=path.name, timeline_version=2, sources=sources,
    )), encoding="utf-8")
    return path


def test_growing_recording_keeps_evidence_and_labels_only_the_changed_tail(tmp_path: Path) -> None:
    calls = []
    transcriber = LocalTranscriber(
        asr_engine="faster-whisper", device="cuda", diarization_device="cuda",
        diarize=True, load_models=False,
    )
    transcriber._batched = True
    prepared = threading.Event()

    def labels(path, **kwargs):
        assert prepared.wait(timeout=2), "Whisper preparation did not overlap speaker work"
        prepared.clear()
        with path.open("rb") as clip:
            seconds = nas_speech._duration(clip.read(26))
        calls.append(seconds)
        return [SpeakerTurn(seconds - 32, seconds - 27, "SPEAKER_01")]

    def recognize(path, **kwargs):
        with Path(path).open("rb") as clip:
            seconds = nas_speech._duration(clip.read(26))
        prepared.set()

        def segments():
            # GPU decoding must wait for speaker labels, including on the tail.
            assert not prepared.is_set() and calls[-1] == seconds
            words = [SimpleNamespace(word=f" message{len(calls)}", start=seconds-30, end=seconds-28)]
            if len(calls) == 2:
                words.insert(0, SimpleNamespace(word=" message1", start=15, end=17))
            yield SimpleNamespace(text="radio", words=words)

        return segments(), SimpleNamespace(duration=seconds)

    transcriber._diarize = labels
    transcriber._asr = SimpleNamespace(transcribe=recognize)
    transcriber.backend_description = "fixture"
    transcript = transcriber.transcribe_file(recording(tmp_path, 1))
    audio = recording(tmp_path, 2)
    transcriber.transcribe_file(audio)
    transcriber.transcribe_file(audio)
    payload = json.loads(transcript.read_bytes())
    assert calls[0] == 300 and 300 < calls[1] < 370 and len(calls) == 2
    assert [word["start"] for word in payload["words"]] == [270, 570]
    assert payload["words"][0]["speaker"] != payload["words"][1]["speaker"]
    assert payload["text"] == "message1 message2"
    (tmp_path / "block0.mp3").write_bytes(b"correction")
    audio = recording(tmp_path, 3)
    transcriber.transcribe_file(audio)
    assert calls[-1] == 900 and "message1" not in json.loads(transcript.read_bytes())["text"]


def test_nas_pairs_refreshes_then_overflows_and_rejects_wrong_results(tmp_path: Path, monkeypatch) -> None:
    spool = tmp_path / "spool"
    spool.mkdir()
    (spool / "heartbeat").touch()
    for key, value in {
        "BROADCASTIFY_LAN_ROLE": "follower", "BROADCASTIFY_LAN_SHARING": "true",
        "BROADCASTIFY_LAN_DISCOVERY_ENABLED": "false", "BROADCASTIFY_PRIMARY_STORAGE": "true",
        "BROADCASTIFY_LAN_MASTER_URL": "http://127.0.0.1:8766",
        "BROADCASTIFY_SPEAKER_SPOOL": str(spool), "BROADCASTIFY_LAN_SYNC_KEY": "test",
    }.items():
        monkeypatch.setenv(key, value)
    server = create_server(output_dir=tmp_path / "nas", working_dir=tmp_path, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    audio = recording(tmp_path, 1)
    def checker_for(model="turbo"):
        return LocalTranscriber(model_name=model, asr_engine="faster-whisper", diarize=True,
                                min_speakers=2, max_speakers=8, load_models=False)
    checker = checker_for()
    try:
        with requests.Session() as session:
            session.trust_env = False
            response = session.get(url + nas_speech.ROUTE + "0"*64, headers={
                "X-Radio-Archive-LAN-Key": "test", "X-Forwarded-For": "127.0.0.1",
            }, timeout=2)
            assert response.status_code == 403
        assert nas_speech.offer(audio, checker, url, "test") == "pending"
        assert nas_speech.offer(audio, checker, url, "test") == "pending"
        # A worker can exit after Whisper completes, before NAS inference does.
        # A fresh process must recover only these words without loading Whisper.
        from broadcastify_cli.speech_checkpoint import words_path
        model = checker_for()
        model.backend_description = "fixture"
        model._asr = SimpleNamespace(transcribe=lambda *a, **k: (
            [SimpleNamespace(text="radio", words=[SimpleNamespace(word=" radio", start=1.1, end=1.8)])],
            SimpleNamespace(duration=300.0)))
        job = nas_speech.pending(audio)
        assert checker.stage_words(audio, job, lambda: model)
        assert words_path(audio).exists()
        assert not list((tmp_path / "transcripts").glob("*.json"))
        assert not list((tmp_path / "transcripts").glob("*.txt"))
        checker = checker_for()
        assert not checker.stage_words(audio, job, lambda: pytest.fail("Recognized the same audio twice"))
        [clip] = list(spool.glob("*.flac"))
        second = tmp_path / "second"
        second.mkdir()
        queued = recording(second, 2)
        monkeypatch.setattr(nas_speech, "MAX_PAIR_SECONDS", 899)
        assert nas_speech.offer(queued, checker, url, "test") is None
        monkeypatch.setattr(nas_speech, "MAX_PAIR_SECONDS", 900)
        assert nas_speech.offer(queued, checker, url, "test") == "pending"
        assert nas_speech.offer(queued, checker, url, "test") == "pending"
        overflow = tmp_path / "overflow"
        overflow.mkdir()
        assert nas_speech.offer(recording(overflow, 3), checker, url, "test") is None
        assert len(list(spool.glob("*.flac"))) == 2
        with monkeypatch.context() as expired:
            expired.setattr(nas_speech, "MAX_WAIT", 0)
            assert nas_speech.offer(queued, checker, url, "test") is None
        result = dict(state="complete", profile=nas_speech.PROFILE, sha256="f"*64,
                      duration=300, elapsed=50, turns=[dict(start=1, end=2, speaker="SPEAKER_01")])
        clip.with_suffix(".json").write_text(json.dumps(result), encoding="utf-8")
        assert nas_speech.offer(audio, checker, url, "test") is None
        assert not list((tmp_path / "transcripts").glob("*.json"))
        result["sha256"] = clip.stem
        clip.with_suffix(".json").write_text(json.dumps(result), encoding="utf-8")
        prepared = nas_speech.offer(audio, checker, url, "test")
        assert prepared.turns == [SpeakerTurn(1, 2, "SPEAKER_01")]
        assert checker_for("small").finish_staged(audio, prepared) is None
        published = checker.finish_staged(audio, prepared)
        payload = json.loads(published.read_bytes())
        assert payload["words"] == [dict(start=1.1, end=1.8, speaker="SPEAKER_01", text=" radio")]
        assert payload["diarization_metadata"]["execution"] == "nas-cpu"
        assert payload["asr_metadata"]["checkpoint_reused"]
        assert not words_path(audio).exists()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(2)
    assert nas_speech.offer(audio, checker, url, "test") is None
