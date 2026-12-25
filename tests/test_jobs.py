import json
import hashlib
import os
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from broadcastify_cli.jobs import JobRunner
from broadcastify_cli.archive_cache import (
    remember_archive_identity,
    remember_complete_archive_day,
)
from broadcastify_cli.broadcastify import BroadcastifyClient, DownloadLimitExceeded
from broadcastify_cli.models import JobRequest
from broadcastify_cli.lan_sync import (
    LanDownloadTurn,
    LanFeedSyncResult,
    LanSyncResult,
    LanTranscriptSyncResult,
)
from broadcastify_cli.quota import ArchiveRequestLedger
from broadcastify_cli.pipeline_sync import PipelineSyncStore
from broadcastify_cli.asr import AsrResult, AsrSegment
from broadcastify_cli.transcription import LocalTranscriber


class FakeClient:
    def __init__(self, files: list[Path], calls: list[str]) -> None:
        self.files = files
        self.calls = calls

    def authenticate(self) -> None:
        self.calls.append("authenticate")

    def download_day(self, *_args: object, **_kwargs: object) -> list[Path]:
        self.calls.append("download")
        return self.files


def test_combined_audio_is_created_before_one_transcription_pass(
    monkeypatch, tmp_path: Path
) -> None:
    calls: list[str] = []
    archive_date = date.today()
    day_dir = tmp_path / "5318" / archive_date.strftime("%Y%m%d")
    day_dir.mkdir(parents=True)
    source_files = [day_dir / "one.mp3", day_dir / "two.mp3"]
    for source in source_files:
        source.write_bytes(b"audio")
    combined_file = day_dir / f"combined_5318_{archive_date:%Y%m%d}.mp3"
    combined_feed_names: list[str] = []

    def fake_combine(*_args: object, **kwargs: object) -> Path:
        calls.append("combine")
        combined_feed_names.append(str(kwargs.get("feed_name") or ""))
        combined_file.write_bytes(b"combined")
        return combined_file

    class FakeTranscriber:
        device = "cuda"
        device_index = 0
        compute_type = "float16"

        def __init__(self, **kwargs: object) -> None:
            if kwargs.get("load_models", True):
                calls.append("load_model")

        def transcribe_files(self, files: list[Path], **_kwargs: object) -> list[Path]:
            calls.append("transcribe")
            assert files == [combined_file]
            return [combined_file.with_suffix(".json")]

    monkeypatch.setattr("broadcastify_cli.jobs.combine_mp3_files", fake_combine)
    monkeypatch.setattr("broadcastify_cli.jobs.LocalTranscriber", FakeTranscriber)

    request = JobRequest(
        feed_id="5318",
        feed_name="Example Public Safety",
        start_date=archive_date,
        end_date=archive_date,
        output_dir=tmp_path,
        combine=True,
        transcribe=True,
        diarize=True,
    )
    JobRunner(request, client=FakeClient(source_files, calls)).run()

    assert calls.index("download") < calls.index("load_model")
    assert calls.index("combine") < calls.index("transcribe")
    assert calls.count("transcribe") == 1
    assert combined_feed_names == ["Example Public Safety"]


def test_growing_today_is_batched_without_losing_downloads_or_pending_work(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from dataclasses import replace
    from broadcastify_cli.library import scan_local_library, build_library_resume_plan, current_day_processing_not_before
    import time as clock
    today = date.today()
    day_dir = tmp_path / "90001" / today.strftime("%Y%m%d")
    day_dir.mkdir(parents=True)
    source = day_dir / f"{today:%Y%m%d}0000-123-90001.mp3"
    source.write_bytes(b"new-source")
    remember_archive_identity(day_dir, "90001", today, "123", source)
    assert remember_complete_archive_day(day_dir, "90001", today, ["123"])
    audio = day_dir / f"combined_90001_{today:%Y%m%d}.mp3"
    audio.write_bytes(b"previous-audio")
    transcript = day_dir / "transcripts" / f"{audio.stem}.json"
    transcript.parent.mkdir()
    transcript.write_text(json.dumps({
        "diarization_completed": True, "diarization_engine": "community-1",
        "segments": [{"start": 0, "end": 1, "text": "Retained report"}],
    }), encoding="utf-8")
    original = audio.read_bytes()
    # File timestamps and the Windows wall clock can round differently.
    written = datetime.fromtimestamp(transcript.stat().st_mtime).astimezone()
    assert current_day_processing_not_before(
        transcript, written.date(), now=written - timedelta(milliseconds=5),
    ) == (written + timedelta(hours=2)).isoformat(timespec="seconds")
    assert not current_day_processing_not_before(
        transcript, written.date(), now=written - timedelta(minutes=10),
    )  # A badly misdated file cannot pin processing.
    assert current_day_processing_not_before(
        transcript, today, now=datetime.combine(today+timedelta(days=1), time(0, 1)).astimezone(),
    ) == ""  # Midnight releases the finished day without waiting two hours.
    calls = []
    request = JobRequest(feed_id="90001", start_date=today, end_date=today,
        output_dir=tmp_path, combine=True, transcribe=True, diarize=True,
        max_processing_days=1)

    def stop_at_combine(*args, **kwargs):
        raise RuntimeError("eligible for processing")
    monkeypatch.setattr("broadcastify_cli.jobs.combine_mp3_files", stop_at_combine)
    for _ in range(2):
        result = JobRunner(request, client=FakeClient([source], calls)).run()
        assert result["pending_processing_days"] == [today.isoformat()]
        assert result["days"][0]["transcripts"] == []
        assert audio.read_bytes() == original
        assert source.read_bytes() == b"new-source"
    state = scan_local_library(tmp_path, tmp_path / "analysis.sqlite3")[0]
    assert state["automatic_processing_not_before"]
    plan = build_library_resume_plan([state], {"available": True, "remaining": 10})
    assert plan["days"][0]["needs_local_processing"]
    # Manual work can update immediately. Once the batch matures, automatic
    # work also proceeds rather than postponing forever with each queue scan.
    with pytest.raises(RuntimeError, match="eligible for processing"):
        JobRunner(replace(request, max_processing_days=None), client=FakeClient([source], calls)).run()
    os.utime(transcript, (clock.time()-7201, clock.time()-7201))
    with pytest.raises(RuntimeError, match="eligible for processing"):
        JobRunner(request, client=FakeClient([source], calls)).run()


def test_cached_jobs_load_no_models_and_process_only_changed_days(
    monkeypatch, tmp_path: Path,
) -> None:
    loaded: list[str] = []
    transcribed: list[Path] = []

    class OfflineAsr:
        backend = "OpenVINO CPU"

        def __init__(self, **_kwargs: object) -> None:
            loaded.append("model")

        def transcribe(self, audio: Path, progress=None) -> AsrResult:
            transcribed.append(audio)
            return AsrResult(
                text="Unit responding to the retained call.", duration=1.0,
                segments=[AsrSegment(0.0, 1.0, "Unit responding to the retained call.")],
                engine="openvino", backend=self.backend, metadata={"model": "tiny"},
            )

    monkeypatch.setattr("broadcastify_cli.transcription.OpenVinoWhisperAsr", OfflineAsr)
    options = {"model_name": "tiny", "asr_engine": "openvino", "device": "cpu", "diarize": False}
    seed = LocalTranscriber(**options)
    sources: list[Path] = []
    dates = [date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3)]
    for day in dates:
        directory = tmp_path / "90001" / day.strftime("%Y%m%d")
        directory.mkdir(parents=True)
        source = directory / f"{day:%Y%m%d}0000-123-90001.mp3"
        source.write_bytes(b"audio-one")
        remember_archive_identity(directory, "90001", day, "123", source)
        assert remember_complete_archive_day(directory, "90001", day, ["123"])
        seed.transcribe_file(source)
        sources.append(source)
    loaded.clear()
    transcribed.clear()

    def forbidden(*_args, **_kwargs):
        raise AssertionError("A retained-only pass must not acquire audio")

    request = JobRequest(
        feed_id="90001", start_date=dates[0], end_date=dates[-1], output_dir=tmp_path,
        model="tiny", asr_engine="openvino", device="cpu", transcribe=True,
        local_only=True, max_processing_days=1,
    )
    with BroadcastifyClient(cookie_path=tmp_path / "cookies.json") as client:
        monkeypatch.setattr(client, "authenticate", forbidden)
        monkeypatch.setattr(client, "download_day", forbidden)
        runner = JobRunner(request, client=client)
        cached = runner.run()
        assert cached["pending_processing_days"] == []
        assert all(day["transcripts"] for day in cached["days"])
        assert loaded == [] and transcribed == []

        # Hash validation, rather than timestamps, selects actual new model work.
        for source in sources:
            original = source.stat()
            source.write_bytes(b"audio-two")
            os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
        changed = runner.run()
        assert len(loaded) == 1
        assert transcribed == [sources[0]]
        assert changed["pending_processing_days"] == [day.isoformat() for day in dates[1:]]
        # New audio on the most recent day must not displace the middle day.
        sources[-1].write_bytes(b"audio-new")
        resumed = runner.run()
        assert len(loaded) == 2
        assert transcribed == sources[:2]
        assert resumed["pending_processing_days"] == [dates[-1].isoformat()]
        assert runner.run()["pending_processing_days"] == []
        assert transcribed == sources
        runner.run()
        assert len(loaded) == 3
        assert LocalTranscriber(**options, load_models=False).current_transcripts(sources) == [
            source.parent / "transcripts" / f"{source.stem}.json" for source in sources
        ]


def test_scheduled_processing_limit_queues_remaining_local_days(
    monkeypatch,
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    first_day = date(2026, 7, 10)
    last_day = date(2026, 7, 12)

    def source_for(archive_date: date) -> Path:
        day_dir = tmp_path / "5318" / archive_date.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        source = day_dir / f"{archive_date:%Y%m%d}0000-source-5318.mp3"
        source.write_bytes(b"audio")
        return source

    class ProcessingClient:
        def authenticate(self) -> None:
            calls.append("authenticate")

        def download_day(
            self,
            _feed_id: str,
            archive_date: date,
            *_args: object,
            **_kwargs: object,
        ) -> list[Path]:
            calls.append(f"download:{archive_date}")
            return [source_for(archive_date)]

    class ProcessingTranscriber:
        device = "cpu"
        device_index = 0
        compute_type = "float32"

        def __init__(self, **kwargs: object) -> None:
            if kwargs.get("load_models", True):
                calls.append("load")

        def current_transcripts(self, _inputs: list[Path]) -> list[Path]:
            return []

        def transcribe_files(
            self,
            inputs: list[Path],
            **_kwargs: object,
        ) -> list[Path]:
            calls.append(f"transcribe:{inputs[0].parent.name}")
            transcript = inputs[0].with_suffix(".json")
            transcript.write_text("{}", encoding="utf-8")
            return [transcript]

    monkeypatch.setattr("broadcastify_cli.jobs.LocalTranscriber", ProcessingTranscriber)
    events: list[dict[str, object]] = []
    request = JobRequest.from_dict({
        "feed_id": "5318",
        "start_date": first_day.isoformat(),
        "end_date": last_day.isoformat(),
        "output_dir": str(tmp_path),
        "transcribe": True,
        "max_processing_days": "1",
    })

    result = JobRunner(
        request,
        emit=events.append,
        client=ProcessingClient(),  # type: ignore[arg-type]
    ).run()

    assert [value for value in calls if value.startswith("transcribe:")] == [
        "transcribe:20260710"
    ]
    assert result["pending_processing_days"] == [
        "2026-07-11",
        "2026-07-12",
    ]
    assert result["missing_days"] == []
    assert [value for value in calls if value.startswith("download:")] == [
        "download:2026-07-12", "download:2026-07-11", "download:2026-07-10",
    ]
    assert all(calls.index(value) < calls.index("load") for value in calls if value.startswith("download:"))
    assert any(
        "return to archive acquisition" in str(event.get("message") or "")
        for event in events
    )


def test_model_failure_keeps_already_acquired_audio(
    tmp_path: Path,
    monkeypatch,
) -> None:
    calls: list[str] = []

    class FailingTranscriber:
        def __init__(self, **kwargs: object) -> None:
            if kwargs.get("load_models", True):
                calls.append("load_model")
                raise RuntimeError("audio runtime missing")

    monkeypatch.setattr(
        "broadcastify_cli.jobs.LocalTranscriber",
        FailingTranscriber,
    )
    request = JobRequest(
        feed_id="5318",
        start_date=date(2026, 7, 1),
        end_date=date(2026, 7, 1),
        output_dir=tmp_path,
        transcribe=True,
    )

    try:
        source = tmp_path / "retained.mp3"
        source.write_bytes(b"retained audio")
        JobRunner(request, client=FakeClient([source], calls)).run()
    except RuntimeError as exc:
        assert str(exc) == "audio runtime missing"
    else:
        raise AssertionError("The local audio preflight should have failed.")

    assert calls == ["authenticate", "download", "load_model"]
    assert source.read_bytes() == b"retained audio"


def test_quota_stops_new_requests_but_keeps_complete_cached_days(tmp_path: Path) -> None:
    calls: list[str] = []
    first_day = date(2026, 7, 3)
    second_day = date(2026, 7, 4)
    third_day = date(2026, 7, 5)

    def source_for(archive_date: date) -> Path:
        day_dir = tmp_path / "90001" / archive_date.strftime("%Y%m%d")
        day_dir.mkdir(parents=True, exist_ok=True)
        source = day_dir / f"{archive_date:%Y%m%d}0000-cached-90001.mp3"
        source.write_bytes(b"audio")
        return source

    class QuotaClient:
        def authenticate(self) -> None:
            calls.append("authenticate")

        def download_day(
            self, _feed_id: str, archive_date: date, *_args: object, **_kwargs: object
        ) -> list[Path]:
            calls.append(f"download:{archive_date}")
            if archive_date == second_day:
                raise DownloadLimitExceeded("archive download quota is exhausted")
            return [source_for(archive_date)]

        def cached_day_local(
            self, _feed_id: str, archive_date: date, *_args: object
        ) -> tuple[list[Path], int] | None:
            calls.append(f"cache:{archive_date}")
            assert archive_date == third_day
            return [source_for(archive_date)], 1

    events: list[dict[str, object]] = []
    request = JobRequest(
        feed_id="90001",
        start_date=first_day,
        end_date=third_day,
        output_dir=tmp_path,
        newest_first=False,
    )

    result = JobRunner(request, emit=events.append, client=QuotaClient()).run()  # type: ignore[arg-type]

    assert [day["date"] for day in result["days"]] == [
        first_day.isoformat(),
        third_day.isoformat(),
    ]
    assert result["download_limited"] is True
    assert result["missing_days"] == [second_day.isoformat()]
    assert f"download:{third_day}" not in calls
    assert f"cache:{third_day}" in calls
    assert "Completed 2/3 requested days" in str(events[-1]["message"])


def test_full_rolling_guard_never_authenticates_and_still_uses_cache(
    tmp_path: Path,
) -> None:
    first_day = date(2026, 7, 3)
    second_day = date(2026, 7, 4)
    cached_dir = tmp_path / "90001" / first_day.strftime("%Y%m%d")
    cached_dir.mkdir(parents=True)
    cached = cached_dir / "202607030000-provider-90001.mp3"
    cached.write_bytes(b"retained audio")
    calls: list[str] = []

    class GuardedClient:
        def archive_quota_status(self) -> dict[str, object]:
            calls.append("quota")
            return {"available": False, "next_request_at": "2026-07-05T07:00:00+00:00"}

        def cached_day_local(
            self, _feed_id: str, archive_date: date, *_args: object
        ) -> tuple[list[Path], int] | None:
            calls.append(f"cache:{archive_date}")
            return ([cached], 1) if archive_date == first_day else None

        def cached_day(self, *_args: object) -> tuple[list[Path], int]:
            raise AssertionError("The network-capable cache check must not run.")

        def authenticate(self) -> None:
            raise AssertionError("A full local guard must prevent authentication.")

        def download_day(self, *_args: object, **_kwargs: object) -> list[Path]:
            raise AssertionError("A full local guard must prevent archive requests.")

    events: list[dict[str, object]] = []
    result = JobRunner(
        JobRequest(
            feed_id="90001",
            start_date=first_day,
            end_date=second_day,
            output_dir=tmp_path,
        ),
        emit=events.append,
        client=GuardedClient(),  # type: ignore[arg-type]
    ).run()

    assert calls == ["quota", f"cache:{second_day}", f"cache:{first_day}"]
    assert result["completed_days"] == 1
    assert result["missing_days"] == [second_day.isoformat()]
    assert result["download_limited"] is True
    assert any("will not be contacted" in str(event.get("message")) for event in events)


def test_real_client_full_guard_uses_completion_snapshot_without_session_calls(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 3)
    feed_id = "90001"
    day_dir = tmp_path / feed_id / archive_date.strftime("%Y%m%d")
    day_dir.mkdir(parents=True)
    cached = day_dir / "202607030000-provider-90001.mp3"
    cached.write_bytes(b"retained audio")
    remember_archive_identity(
        day_dir,
        feed_id,
        archive_date,
        "90001-provider-id",
        cached,
        listing_prefix="202607030000",
    )
    assert remember_complete_archive_day(
        day_dir,
        feed_id,
        archive_date,
        ["90001-provider-id"],
    )

    ledger = ArchiveRequestLedger(
        tmp_path / "quota.sqlite3",
        limit=1,
        provider_limit=2,
    )
    request_id = ledger.reserve(
        feed_id=feed_id,
        archive_date=archive_date.isoformat(),
        archive_id="already-used",
    )
    ledger.finish(request_id, outcome="http_200", http_status=200)
    session_calls: list[str] = []

    class NoNetworkSession:
        def get(self, *_args: object, **_kwargs: object) -> None:
            session_calls.append("get")
            raise AssertionError("A closed guard must not make a GET request.")

        def post(self, *_args: object, **_kwargs: object) -> None:
            session_calls.append("post")
            raise AssertionError("A closed guard must not make a POST request.")

        def close(self) -> None:
            session_calls.append("close")

    client = BroadcastifyClient(quota_ledger=ledger)
    client.session = NoNetworkSession()  # type: ignore[assignment]
    result = JobRunner(
        JobRequest(
            feed_id=feed_id,
            start_date=archive_date,
            end_date=archive_date,
            output_dir=tmp_path,
        ),
        client=client,
    ).run()

    assert session_calls == []
    assert result["completed_days"] == 1
    assert result["missing_days"] == []
    assert result["download_limited"] is False


def test_local_processing_cannot_acquire_when_quota_is_available(
    tmp_path: Path,
    monkeypatch,
) -> None:
    feed_id = "90001"
    retained_day = date(2026, 7, 3)
    incomplete_day = date(2026, 7, 4)
    sources: list[Path] = []
    for archive_date in (retained_day, incomplete_day):
        day_dir = tmp_path / feed_id / archive_date.strftime("%Y%m%d")
        day_dir.mkdir(parents=True)
        source = day_dir / f"{archive_date:%Y%m%d}0000-provider-{feed_id}.mp3"
        source.write_bytes(b"retained audio")
        sources.append(source)
        remember_archive_identity(
            day_dir, feed_id, archive_date, "provider-id", source,
            listing_prefix=f"{archive_date:%Y%m%d}0000",
        )
    assert remember_complete_archive_day(
        sources[0].parent, feed_id, retained_day, ["provider-id"],
    )
    ledger = ArchiveRequestLedger(tmp_path / "quota.sqlite3")
    assert ledger.status()["available"]

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("Local processing must never enter acquisition.")

    class NoLanAcquisition:
        enabled = True
        role = "master"

        def __getattr__(self, _name: str) -> object:
            return forbidden

    transcribed: list[Path] = []

    class RetainedTranscriber:
        device = "cpu"
        device_index = 0
        compute_type = "float32"

        def __init__(self, **_kwargs: object) -> None:
            pass

        def transcribe_files(self, files: list[Path], **_kwargs: object) -> list[Path]:
            transcribed.extend(files)
            transcript = files[0].with_suffix(".json")
            transcript.write_text("{}", encoding="utf-8")
            return [transcript]

    monkeypatch.setattr("broadcastify_cli.jobs.LocalTranscriber", RetainedTranscriber)
    with BroadcastifyClient(
        quota_ledger=ledger, cookie_path=tmp_path / "cookies.json",
    ) as client:
        monkeypatch.setattr(client, "authenticate", forbidden)
        monkeypatch.setattr(client, "archive_quota_status", forbidden)
        monkeypatch.setattr(client, "download_day", forbidden)
        monkeypatch.setattr(client.session, "request", forbidden)
        result = JobRunner(
            JobRequest.from_dict({
                "feed_id": feed_id,
                "start_date": retained_day.isoformat(),
                "end_date": incomplete_day.isoformat(),
                "output_dir": str(tmp_path),
                "transcribe": True,
                "local_only": True,
                "lan_sync_enabled": True,
            }),
            client=client,
            lan_sync=NoLanAcquisition(),  # type: ignore[arg-type]
        ).run()

    assert transcribed == [sources[0]]
    assert result["completed_days"] == 1
    assert result["missing_days"] == [incomplete_day.isoformat()]
    assert result["download_limited"] is False
    assert ledger.status()["used"] == 0
    assert all(source.read_bytes() == b"retained audio" for source in sources)


def test_scheduled_acquisition_reuses_sources_and_refreshes_only_due_listings(
    tmp_path: Path,
    monkeypatch,
) -> None:
    feed_id = "90001"
    today = date.today()
    from broadcastify_cli.worker import _check_schedule_sources

    days = [today - timedelta(days=offset) for offset in range(4)]
    for offset, archive_date in enumerate(days):
        day_dir = tmp_path / feed_id / archive_date.strftime("%Y%m%d")
        day_dir.mkdir(parents=True)
        source = day_dir / f"{archive_date:%Y%m%d}0000-provider-{feed_id}.mp3"
        source.write_bytes(b"retained audio")
        remember_archive_identity(
            day_dir, feed_id, archive_date, "provider-id", source,
            listing_prefix=f"{archive_date:%Y%m%d}0000",
        )
        if offset != 2:  # Raw files alone do not prove a complete listing.
            assert remember_complete_archive_day(
                day_dir, feed_id, archive_date, ["provider-id"],
            )
        if offset < 2:
            marker = day_dir / ".broadcastify-archive-complete.json"
            payload = json.loads(marker.read_text(encoding="utf-8"))
            checked = (
                datetime.now() - timedelta(minutes=31)
                if offset == 0
                else datetime.combine(archive_date, time(12))
            )
            payload["completed_at_unix"] = checked.timestamp()
            marker.write_text(json.dumps(payload), encoding="utf-8")

    listings: list[date] = []
    authentications: list[bool] = []

    def list_archives(_feed_id: str, archive_date: date) -> list[str]:
        listings.append(archive_date)
        return ["provider-id"]

    def forbidden(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("These retained source files need no website download.")

    request = JobRequest.from_dict({
        "feed_id": feed_id,
        "start_date": days[-1].isoformat(),
        "end_date": today.isoformat(),
        "output_dir": str(tmp_path),
        "reuse_completed_sources": True,
    })
    with BroadcastifyClient(
        quota_ledger=ArchiveRequestLedger(tmp_path / "quota.sqlite3"),
        cookie_path=tmp_path / "cookies.json",
    ) as client:
        monkeypatch.setattr(client, "authenticate", lambda: authentications.append(True))
        monkeypatch.setattr(client, "get_archive_ids", list_archives)
        monkeypatch.setattr(client.session, "request", forbidden)
        claim = {"feed_id": feed_id, "due_date": today.isoformat(), "enabled": True,
                 "job": {"output_dir": str(tmp_path), "start_date": days[-1].isoformat()}}
        _check_schedule_sources(claim, [claim])
        assert claim["verified_history"] and not claim["verified_recent_feeds"]
        first = JobRunner(request, client=client).run()
        assert listings == [today, today, days[1], days[2]]
        assert first["completed_days"] == 4
        assert first["missing_days"] == []
        listings.clear()
        authentications.clear()
        _check_schedule_sources(claim, [claim])
        assert claim["verified_recent_feeds"] == [feed_id]
        second = JobRunner(request, client=client).run()
        assert second["completed_days"] == 4
        assert listings == authentications == []

        # A listing sampled after midnight is still provisional: the provider
        # can publish yesterday's final block after that first check.
        yesterday = days[1]
        day_dir = tmp_path / feed_id / yesterday.strftime("%Y%m%d")
        marker = day_dir / ".broadcastify-archive-complete.json"
        payload = json.loads(marker.read_text())
        payload["completed_at_unix"] = (datetime.now() - timedelta(minutes=31)).timestamp()
        marker.write_text(json.dumps(payload))
        downloaded = []
        original_download = client.download_archive

        def late_listing(_feed_id, archive_date):
            listings.append(archive_date)
            assert archive_date == yesterday
            return ["provider-id", "late-block"]

        def late_download(feed, archive_date, archive_id, directory, *args, **kwargs):
            if archive_id == "provider-id":
                return original_download(feed, archive_date, archive_id, directory, *args, **kwargs)
            assert archive_id == "late-block"
            source = directory / f"{archive_date:%Y%m%d}2330-2-{feed}.mp3"
            source.write_bytes(b"late published source")
            remember_archive_identity(directory, feed, archive_date, archive_id, source)
            downloaded.append(source)
            return source

        monkeypatch.setattr(client, "get_archive_ids", late_listing)
        monkeypatch.setattr(client, "download_archive", late_download)
        third = JobRunner(request, client=client).run()
        assert third["completed_days"] == 4
        assert listings == [yesterday]
        assert len(downloaded) == 1 and downloaded[0].read_bytes() == b"late published source"
        downloaded[0].write_bytes(b"truncated")
        _check_schedule_sources(claim, [claim])
        assert not claim["verified_recent_feeds"]


def test_lan_source_reuse_is_interleaved_with_each_backlog_day(
    tmp_path: Path,
) -> None:
    calls: list[str] = []
    first_date = date(2026, 7, 12)
    second_date = date(2026, 7, 13)

    class FakeLanSync:
        enabled = True

        def sync_day(
            self,
            _output_dir: Path,
            _feed_id: str,
            requested_date: date,
            **_kwargs: object,
        ) -> LanSyncResult:
            calls.append(f"lan:{requested_date.isoformat()}")
            return LanSyncResult(enabled=True, peers_reached=1)

    class OrderedClient:
        def authenticate(self) -> None:
            calls.append("authenticate")

        def download_day(
            self,
            feed_id: str,
            requested_date: date,
            output_dir: Path,
            **_kwargs: object,
        ) -> list[Path]:
            calls.append(f"website:{requested_date.isoformat()}")
            day = output_dir / feed_id / requested_date.strftime("%Y%m%d")
            day.mkdir(parents=True)
            source = day / f"{requested_date:%Y%m%d}0000-123456-{feed_id}.mp3"
            source.write_bytes(b"provider audio")
            return [source]

    JobRunner(
        JobRequest(
            feed_id="90001",
            start_date=first_date,
            end_date=second_date,
            output_dir=tmp_path,
            lan_sync_enabled=True,
            newest_first=False,
        ),
        client=OrderedClient(),  # type: ignore[arg-type]
        lan_sync=FakeLanSync(),  # type: ignore[arg-type]
    ).run()

    assert calls == [
        "lan:2026-07-12",
        "authenticate",
        "website:2026-07-12",
        "lan:2026-07-13",
        "website:2026-07-13",
    ]


def test_completed_lan_queue_day_skips_every_broadcastify_request(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 12)
    day = tmp_path / "90001" / "20260712"
    day.mkdir(parents=True)
    source = day / "202607120000-123456-90001.mp3"
    source.write_bytes(b"peer-completed audio")
    completion_calls: list[tuple[str, date, Path, tuple[Path, ...]]] = []

    class CompletedLanQueue:
        enabled = True

        def sync_day(self, *_args: object, **_kwargs: object) -> LanSyncResult:
            return LanSyncResult(enabled=True, peers_reached=1)

        def wait_for_download_turn(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> LanDownloadTurn:
            return LanDownloadTurn(
                role="completed",
                feed_id="90001",
                archive_date=archive_date.isoformat(),
                block_count=1,
                audio_files=(source,),
            )

    class ForbiddenWebsiteClient:
        def remember_cached_day_complete(
            self,
            feed_id: str,
            requested_date: date,
            output_dir: Path,
            audio_files: tuple[Path, ...],
        ) -> bool:
            completion_calls.append(
                (feed_id, requested_date, output_dir, audio_files)
            )
            return True

        def authenticate(self) -> None:
            raise AssertionError("A follower must not authenticate.")

        def download_day(self, *_args: object, **_kwargs: object) -> list[Path]:
            raise AssertionError("A follower must not use archive endpoints.")

    request = JobRequest(
        feed_id="90001",
        start_date=archive_date,
        end_date=archive_date,
        output_dir=tmp_path,
        lan_sync_enabled=True,
    )
    result = JobRunner(
        request,
        client=ForbiddenWebsiteClient(),  # type: ignore[arg-type]
        lan_sync=CompletedLanQueue(),  # type: ignore[arg-type]
    ).run()

    assert result["days"][0]["audio_files"] == [str(source)]
    assert result["lan_sync"]["acquisition_queue"]["completed"] == 1
    assert completion_calls == [
        ("90001", archive_date, tmp_path, (source,))
    ]


def test_lan_queue_leader_publishes_completion_after_one_upstream_download(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 12)
    calls: list[str] = []

    class Heartbeat:
        warnings: tuple[str, ...] = ()

        def __enter__(self) -> "Heartbeat":
            calls.append("heartbeat:start")
            return self

        def __exit__(self, *_args: object) -> None:
            calls.append("heartbeat:stop")

        def assert_active(self) -> None:
            calls.append("heartbeat:active")

    class LeaderLanQueue:
        enabled = True

        def sync_day(self, *_args: object, **_kwargs: object) -> LanSyncResult:
            calls.append("sync")
            return LanSyncResult(enabled=True, peers_reached=1)

        def wait_for_download_turn(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> LanDownloadTurn:
            calls.append("claim")
            return LanDownloadTurn(
                role="leader",
                feed_id="90001",
                archive_date=archive_date.isoformat(),
                coordinator_url="http://127.0.0.1:8765",
                producer_url="http://127.0.0.1:8766",
                owner_node_id="producer_one",
                lease_token="lease_token_value_that_is_long_enough",
                lease_seconds=90.0,
            )

        def maintain_download_lease(self, _turn: LanDownloadTurn) -> Heartbeat:
            return Heartbeat()

        def finish_download_turn(
            self,
            _turn: LanDownloadTurn,
            *,
            outcome: str,
            block_count: int = 0,
            source_files: tuple[Path, ...] | list[Path] = (),
        ) -> str:
            if outcome == "complete":
                assert len(source_files) == block_count
            calls.append(f"finish:{outcome}:{block_count}")
            return ""

    class UpstreamClient:
        def authenticate(self) -> None:
            calls.append("authenticate")

        def download_day(
            self,
            feed_id: str,
            requested_date: date,
            output_dir: Path,
            **_kwargs: object,
        ) -> list[Path]:
            calls.append("download")
            day = output_dir / feed_id / requested_date.strftime("%Y%m%d")
            day.mkdir(parents=True)
            source = day / "202607120000-123456-90001.mp3"
            source.write_bytes(b"one upstream response")
            return [source]

    request = JobRequest(
        feed_id="90001",
        start_date=archive_date,
        end_date=archive_date,
        output_dir=tmp_path,
        lan_sync_enabled=True,
    )
    JobRunner(
        request,
        client=UpstreamClient(),  # type: ignore[arg-type]
        lan_sync=LeaderLanQueue(),  # type: ignore[arg-type]
    ).run()

    assert calls == [
        "sync",
        "claim",
        "heartbeat:start",
        "authenticate",
        "download",
        "finish:complete:1",
        "heartbeat:stop",
    ]


def test_lan_queue_quota_result_uses_local_next_safe_delay(
    tmp_path: Path,
) -> None:
    archive_date = date(2026, 7, 12)
    published: list[tuple[str, float | None]] = []

    class Heartbeat:
        warnings: tuple[str, ...] = ()

        def __enter__(self) -> "Heartbeat":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def assert_active(self) -> None:
            return None

    class LeaderLanQueue:
        enabled = True

        def sync_day(self, *_args: object, **_kwargs: object) -> LanSyncResult:
            return LanSyncResult(enabled=True, peers_reached=1)

        def wait_for_download_turn(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> LanDownloadTurn:
            return LanDownloadTurn(
                role="leader",
                feed_id="90001",
                archive_date=archive_date.isoformat(),
                coordinator_url="http://127.0.0.1:8765",
                producer_url="http://127.0.0.1:8766",
                owner_node_id="producer_one",
                lease_token="lease_token_value_that_is_long_enough",
                lease_seconds=90.0,
            )

        def maintain_download_lease(self, _turn: LanDownloadTurn) -> Heartbeat:
            return Heartbeat()

        def local_source_files(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> list[Path]:
            return []

        def finish_download_turn(
            self,
            _turn: LanDownloadTurn,
            *,
            outcome: str,
            retry_after_seconds: float | None = None,
            **_kwargs: object,
        ) -> str:
            published.append((outcome, retry_after_seconds))
            return ""

    class LimitedClient:
        def authenticate(self) -> None:
            return None

        def download_day(self, *_args: object, **_kwargs: object) -> list[Path]:
            raise DownloadLimitExceeded("rolling quota reached")

        def archive_quota_status(self) -> dict[str, object]:
            return {"next_request_seconds": 37}

    request = JobRequest(
        feed_id="90001",
        start_date=archive_date,
        end_date=archive_date,
        output_dir=tmp_path,
        lan_sync_enabled=True,
    )
    result = JobRunner(
        request,
        client=LimitedClient(),  # type: ignore[arg-type]
        lan_sync=LeaderLanQueue(),  # type: ignore[arg-type]
    ).run()

    assert published == [("quota_limited", 37.0)]
    assert result["download_limited"] is True


@pytest.mark.parametrize("legacy", [True, False])
def test_master_uses_its_own_transcript_instead_of_follower_variant(
    tmp_path: Path,
    monkeypatch,
    legacy: bool,
) -> None:
    archive_date = date(2026, 7, 14)
    fingerprint = "f" * 64
    calls: list[str] = []
    day = tmp_path / "91059" / "20260714"
    day.mkdir(parents=True)
    source = day / "202607140000-123458-91059.mp3"
    source.write_bytes(b"source")
    variant = (
        day
        / ".broadcastify-derived"
        / fingerprint
        / ("1" * 64)
        / "transcripts"
        / "202607140000-123458-91059.json"
    )
    variant.parent.mkdir(parents=True)
    variant.write_text("{}", encoding="utf-8")

    class VariantTranscriber:
        device = "cpu"
        device_index = 0
        compute_type = "float32"
        processing_fingerprint = fingerprint

        def __init__(self, **kwargs: object) -> None:
            if kwargs.get("load_models", True):
                calls.append("load")

        def current_transcripts(self, _inputs: list[Path]) -> list[Path]:
            return []

        def transcribe_files(self, *_args: object, **_kwargs: object) -> list[Path]:
            calls.append("transcribe")
            transcript = day / "transcripts" / f"{source.stem}.json"
            transcript.parent.mkdir(exist_ok=True)
            transcript.with_suffix(".txt").write_text("master transcript", encoding="utf-8")
            metadata = {} if legacy else {
                "processing_fingerprint": fingerprint,
                "audio_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "rendered_text_sha256": hashlib.sha256(b"master transcript").hexdigest(),
            }
            transcript.write_text(json.dumps(metadata), encoding="utf-8")
            return [transcript]

    class VariantLan:
        enabled = True

        def sync_feed(self, *_args: object, **_kwargs: object) -> LanFeedSyncResult:
            return LanFeedSyncResult(enabled=True)

        def sync_day(self, *_args: object, **_kwargs: object) -> LanSyncResult:
            return LanSyncResult(enabled=True)

        def wait_for_download_turn(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> LanDownloadTurn:
            return LanDownloadTurn(role="uncoordinated")

        def sync_transcripts(
            self,
            *_args: object,
            **_kwargs: object,
        ) -> LanTranscriptSyncResult:
            calls.append("reconcile")
            return LanTranscriptSyncResult(
                enabled=True,
                artifacts_already_local=4,
                transcripts=(variant,),
            )

        def claim_processing_turn(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("reconciled work must not request a processing lease")

    class Client:
        def authenticate(self) -> None:
            calls.append("authenticate")

        def download_day(self, *_args: object, **_kwargs: object) -> list[Path]:
            calls.append("download")
            return [source]

    monkeypatch.setattr("broadcastify_cli.jobs.LocalTranscriber", VariantTranscriber)
    result = JobRunner(
        JobRequest(
            feed_id="91059",
            start_date=archive_date,
            end_date=archive_date,
            output_dir=tmp_path,
            transcribe=True,
            lan_sync_enabled=True,
        ),
        client=Client(),  # type: ignore[arg-type]
        lan_sync=VariantLan(),  # type: ignore[arg-type]
    ).run()

    assert result["days"][0]["transcripts"] != [str(variant)]
    assert result["pending_processing_days"] == []
    assert result["lan_sync"]["processing_queue"]["uncoordinated"] == 1
    assert calls == ["authenticate", "download", "load", "transcribe"]
    # A usable legacy local transcript is not a verifiable LAN result. Publishing
    # it under the current model would leave every follower retrying forever.
    with PipelineSyncStore(tmp_path) as journal:
        published = [event for event in journal.changes(0)["events"] if event["kind"] == "result"]
        assert bool(published) is not legacy
