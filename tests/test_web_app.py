from __future__ import annotations

import http.client
import json
import os
import re
import threading
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import pytest

from broadcastify_cli.analysis import (
    PROMPT_VERSION,
    WEEKLY_PROMPT_VERSION,
    current_weekly_summary_source_fingerprint,
)
from broadcastify_cli.area_watch import (
    AREA_PROMPT_VERSION,
    current_area_story_source_fingerprint,
)
from broadcastify_cli.storage import AnalysisStore
from broadcastify_cli.credential_store import EncryptedCredentialStore
from broadcastify_cli.lan_node import create_lan_node_server
from broadcastify_cli.pipeline_sync import PipelineSyncStore
from broadcastify_cli.web_app import (
    FeedScheduleCoordinator,
    JobManager,
    JobRecord,
    WebRequestError,
    _area_stories_for_web,
    _select_account_profile,
    create_server,
)


pytestmark = pytest.mark.usefixtures("fast_server_shutdown")


def _request(
    connection: http.client.HTTPConnection,
    method: str,
    path: str,
    *,
    cookie: str = "",
    token: str = "",
    body: dict[str, object] | None = None,
) -> tuple[http.client.HTTPResponse, bytes]:
    headers: dict[str, str] = {}
    payload = None
    if cookie:
        headers["Cookie"] = cookie
    if token:
        headers["X-Radio-Archive-Token"] = token
    if body is not None:
        headers["Content-Type"] = "application/json"
        payload = json.dumps(body)
    connection.request(method, path, body=payload, headers=headers)
    response = connection.getresponse()
    return response, response.read()


def _retained_day(
    root: Path,
    database: Path,
    *,
    prompt_version: str = PROMPT_VERSION,
) -> None:
    day = root / "90001" / "20260712"
    transcript = day / "transcripts" / "combined_90001_20260712.json"
    audio = day / "combined_90001_20260712.mp3"
    transcript.parent.mkdir(parents=True)
    audio.write_bytes(b"0123456789")
    transcript.write_text(
        json.dumps(
            {
                "duration": 12.0,
                "diarization_completed": True,
                "segments": [
                    {
                        "start": 1.0,
                        "end": 2.5,
                        "speaker": "SPEAKER_00",
                        "text": "Unit responding to the retained call.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with AnalysisStore(database) as store:
        imported = store.import_transcript("90001", date(2026, 7, 12), transcript, audio)
        incident_ids = store.replace_incidents(
            imported.day_id,
            [
                {
                    "fingerprint": "web-redaction-boundary",
                    "event_type": "welfare_check",
                    "title": "Welfare check requested",
                    "summary": "Radio traffic requested a welfare check.",
                    "location": "Retained Place",
                    "start_seconds": 1.0,
                    "end_seconds": 2.5,
                    "priority": 2,
                    "confidence": 0.9,
                    "evidence": [
                        {
                            "segment_index": 0,
                            "start_seconds": 1.0,
                            "end_seconds": 2.5,
                            "speaker": "SPEAKER_00",
                            "text": "Check the welfare of Jordan Example at the retained location.",
                        }
                    ],
                }
            ],
            model="test",
            prompt_version=prompt_version,
        )
        store.save_daily_summary(
            imported.day_id,
            "One retained dispatch call.",
            incident_ids,
            model="test",
            prompt_version=prompt_version,
            transcript_sha256=imported.transcript_sha256,
        )
        store.save_feed_catalog([{"feed_id": "90001", "name": "Example City Public Safety"}])


def test_web_schedule_coordinator_claims_and_finishes_due_feed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "analysis.sqlite3"
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER", str(tmp_path / "quota.sqlite3")
    )
    with AnalysisStore(database) as store:
        saved = store.save_feed_schedule(
            {
                "feed_id": "90001",
                "feed_name": "Example Public Safety",
                "run_time_local": "00:00",
                "lookback_days": 1,
                "job": {"combine": False, "transcribe": False},
            }
        )

    class FakeJobs:
        output_dir = tmp_path / "selected-library"

        def start(self, command: str, payload: dict[str, object]) -> dict[str, object]:
            assert command == "run-scheduled"
            assert payload["job"]["feed_id"] == "90001"  # type: ignore[index]
            assert payload["job"]["output_dir"] == str(self.output_dir.resolve())  # type: ignore[index]
            assert payload["job"]["max_processing_days"] == 1  # type: ignore[index]
            return {"id": "scheduled-job"}

        def get(self, job_id: str) -> dict[str, object]:
            assert job_id == "scheduled-job"
            return {
                "status": "completed",
                "result": {
                    "type": "scheduled_complete",
                    "result": {"download_limited": False},
                },
            }

    coordinator = FeedScheduleCoordinator(  # type: ignore[arg-type]
        FakeJobs(), database, tmp_path, poll_seconds=0.05
    )
    coordinator.check_once()
    coordinator.check_once()

    with AnalysisStore(database) as store:
        result = store.list_feed_schedules()[0]
    assert result["id"] == saved["id"]
    assert result["state"] == "complete"
    assert result["last_run_date"] == date.today().isoformat()


@pytest.mark.parametrize("exhausted", [False, True])
def test_web_schedule_pool_hands_off_acquisition_before_model_work(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exhausted: bool,
) -> None:
    database = tmp_path / "analysis.sqlite3"
    with AnalysisStore(database) as store:
        store.save_feed_schedule(
            {
                "feed_id": "90001",
                "feed_name": "Example Public Safety",
                "run_time_local": "00:00",
                "lookback_days": 1,
                "account_profile_id": "automatic",
                "job": {
                    "combine": True,
                    "transcribe": True,
                    "diarize": True,
                },
                "analyze": True,
            }
        )

    monkeypatch.setattr(
        "broadcastify_cli.web_app._account_pool_profiles",
        lambda _working_dir, _credential_store: {
            "authorized": True,
            "configured_profile_ids": ["default", "secondary"],
            "quota": {"next_request_at": ""},
        },
    )

    class FakeJobs:
        output_dir = tmp_path / "selected-library"
        credential_store = object()
        started: list[dict[str, object]] = []

        def start(self, command: str, payload: dict[str, object]) -> dict[str, object]:
            assert command == "run-scheduled"
            if payload.get("exclude_account_profile_ids") == ["default", "secondary"]:
                raise WebRequestError(429, "No archive allowance remains.")
            self.started.append(json.loads(json.dumps(payload)))
            return {"id": f"scheduled-job-{len(self.started)}"}

        def get(self, job_id: str) -> dict[str, object]:
            snapshots = {
                "scheduled-job-1": {
                    "status": "completed",
                    "account_profile_id": "default",
                    "result": {
                        "type": "scheduled_complete",
                        "result": {"download_limited": True},
                    },
                },
                "scheduled-job-2": {
                    "status": "completed",
                    "account_profile_id": "secondary",
                    "result": {
                        "type": "scheduled_complete",
                        "result": {"download_limited": exhausted},
                    },
                },
                "scheduled-job-3": {
                    "status": "completed",
                    "account_profile_id": "secondary",
                    "result": {
                        "type": "scheduled_complete",
                        "result": {
                            "download_limited": False,
                            "missing_days": [],
                            "pending_processing_days": [],
                        },
                    },
                },
            }
            return snapshots[job_id]

    jobs = FakeJobs()
    coordinator = FeedScheduleCoordinator(  # type: ignore[arg-type]
        jobs, database, tmp_path, poll_seconds=0.05
    )
    coordinator.check_once()
    coordinator.check_once()
    coordinator.check_once()
    coordinator.check_once()

    assert len(jobs.started) == 3
    primary, secondary, processing = jobs.started
    assert primary["account_profile_id"] == "automatic"
    assert primary["exclude_account_profile_ids"] == []
    assert primary["analyze"] is False
    assert primary["job"]["combine"] is False  # type: ignore[index]
    assert primary["job"]["transcribe"] is False  # type: ignore[index]
    assert primary["job"]["diarize"] is False  # type: ignore[index]
    assert "max_processing_days" not in primary["job"]  # type: ignore[operator]
    assert secondary["account_profile_id"] == "automatic"
    assert secondary["exclude_account_profile_ids"] == ["default"]
    assert secondary["analyze"] is False
    assert processing["account_profile_id"] == "secondary"
    assert processing["exclude_account_profile_ids"] == []
    assert processing["analyze"] is True
    assert processing["job"]["combine"] is True  # type: ignore[index]
    assert processing["job"]["transcribe"] is True  # type: ignore[index]
    assert processing["job"]["diarize"] is True  # type: ignore[index]
    assert processing["job"]["max_processing_days"] == 1  # type: ignore[index]
    assert processing["job"]["local_only"] is True  # type: ignore[index]
    with AnalysisStore(database) as store:
        result = store.list_feed_schedules()[0]
    assert result["state"] == ("waiting_quota" if exhausted else "complete")
    assert bool(result["last_run_date"]) is not exhausted


def test_web_schedule_coordinator_retries_deferred_missing_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "analysis.sqlite3"
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER", str(tmp_path / "quota.sqlite3")
    )
    with AnalysisStore(database) as store:
        store.save_feed_schedule(
            {
                "feed_id": "90001",
                "feed_name": "Example Public Safety",
                "run_time_local": "00:00",
                "lookback_days": 1,
                "backfill_start_date": "2026-07-03",
                "job": {"combine": False, "transcribe": False},
            }
        )

    class FakeJobs:
        output_dir = tmp_path / "selected-library"

        def start(self, command: str, payload: dict[str, object]) -> dict[str, object]:
            assert command == "run-scheduled"
            assert payload["job"]["start_date"] == "2026-07-03"  # type: ignore[index]
            return {"id": "scheduled-job"}

        def get(self, job_id: str) -> dict[str, object]:
            assert job_id == "scheduled-job"
            return {
                "status": "completed",
                "result": {
                    "type": "scheduled_complete",
                    "result": {
                        "download_limited": False,
                        "missing_days": ["2026-07-04"],
                    },
                },
            }

    coordinator = FeedScheduleCoordinator(  # type: ignore[arg-type]
        FakeJobs(), database, tmp_path, poll_seconds=0.05
    )
    coordinator.check_once()
    coordinator.check_once()

    with AnalysisStore(database) as store:
        result = store.list_feed_schedules()[0]
    assert result["state"] == "deferred"
    assert result["last_run_date"] == ""
    assert result["backfill_start_date"] == "2026-07-03"
    assert result["due"] is False


@pytest.mark.parametrize("speaker_job", [False, True])
def test_web_schedule_coordinator_retries_peer_owned_model_days(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    speaker_job: bool,
) -> None:
    database = tmp_path / "analysis.sqlite3"
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER", str(tmp_path / "quota.sqlite3")
    )
    with AnalysisStore(database) as store:
        store.save_feed_schedule(
            {
                "feed_id": "91059",
                "feed_name": "Example Public Safety",
                "run_time_local": "00:00",
                "lookback_days": 1,
                "backfill_start_date": "2026-07-03",
                "job": {"combine": True, "transcribe": True},
            }
        )

    class FakeJobs:
        output_dir = tmp_path / "selected-library"

        def start(self, command: str, _payload: dict[str, object]) -> dict[str, object]:
            assert command == "run-scheduled"
            return {"id": "scheduled-job"}

        def get(self, _job_id: str) -> dict[str, object]:
            return {
                "status": "completed",
                "result": {
                    "type": "scheduled_complete",
                    "result": {
                        "download_limited": False,
                        "missing_days": [],
                        "pending_processing_days": ["2026-07-04"],
                        "waiting_for_speakers": speaker_job,
                    },
                },
            }

    coordinator = FeedScheduleCoordinator(  # type: ignore[arg-type]
        FakeJobs(), database, tmp_path, poll_seconds=0.05
    )
    coordinator.check_once()
    coordinator.check_once()

    with AnalysisStore(database) as store:
        result = store.list_feed_schedules()[0]
        finished = datetime.fromisoformat(result["last_finished_at"])
        assert store.claim_due_feed_schedule(now=finished + timedelta(seconds=30)) is None
        retry = store.claim_due_feed_schedule(now=finished + timedelta(minutes=2))
        assert (retry is not None) == speaker_job
    assert result["state"] == "deferred"
    assert result["last_run_date"] == ""
    assert result["backfill_start_date"] == "2026-07-03"


def test_loopback_web_app_serves_library_transcript_and_media(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER",
        str(tmp_path / "archive-quota.sqlite3"),
    )
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database)
    server = create_server(output, database, port=0, working_dir=tmp_path)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        response, body = _request(connection, "GET", "/")
        assert response.status == 200
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        token_match = re.search(rb'<meta name="app-token" content="([^"]+)">', body)
        assert cookie.startswith("radio_archive_session=")
        assert token_match is not None
        # Fetch the assets this page actually ships, rather than inventorying
        # implementation strings or pinning a cache-busting version.
        script = re.search(rb'<script src="([^"]+)"', body)
        stylesheet = re.search(rb'<link rel="stylesheet" href="([^"]+)"', body)
        assert script is not None and stylesheet is not None
        token = token_match.group(1).decode()

        response, body = _request(connection, "GET", "/api/system-activity")
        assert response.status == 403
        assert b"session" in body.lower()

        response, body = _request(connection, "GET", "/static/favicon.svg")
        assert response.status == 200
        assert response.getheader("Content-Type") == "image/svg+xml"
        assert b"<svg" in body

        for asset in (script, stylesheet):
            response, body = _request(connection, "GET", asset.group(1).decode())
            assert response.status == 200
            assert len(body) > 0

        response, body = _request(connection, "GET", "/api/bootstrap", cookie=cookie)
        bootstrap = json.loads(body)
        assert response.status == 200
        assert bootstrap["summary"]["day_count"] == 1
        assert bootstrap["days"][0]["feed_name"] == "Example City Public Safety"
        response, notices = _request(connection, "GET", "/api/notices", cookie=cookie)
        assert response.status == 200
        alerts = json.loads(notices)["items"]
        assert any(a["kind"] == "reports" and "2026-07-12" in a["message"] for a in alerts)
        assert b"Jordan" not in notices and b"Example City" not in notices
        assert bootstrap["runtime"]["loopback_only"] is True
        assert bootstrap["runtime"]["processing_defaults"] == {}
        assert bootstrap["runtime"]["storage_ready"] is True
        assert isinstance(bootstrap["runtime"]["account"]["configured"], bool)
        assert "credentials" in bootstrap["runtime"]
        assert bootstrap["runtime"]["lan_sync"]["sharing_enabled"] is False
        assert bootstrap["runtime"]["archive_quota"]["provider_limit"] == 250
        assert bootstrap["runtime"]["archive_quota"]["automated_limit"] == 248
        assert bootstrap["runtime"]["archive_quota"]["user_reserve"] == 2
        assert bootstrap["runtime"]["archive_quota"]["remaining"] == 248
        assert bootstrap["schedules"] == []

        response, body = _request(
            connection,
            "GET",
            "/api/system-activity",
            cookie=cookie,
        )
        activity = json.loads(body)
        assert response.status == 200
        assert response.getheader("Cache-Control") == "no-store"
        assert activity["protocol"] == "radio-archive-lan/1"
        assert activity["scheduler"]["active"] is None
        assert activity["scheduler"]["schedules"] == []
        assert activity["activity"]["acquisition"] is None
        assert activity["activity"]["processing"] == []
        assert activity["reconciliation"]["enabled"] is False
        assert activity["account_pool"]["quota"]["remaining"] == 248

        response, body = _request(
            connection,
            "POST",
            "/api/schedules",
            cookie=cookie,
            token=token,
            body={
                "feed_id": "90001",
                "feed_name": "Example City Public Safety",
                "run_time_local": "23:59",
                "lookback_days": 2,
                "backfill_start_date": "2026-07-01",
                "recurring_catch_up": True,
                "enabled": False,
                "analyze": True,
                "job": {"combine": True, "transcribe": True, "diarize": True},
            },
        )
        saved_schedule = json.loads(body)["schedule"]
        assert response.status == 200
        assert saved_schedule["feed_id"] == "90001"
        assert saved_schedule["job"]["download_jobs"] == 1
        assert saved_schedule["backfill_start_date"] == "2026-07-01"
        assert saved_schedule["recurring_catch_up"] is True

        response, body = _request(
            connection,
            "POST",
            f"/api/schedules/{saved_schedule['id']}/delete",
            cookie=cookie,
            token=token,
            body={},
        )
        assert response.status == 200
        assert json.loads(body)["deleted"] is True

        response, body = _request(
            connection,
            "GET",
            "/api/day?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        detail = json.loads(body)
        assert response.status == 200
        assert detail["summary"] == "One retained dispatch call."
        assert detail["audio_url"].startswith("/media?path=")
        assert len(detail["incidents"]) == 1
        assert detail["incidents"][0]["quote_redacted"] is False
        assert detail["incidents"][0]["quote"] == (
            "Check the welfare of Jordan Example at the retained location."
        )

        response, body = _request(
            connection,
            "GET",
            "/api/transcript?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        transcript = json.loads(body)
        assert response.status == 200
        assert transcript["total"] == 1
        assert transcript["segments"][0]["speaker"] == "SPEAKER_00"

        connection.request(
            "GET",
            detail["audio_url"],
            headers={"Cookie": cookie, "Range": "bytes=2-5"},
        )
        media = connection.getresponse()
        assert media.status == 206
        assert media.read() == b"2345"

        response, body = _request(
            connection,
            "POST",
            "/api/jobs",
            cookie=cookie,
            body={"command": "diagnostics", "payload": {}},
        )
        assert response.status == 403
        assert "token" in json.loads(body)["error"].lower()

        response, body = _request(
            connection,
            "POST",
            "/api/jobs",
            cookie=cookie,
            token=token,
            body={"command": "not-supported", "payload": {}},
        )
        assert response.status == 400
        assert "not supported" in json.loads(body)["error"].lower()
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_web_credentials_are_encrypted_server_side_and_only_previewed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("BROADCASTIFY_USERNAME", raising=False)
    monkeypatch.delenv("BROADCASTIFY_PASSWORD", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    output = tmp_path / "archives"
    output.mkdir()
    credential_path = tmp_path / "credentials.enc"
    server = create_server(
        output,
        port=0,
        working_dir=tmp_path,
        credential_store_path=credential_path,
    )
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_port,
        timeout=5,
    )
    try:
        response, body = _request(connection, "GET", "/")
        assert response.status == 200
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        token_match = re.search(rb'<meta name="app-token" content="([^"]+)">', body)
        assert token_match is not None
        token = token_match.group(1).decode()

        response, body = _request(
            connection,
            "POST",
            "/api/credentials",
            cookie=cookie,
            token=token,
            body={
                "kind": "broadcastify",
                "action": "save",
                "username": "example-user",
                "secret": "example-password",
            },
        )
        assert response.status == 200
        payload = json.loads(body)
        assert payload["credentials"]["broadcastify"]["password_preview"] == "ex••••"
        assert b"example-password" not in body

        response, body = _request(
            connection,
            "POST",
            "/api/credentials",
            cookie=cookie,
            token=token,
            body={
                "kind": "huggingface",
                "action": "save",
                "secret": "hf_example_read_token_123",
            },
        )
        assert response.status == 200
        payload = json.loads(body)
        assert payload["credentials"]["huggingface"]["token_preview"] == "hf_examp••••"
        assert b"hf_example_read_token_123" not in body

        encrypted = credential_path.read_text(encoding="utf-8")
        assert "example-user" not in encrypted
        assert "example-password" not in encrypted
        assert "hf_example_read_token_123" not in encrypted

        response, body = _request(
            connection,
            "GET",
            "/api/bootstrap",
            cookie=cookie,
        )
        assert response.status == 200
        credentials = json.loads(body)["runtime"]["credentials"]
        assert credentials["broadcastify"]["username"] == "example-user"
        assert credentials["broadcastify"]["password_preview"] == "ex••••"
        assert credentials["huggingface"]["token_preview"] == "hf_examp••••"
        assert "example-password" not in body.decode()
        assert "hf_example_read_token_123" not in body.decode()

        for kind in ("broadcastify", "huggingface"):
            response, _body = _request(
                connection,
                "POST",
                "/api/credentials",
                cookie=cookie,
                token=token,
                body={"kind": kind, "action": "clear"},
            )
            assert response.status == 200
        assert not credential_path.exists()
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
    thread.join(timeout=3)


def test_web_authorized_account_pool_exposes_two_isolated_profiles_and_rotates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER",
        str(tmp_path / "archive-quota.sqlite3"),
    )
    (tmp_path / ".env").write_text(
        "BROADCASTIFY_USERNAME=primary-user\n"
        "BROADCASTIFY_PASSWORD=primary-secret\n",
        encoding="utf-8",
    )
    (tmp_path / ".env.accounts").write_text(
        "BROADCASTIFY_AUTHORIZED_ACCOUNT_POOL=true\n"
        "BROADCASTIFY_ACCOUNT_PROFILES=secondary\n"
        "BROADCASTIFY_ACCOUNT_SECONDARY_USERNAME=secondary-user\n"
        "BROADCASTIFY_ACCOUNT_SECONDARY_PASSWORD=secondary-secret\n",
        encoding="utf-8",
    )
    output = tmp_path / "archives"
    output.mkdir()
    credential_path = tmp_path / "credentials.enc"
    server = create_server(
        output,
        port=0,
        working_dir=tmp_path,
        credential_store_path=credential_path,
    )
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_port,
        timeout=5,
    )
    try:
        response, body = _request(connection, "GET", "/")
        assert response.status == 200
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        response, body = _request(
            connection,
            "GET",
            "/api/bootstrap",
            cookie=cookie,
        )
        assert response.status == 200
        bootstrap = json.loads(body)
        pool = bootstrap["runtime"]["account_pool"]
        assert pool["authorized"] is True
        assert pool["configured_profile_ids"] == ["default", "secondary"]
        assert [value["id"] for value in pool["profiles"]] == [
            "default",
            "secondary",
        ]
        assert pool["quota"]["account_count"] == 2
        assert pool["quota"]["provider_limit"] == 500
        assert pool["quota"]["automated_limit"] == 498
        assert pool["quota"]["user_reserve"] == 2
        assert b"primary-secret" not in body
        assert b"secondary-secret" not in body

        store = EncryptedCredentialStore(credential_path)
        assert _select_account_profile(tmp_path, store, "automatic") == "secondary"
        assert _select_account_profile(
            tmp_path,
            store,
            "automatic",
            excluded_profile_ids={"default"},
        ) == "secondary"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_web_quota_coordinator_accepts_current_provider_archive_ids(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "BROADCASTIFY_QUOTA_LEDGER",
        str(tmp_path / "archive-quota.sqlite3"),
    )
    monkeypatch.setenv("BROADCASTIFY_LAN_SHARING", "true")
    output = tmp_path / "archives"
    output.mkdir()
    server = create_server(output, port=0, working_dir=tmp_path)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        server.server_port,
        timeout=5,
    )
    try:
        response, body = _request(
            connection,
            "POST",
            "/api/lan/v1/quota/reserve",
            body={
                "account_profile_id": "default",
                "feed_id": "45090",
                "archive_date": "2026-08-15",
                "archive_id": "45090-1786766400",
            },
        )
        assert response.status == 200
        request_id = int(json.loads(body)["request_id"])

        response, _body = _request(
            connection,
            "POST",
            "/api/lan/v1/quota/finish",
            body={
                "account_profile_id": "default",
                "request_id": request_id,
                "outcome": "http_200",
                "http_status": 200,
            },
        )
        assert response.status == 200
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_loopback_web_app_hides_stale_daily_claims(tmp_path: Path) -> None:
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database, prompt_version="older-evidence-rules")
    server = create_server(output, database, port=0, working_dir=Path.cwd())
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]

        response, body = _request(connection, "GET", "/api/bootstrap", cookie=cookie)
        bootstrap = json.loads(body)
        assert response.status == 200
        assert bootstrap["days"][0]["has_analysis"] is False
        assert bootstrap["days"][0]["has_stale_analysis"] is True
        assert bootstrap["days"][0]["primary_action"] == "continue_local"

        response, body = _request(
            connection,
            "GET",
            "/api/day?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        detail = json.loads(body)
        assert response.status == 200
        assert detail["summary"] == ""
        assert detail["incidents"] == []
        assert detail["state"]["has_stale_analysis"] is True
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_loopback_web_app_keeps_indexed_search_after_audio_refresh(
    tmp_path: Path,
) -> None:
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database)
    audio = output / "90001" / "20260712" / "combined_90001_20260712.mp3"
    audio.write_bytes(b"refreshed combined recording")
    future = time.time() + 10
    os.utime(audio, (future, future))
    server = create_server(output, database, port=0, working_dir=tmp_path)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]

        response, body = _request(
            connection, "GET", "/api/bootstrap", cookie=cookie
        )
        day = json.loads(body)["days"][0]
        assert response.status == 200
        assert day["has_transcript"] is False
        assert day["has_stale_transcript"] is True
        assert day["has_analysis"] is False
        assert day["segment_count"] == 0
        assert day["incident_count"] == 0

        response, body = _request(
            connection,
            "GET",
            "/api/day?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        detail = json.loads(body)
        assert response.status == 200
        assert detail["summary"] == "One retained dispatch call."
        assert len(detail["incidents"]) == 1
        assert detail["audio_url"] == ""
        assert detail["state"]["evidence_update_pending"] is True

        response, body = _request(
            connection,
            "GET",
            "/api/transcript?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        transcript = json.loads(body)
        assert response.status == 200
        assert transcript["segments"][0]["text"] == "Unit responding to the retained call."
        assert transcript["total"] == 1
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_loopback_web_app_search_switches_revision_only_after_import(
    tmp_path: Path,
) -> None:
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database)
    transcript_path = (
        output
        / "90001"
        / "20260712"
        / "transcripts"
        / "combined_90001_20260712.json"
    )
    transcript_path.write_text(
        json.dumps(
            {
                "duration": 12.0,
                "diarization_completed": True,
                "segments": [
                    {
                        "start": 3.0,
                        "end": 4.0,
                        "speaker": "SPEAKER_01",
                        "text": "Current file text.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    server = create_server(output, database, port=0, working_dir=tmp_path)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]

        response, body = _request(
            connection, "GET", "/api/bootstrap", cookie=cookie
        )
        day = json.loads(body)["days"][0]
        assert response.status == 200
        assert day["has_transcript"] is True
        assert day["has_imported_transcript"] is False
        assert day["has_analysis"] is False

        response, body = _request(
            connection,
            "GET",
            "/api/transcript?feed_id=90001&date=2026-07-12",
            cookie=cookie,
        )
        payload = json.loads(body)
        assert response.status == 200
        assert payload["total"] == 1
        assert payload["segments"][0]["text"] == "Unit responding to the retained call."
        with AnalysisStore(database) as store:
            store.import_transcript("90001", date(2026, 7, 12), transcript_path,
                                    output / "90001" / "20260712" / "combined_90001_20260712.mp3")
        response, body = _request(connection, "GET",
            "/api/transcript?feed_id=90001&date=2026-07-12", cookie=cookie)
        assert response.status == 200
        assert json.loads(body)["segments"][0]["text"] == "Current file text."
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_loopback_web_app_hides_saved_week_after_current_daily_summary_changes(
    tmp_path: Path,
) -> None:
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database)
    week_ending = date(2026, 7, 12)
    with AnalysisStore(database) as store:
        fingerprint = current_weekly_summary_source_fingerprint(
            store,
            "90001",
            date(2026, 7, 6),
            week_ending,
        )
        store.save_weekly_summary(
            "90001",
            date(2026, 7, 6),
            week_ending,
            "Current saved week.",
            [],
            1,
            1,
            "test",
            WEEKLY_PROMPT_VERSION,
            fingerprint,
        )

    server = create_server(output, database, port=0, working_dir=Path.cwd())
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        endpoint = "/api/saved-week?feed_id=90001&week_ending=2026-07-12"

        response, body = _request(connection, "GET", endpoint, cookie=cookie)
        current = json.loads(body)
        assert response.status == 200
        assert current["stale"] is False
        assert current["result"]["summary"] == "Current saved week."

        with AnalysisStore(database) as store:
            day = store.get_day("90001", week_ending)
            assert day is not None
            store.save_daily_summary(
                int(day["id"]),
                "A newer current daily summary.",
                [],
                model="test",
                prompt_version=PROMPT_VERSION,
                transcript_sha256=str(day["transcript_sha256"]),
            )
        response, body = _request(connection, "GET", endpoint, cookie=cookie)
        stale = json.loads(body)
        assert response.status == 200
        assert stale["stale"] is True
        assert stale["result"] is None
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_loopback_web_app_hides_saved_area_after_current_incidents_change(
    tmp_path: Path,
) -> None:
    output = tmp_path / "archives"
    database = output / "broadcastify-analysis.sqlite3"
    _retained_day(output, database)
    archive_date = date(2026, 7, 12)
    with AnalysisStore(database) as store:
        profile = store.save_area_profile(
            "ExampleArea",
            ["00000"],
            [{"feed_id": "90001", "name": "Example Public Safety"}],
        )
        fingerprint = current_area_story_source_fingerprint(
            store,
            profile,
            archive_date,
            archive_date,
        )
        store.save_area_story_digest(
            int(profile["id"]),
            archive_date,
            archive_date,
            "Current saved area brief.",
            [],
            {"incident_prompt_version": PROMPT_VERSION},
            "test",
            AREA_PROMPT_VERSION,
            fingerprint,
        )

    server = create_server(output, database, port=0, working_dir=Path.cwd())
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        endpoint = "/api/saved-area-digest?profile_name=ExampleArea"

        response, body = _request(connection, "GET", endpoint, cookie=cookie)
        current = json.loads(body)
        assert response.status == 200
        assert current["stale"] is False
        assert current["result"]["summary"] == "Current saved area brief."

        with AnalysisStore(database) as store:
            day = store.get_day("90001", archive_date)
            assert day is not None
            incident_ids = store.replace_incidents(
                int(day["id"]),
                [
                    {
                        "fingerprint": "new-current-area-incident",
                        "event_type": "fire",
                        "title": "New current incident",
                        "summary": "A new current incident was extracted.",
                        "location": "Example Place",
                        "start_seconds": 3.0,
                        "end_seconds": 4.0,
                        "priority": 4,
                        "confidence": 0.9,
                        "evidence": [],
                        "attributes": {},
                    }
                ],
                model="test",
                prompt_version=PROMPT_VERSION,
            )
            store.save_daily_summary(
                int(day["id"]),
                "A newer current daily summary.",
                incident_ids,
                model="test",
                prompt_version=PROMPT_VERSION,
                transcript_sha256=str(day["transcript_sha256"]),
            )

        response, body = _request(connection, "GET", endpoint, cookie=cookie)
        stale = json.loads(body)
        assert response.status == 200
        assert stale["stale"] is True
        assert stale["result"] is None
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_web_app_allows_explicit_trusted_lan_binding(tmp_path: Path) -> None:
    server = create_server(tmp_path, host="0.0.0.0", port=0)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        response, body = _request(connection, "GET", "/health")
        assert response.status == 200
        assert json.loads(body) == {"status": "ok", "scope": "trusted-lan"}

        response, body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        assert response.status == 200
        response, body = _request(connection, "GET", "/api/bootstrap", cookie=cookie)
        assert response.status == 200
        runtime = json.loads(body)["runtime"]
        assert runtime["loopback_only"] is False
        assert runtime["access_scope"] == "trusted-lan"
        assert runtime["bind_host"] == "0.0.0.0"
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_archive_care_requires_original_proof_and_only_exports_missing_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    from broadcastify_cli.archive_cache import remember_archive_identity, remember_complete_archive_day
    from broadcastify_cli.archive_health import inventory, recover_missing, verify_originals

    day = date(2026, 7, 12)
    root, nas = tmp_path / "local", tmp_path / "primary"
    local = root / "90001" / "20260712"
    remote = nas / "90001" / "20260712"
    local.mkdir(parents=True)
    remote.mkdir(parents=True)
    names = ["202607120000-111-90001.mp3", "202607120030-112-90001.mp3"]
    for n, name in enumerate(names):
        block = remote / name
        block.write_bytes(b"first" if not n else b"second")
        remember_archive_identity(remote, "90001", day, str(n + 1), block, listing_prefix=name[:12])
    (local / names[0]).write_bytes(b"first")
    (local / "combined_90001_20260712.manifest.json").write_text(json.dumps({
        "combined_file": "combined_90001_20260712.mp3", "feed_id": "90001",
        "archive_date": day.isoformat(), "timeline_version": 2,
        "sources": [dict(source_file=name, combined_start_seconds=i*1800, trimmed_duration_seconds=1800)
                    for i, name in enumerate(names)],
    }), encoding="utf-8")
    monkeypatch.setenv("BROADCASTIFY_LAN_SYNC_KEY", "test-only")
    (tmp_path / ".env").write_text(
        "BROADCASTIFY_LAN_SHARING=true\nBROADCASTIFY_LAN_ROLE=follower\n"
        "BROADCASTIFY_LAN_DISCOVERY_ENABLED=false\nBROADCASTIFY_PRIMARY_STORAGE=true\n"
        "BROADCASTIFY_LAN_MASTER_URL=http://127.0.0.1:1\nBROADCASTIFY_LAN_SYNC_KEY=test-only\n",
        encoding="utf-8")
    server = create_server(nas, nas / "test.sqlite3", port=0, working_dir=tmp_path)
    server.quiet = True
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    peer = f"http://127.0.0.1:{server.server_port}"
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    try:
        # A receipt for a published result alone is not proof of its original blocks.
        with PipelineSyncStore(root) as journal:
            seq = journal.record_result("90001", day, "a"*64)
            assert journal.await_storage_receipt(peer, seq, "90001", day, b"result")
            assert journal.confirm_storage_receipt(peer, seq, hashlib.sha256(b"result").hexdigest())
            before = inventory(root, peer)
            assert before["receipts"] == 1 and before["days"][0]["missing"] == 1
            assert before["outside_bytes"] == 0
            journal.record_result("90001", day, "b"*64)
            assert inventory(root, peer)["receipts"] == 0
        with pytest.raises(ValueError, match="not proven"):
            recover_missing(root, "90001", day, peer)
        assert remember_complete_archive_day(remote, "90001", day, ["1", "2"])
        recovered = Path(recover_missing(root, "90001", day, peer)["preview"])
        assert (recovered / names[1]).read_bytes() == b"second"
        assert not (local / names[1]).exists() and not (recovered / names[0]).exists()
        assert recover_missing(root, "90001", day, peer)["preview"] == str(recovered)
        (local / names[0]).write_bytes(b"other")
        with pytest.raises(ValueError, match="conflict"):
            recover_missing(root, "90001", day, peer)
        assert (local / names[0]).read_bytes() == b"other"
        assert (recovered / names[1]).read_bytes() == b"second"
        # A warm, metadata-only cache can hide a same-size replacement. A
        # storage decision needs an independent read of each original.
        import os
        (local / names[0]).write_bytes(b"first")
        (local / names[1]).write_bytes(b"second")

        def check(keep):
            view = inventory(root, peer, keep_days=keep)
            verify_originals(root, view, peer, lambda *_: None)
            return view

        server.state.lan_catalog.inventory("90001", day)
        assert check(7)["verified_bytes"] == 11
        block = remote / names[1]
        stamp = block.stat()
        block.write_bytes(b"damage")
        os.utime(block, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        damaged = check(7)
        assert damaged["verified_bytes"] == 0 and damaged["rejected"] == 1
        assert check(3650)["rejected"] == 0
        assert (local / names[1]).read_bytes() == b"second" and block.read_bytes() == b"damage"
        block.write_bytes(b"second")
        assert remember_complete_archive_day(remote, "90001", day, ["1"])
        partial = check(7)
        assert partial["verified_bytes"] == 0 and partial["no_proof"] == 1
        session, _ = _request(conn, "GET", "/")
        access = dict(cookie=session.getheader("Set-Cookie").split(";", 1)[0],
                      token=server.state.session_token)
        route = "/api/archive-care"
        body = dict(action="inventory", keep_days=30)
        assert _request(conn, "POST", route, body=body)[0].status == 403
        response, payload = _request(conn, "POST", route, body=body, **access)
        assert response.status == 200 and json.loads(payload)["days"][0]["feed"] == "90001"
        assert _request(conn, "POST", route, body=dict(action="recover"), **access)[0].status == 400
    finally:
        conn.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_follower_web_relays_selected_feed_work_and_saved_intent_to_windows_master(
    tmp_path: Path,
) -> None:
    master_root = tmp_path / "windows-archive"
    master_database = master_root / "broadcastify-analysis.sqlite3"
    master_working = tmp_path / "windows-data"
    master_working.mkdir()
    master_day = master_root / "90002" / "20260701"
    master_day.mkdir(parents=True)
    (master_day / "202607010000-1-90002.mp3").write_bytes(b"retained source")
    with PipelineSyncStore(master_root) as pipeline:
        pipeline.record_source("90002", date(2026, 7, 1))
        pipeline.record_source("90002", date(2026, 7, 31))
    master = create_lan_node_server(
        master_root,
        host="127.0.0.1",
        port=0,
        sync_key="relay-test-key",
        discovery_enabled=False,
        role="master",
        working_dir=master_working,
        database_path=master_database,
        job_relay_enabled=True,
    )
    master.quiet = True  # type: ignore[attr-defined]
    master_jobs = master.job_manager  # type: ignore[attr-defined]
    captured: dict[str, object] = {}
    snapshot = {
        "id": "0123456789abcdef",
        "command": "ask",
        "feed_id": "90002",
        "status": "running",
        "created_at": "2026-08-20T00:00:00+00:00",
        "started_at": "2026-08-20T00:00:01+00:00",
        "finished_at": "",
        "events": [],
        "result": None,
        "error": "",
    }

    def start_master_job(command: str, payload: dict[str, object]) -> dict[str, object]:
        if command == "search":
            raise WebRequestError(
                409,
                "Another archive or model job is already active.",
            )
        captured["command"] = command
        captured["payload"] = dict(payload)
        return dict(snapshot)

    def get_master_job(job_id: str) -> dict[str, object]:
        captured["get_job_id"] = job_id
        return dict(snapshot)

    def cancel_master_job(job_id: str) -> dict[str, object]:
        captured["cancel_job_id"] = job_id
        return {**snapshot, "status": "canceling"}

    master_jobs.start = start_master_job
    master_jobs.get = get_master_job
    master_jobs.cancel = cancel_master_job
    master_thread = threading.Thread(target=master.serve_forever, daemon=True)
    master_thread.start()

    follower_root = tmp_path / "nas-archive"
    follower_database = follower_root / "broadcastify-analysis.sqlite3"
    follower_working = tmp_path / "nas-data"
    follower_working.mkdir()
    (follower_working / ".env").write_text(
        "BROADCASTIFY_LAN_SHARING=true\n"
        "BROADCASTIFY_LAN_ROLE=follower\n"
        "BROADCASTIFY_LAN_DISCOVERY_ENABLED=false\n"
        f"BROADCASTIFY_LAN_MASTER_URL=http://127.0.0.1:{master.server_port}\n"
        "BROADCASTIFY_LAN_SYNC_KEY=relay-test-key\n",
        encoding="utf-8",
    )
    follower = create_server(
        follower_root,
        follower_database,
        port=0,
        working_dir=follower_working,
    )
    follower.quiet = True  # type: ignore[attr-defined]
    assert follower.state.scheduler._thread is None  # type: ignore[attr-defined]
    follower_thread = threading.Thread(target=follower.serve_forever, daemon=True)
    follower_thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", follower.server_port, timeout=5
    )
    try:
        response, body = _request(connection, "GET", "/")
        assert response.status == 200
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        token_match = re.search(
            rb'<meta name="app-token" content="([^"]+)">', body
        )
        assert token_match is not None
        token = token_match.group(1).decode()

        response, body = _request(
            connection,
            "GET",
            "/api/bootstrap",
            cookie=cookie,
        )
        bootstrap = json.loads(body)
        assert response.status == 200
        assert bootstrap["runtime"]["lan_sync"]["remote_master_jobs"] is True
        assert bootstrap["runtime"]["lan_sync"]["remote_master_connected"] is True
        assert len(bootstrap["days"]) == 1
        assert bootstrap["days"][0]["result_owner"] == "Windows master"
        assert bootstrap["days"][0]["copy_state"] == "Waiting for Windows transcription"
        # Only safe, fresh Windows events reach a browser on the follower.
        from datetime import timezone
        stamp = datetime.now(timezone.utc).isoformat()
        master_jobs.shared.save(dict(id="broken", feed_id="90002", status="failed",
                                     finished_at=stamp, error="private error message"))
        master_jobs.shared.save(dict(id="automatic", feed_id="90002", status="completed",
                                     owner="desktop", command="run-scheduled", finished_at=stamp),
                                {"schedule_owned": True})
        assert _request(connection, "GET", "/api/notices")[0].status == 403
        response, payload = _request(connection, "GET", "/api/notices", cookie=cookie)
        assert response.status == 200 and b"private" not in payload
        assert [item["kind"] for item in json.loads(payload)["items"]] == ["failure"]
        progress = bootstrap["authoritative_progress"]
        assert len(progress) == 1
        assert progress[0]["feed_id"] == "90002"
        assert progress[0]["archive_date"] == "2026-07-01"
        assert progress[0]["is_complete"] is False
        assert progress[0]["next_step"]
        assert str(master_root) not in json.dumps(progress)
        # The follower's empty local archive must not make the master's
        # unfinished workflow appear complete.
        response, body = _request(connection, "GET", "/api/workflow")
        assert response.status == 403
        response, body = _request(connection, "GET", "/api/workflow", cookie=cookie)
        assert response.status == 200
        workflow = json.loads(body)["workflow"]
        assert workflow["pending_count"] == 1
        assert workflow["days"][0]["feed_id"] == "90002"
        assert str(master_root) not in json.dumps(workflow)
        assert bootstrap["authoritative_feed_spans"] == [
            {
                "feed_id": "90002",
                "feed_name": "Feed 90002",
                "start_date": "2026-07-01",
                "end_date": "2026-07-31",
            }
        ]

        question = {
            "feed_id": "90002",
            "start_date": "2026-07-01",
            "end_date": "2026-07-31",
            "question": "What happened on this selected feed?",
        }
        response, body = _request(
            connection,
            "POST",
            "/api/jobs",
            cookie=cookie,
            token=token,
            body={"command": "ask", "payload": question},
        )
        assert response.status == 202
        assert json.loads(body)["id"] == "0123456789abcdef"
        assert captured["command"] == "ask"
        assert captured["payload"] == question

        response, body = _request(
            connection,
            "POST",
            "/api/jobs",
            cookie=cookie,
            token=token,
            body={"command": "search", "payload": {"query": "selected feed"}},
        )
        assert response.status == 409
        assert "already active" in json.loads(body)["error"]

        response, body = _request(
            connection,
            "GET",
            "/api/jobs/0123456789abcdef",
            cookie=cookie,
        )
        assert response.status == 200
        assert json.loads(body)["status"] == "running"
        assert captured["get_job_id"] == "0123456789abcdef"

        schedule_body = {
            "feed_id": "90002",
            "feed_name": "Selected Feed",
            "run_time_local": "06:30",
            "lookback_days": 2,
            "backfill_start_date": "2026-07-01",
            "recurring_catch_up": True,
            "account_profile_id": "automatic",
            "job": {"combine": True, "transcribe": True, "diarize": True},
            "analyze": True,
            "enabled": True,
        }
        response, body = _request(
            connection,
            "POST",
            "/api/schedules",
            cookie=cookie,
            token=token,
            body=schedule_body,
        )
        assert response.status == 200
        saved_schedule = json.loads(body)["schedule"]
        assert saved_schedule["feed_id"] == "90002"

        response, body = _request(
            connection,
            "POST",
            "/api/catchups",
            cookie=cookie,
            token=token,
            body={
                "action": "save",
                "feed_id": "90002",
                "feed_name": "Selected Feed",
                "start_date": "2026-07-01",
                "recurring": True,
            },
        )
        assert response.status == 200
        assert json.loads(body)["catchup"]["feed_id"] == "90002"

        with AnalysisStore(master_database) as store:
            assert [value["feed_id"] for value in store.list_feed_schedules()] == [
                "90002"
            ]
            assert [value["feed_id"] for value in store.list_library_catchups()] == [
                "90002"
            ]
        with AnalysisStore(follower_database) as store:
            assert store.list_feed_schedules() == []
            assert store.list_library_catchups() == []

        response, body = _request(
            connection,
            "POST",
            "/api/jobs/0123456789abcdef/cancel",
            cookie=cookie,
            token=token,
            body={},
        )
        assert response.status == 200
        assert json.loads(body)["status"] == "canceling"
        assert captured["cancel_job_id"] == "0123456789abcdef"
    finally:
        connection.close()
        follower.shutdown()
        follower.server_close()
        follower_thread.join(timeout=3)
        master.shutdown()
        master.server_close()
        master_thread.join(timeout=3)


def test_follower_web_does_not_run_jobs_locally_when_windows_master_is_unavailable(
    tmp_path: Path,
) -> None:
    working = tmp_path / "nas-data"
    working.mkdir()
    (working / ".env").write_text(
        "BROADCASTIFY_LAN_SHARING=true\n"
        "BROADCASTIFY_LAN_ROLE=follower\n"
        "BROADCASTIFY_LAN_DISCOVERY_ENABLED=false\n"
        "BROADCASTIFY_LAN_BACKGROUND_SYNC=false\n"
        "BROADCASTIFY_LAN_MASTER_URL=http://127.0.0.1:1\n",
        encoding="utf-8",
    )
    server = create_server(
        tmp_path / "nas-archive",
        port=0,
        working_dir=working,
    )
    server.quiet = True  # type: ignore[attr-defined]
    assert server.state.master_client is not None  # type: ignore[attr-defined]
    server.state.master_client.connect_timeout = 0.1  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        token_match = re.search(
            rb'<meta name="app-token" content="([^"]+)">', body
        )
        assert token_match is not None
        response, body = _request(
            connection,
            "POST",
            "/api/jobs",
            cookie=cookie,
            token=token_match.group(1).decode(),
            body={
                "command": "ask",
                "payload": {
                    "feed_id": "90002",
                    "start_date": "2026-07-01",
                    "end_date": "2026-07-31",
                    "question": "What happened?",
                },
            },
        )
        assert response.status == 503
        assert "Windows master" in json.loads(body)["error"]
        assert server.state.jobs.__class__.__name__ == "RemoteMasterJobManager"  # type: ignore[attr-defined]
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_web_app_advertises_validated_deployment_processing_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = {
        "BROADCASTIFY_DEFAULT_HARDWARE_PROFILE": "vulkan",
        "BROADCASTIFY_DEFAULT_WHISPER_MODEL": "tiny.en",
        "BROADCASTIFY_DEFAULT_ASR_ENGINE": "whisper.cpp",
        "BROADCASTIFY_DEFAULT_DEVICE": "vulkan",
        "BROADCASTIFY_DEFAULT_DIARIZATION_ENGINE": "sherpa-onnx",
        "BROADCASTIFY_DEFAULT_DIARIZATION_DEVICE": "cpu",
        "BROADCASTIFY_DEFAULT_BATCH_SIZE": "8",
    }
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)
    server = create_server(tmp_path, port=0, working_dir=tmp_path)
    server.quiet = True  # type: ignore[attr-defined]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    connection = http.client.HTTPConnection(
        "127.0.0.1", server.server_port, timeout=5
    )
    try:
        response, _body = _request(connection, "GET", "/")
        cookie = response.getheader("Set-Cookie", "").split(";", 1)[0]
        response, body = _request(
            connection,
            "GET",
            "/api/bootstrap",
            cookie=cookie,
        )
        assert response.status == 200
        assert json.loads(body)["runtime"]["processing_defaults"] == {
            "hardware_profile": "vulkan",
            "model": "tiny.en",
            "asr_engine": "whisper.cpp",
            "device": "vulkan",
            "diarization_engine": "sherpa-onnx",
            "diarization_device": "cpu",
            "batch_size": 8,
        }
    finally:
        connection.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)


def test_web_app_rejects_public_binding(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="public"):
        create_server(tmp_path, host="8.8.8.8", port=0)


def test_web_jobs_force_quota_safe_archive_defaults(tmp_path: Path) -> None:
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    arguments, payload = manager._worker_request(  # noqa: SLF001 - validates the security boundary
        "run",
        {
            "feed_id": "90001",
            "start_date": "2026-07-12",
            "end_date": "2026-07-12",
            "download_jobs": 12,
            "keep_originals": False,
            "combine": False,
            "transcribe": False,
            "diarize": True,
        },
    )

    assert arguments == ["run"]
    assert payload is not None
    assert payload["download_jobs"] == 1
    assert payload["keep_originals"] is True
    assert payload["combine"] is True
    assert payload["transcribe"] is True
    assert payload["output_dir"] == str(tmp_path)
    assert payload["lan_sync_enabled"] is True
    assert payload["lan_discovery_enabled"] is True


def test_web_jobs_resolve_automatic_against_the_installed_deployment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = {
        "BROADCASTIFY_DEFAULT_HARDWARE_PROFILE": "vulkan",
        "BROADCASTIFY_DEFAULT_WHISPER_MODEL": "tiny.en",
        "BROADCASTIFY_DEFAULT_ASR_ENGINE": "whisper.cpp",
        "BROADCASTIFY_DEFAULT_DEVICE": "vulkan",
        "BROADCASTIFY_DEFAULT_DIARIZATION_ENGINE": "sherpa-onnx",
        "BROADCASTIFY_DEFAULT_DIARIZATION_DEVICE": "cpu",
    }
    for name, value in defaults.items():
        monkeypatch.setenv(name, value)
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    _arguments, payload = manager._worker_request(  # noqa: SLF001
        "run",
        {
            "feed_id": "90001",
            "start_date": "2026-07-17",
            "end_date": "2026-07-18",
            "hardware_profile": "auto",
            "model": "turbo",
            "asr_engine": "auto",
            "device": "auto",
            "diarization_engine": "community-1",
            "diarization_device": "auto",
        },
    )

    assert payload is not None
    assert payload["hardware_profile"] == "vulkan"
    assert payload["model"] == "tiny.en"
    assert payload["asr_engine"] == "whisper.cpp"
    assert payload["device"] == "vulkan"
    assert payload["diarization_engine"] == "sherpa-onnx"
    assert payload["diarization_device"] == "cpu"

    _arguments, legacy = manager._worker_request(  # noqa: SLF001
        "continue-local",
        {
            "feed_id": "90001",
            "archive_date": "2026-07-17",
            "model": "turbo",
            "asr_engine": "auto",
            "device": "auto",
            "diarization_engine": "community-1",
        },
    )
    assert legacy is not None
    assert legacy["hardware_profile"] == "vulkan"
    assert legacy["model"] == "tiny.en"
    assert legacy["diarization_engine"] == "sherpa-onnx"

    _arguments, custom = manager._worker_request(  # noqa: SLF001
        "asr-self-test",
        {
            "hardware_profile": "custom",
            "model": "base.en",
            "asr_engine": "whisper.cpp",
            "device": "cpu",
        },
    )
    assert custom is not None
    assert custom["model"] == "base.en"
    assert custom["device"] == "cpu"


def test_scheduled_catch_up_batches_current_community_update_but_processes_older_day(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    now = datetime.now().astimezone()
    older_date = date.today() - timedelta(days=1)
    current_date = date.today()
    days = [
        {
            "feed_id": "90001",
            "archive_date": older_date.isoformat(),
            "needs_network": False,
            "has_combined": True,
            "has_transcript": True,
            "has_diarization": False,
        },
        {
            "feed_id": "90001",
            "archive_date": current_date.isoformat(),
            "needs_network": False,
            "has_combined": True,
            "has_transcript": True,
            "has_diarization": False,
            "automatic_processing_not_before": (
                now + timedelta(hours=1)
            ).isoformat(),
        },
    ]
    processed: list[str] = []
    request = {
        "feed_id": "90001",
        "start_date": older_date.isoformat(),
        "end_date": current_date.isoformat(),
        "combine": True,
        "transcribe": True,
        "diarize": True,
        "diarization_engine": "community-1",
    }

    def scope_days(scoped_request: dict[str, object]) -> list[dict[str, object]]:
        start = str(scoped_request["start_date"])
        end = str(scoped_request["end_date"])
        return [day for day in days if start <= str(day["archive_date"]) <= end]

    def execute(
        job: JobRecord,
        arguments: list[str],
        payload: dict[str, object] | None,
        profile: str,
    ) -> None:
        assert arguments == ["run-scheduled"]
        assert payload is not None
        assert payload["job"]["local_only"] is True  # type: ignore[index]
        target = str(payload["job"]["start_date"])  # type: ignore[index]
        processed.append(target)
        next(day for day in days if day["archive_date"] == target)["has_diarization"] = True
        job.phase_status = "completed"

    monkeypatch.setattr(manager, "_scope_days", scope_days)
    monkeypatch.setattr(manager, "_execute", execute)
    job = JobRecord(
        id="0123456789abcdef",
        command="run-scheduled",
        feed_id="90001",
        request={"job": request, "analyze": False},
    )

    # The desktop sees only the shared row. A waiting job must release the
    # model slot there, too, before the next processing window opens.
    try:
        with manager._condition:
            manager._jobs[job.id] = job
            manager._launch(job)
            assert manager._condition.wait_for(
                lambda: (manager.shared.get(job.id) or {}).get("status") == "waiting_processing",
                timeout=3,
            )
        assert processed == [older_date.isoformat()]
        assert manager.status()["active"] is None
        assert manager.shared.get(job.id)["scope_progress"]["ready_days"] == 1
        days[1].pop("automatic_processing_not_before")
        manager.action(job.id, "resume")
        with manager._condition:
            assert manager._condition.wait_for(
                lambda: manager.shared.get(job.id)["status"] == "completed", timeout=3
            )
        assert processed == [older_date.isoformat(), current_date.isoformat()]
    finally:
        manager.close()


@pytest.mark.parametrize("command", ["run-area", "run-scheduled"])
def test_web_nested_jobs_force_the_same_quota_boundary(
    tmp_path: Path,
    command: str,
) -> None:
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    arguments, payload = manager._worker_request(  # noqa: SLF001
        command,
        {
            "profile_name": "Regional desk",
            "job": {
                "start_date": "2026-07-12",
                "end_date": "2026-07-12",
                "download_jobs": 8,
                "keep_originals": False,
                "diarize": True,
            },
        },
    )

    assert arguments == [command]
    assert payload is not None
    assert payload["job"]["download_jobs"] == 1
    assert payload["job"]["keep_originals"] is True
    assert payload["job"]["combine"] is True
    assert payload["job"]["transcribe"] is True
    assert payload["job"]["output_dir"] == str(tmp_path)
    assert payload["job"]["lan_sync_enabled"] is True
    assert payload["job"]["lan_discovery_enabled"] is True


def test_web_area_story_packages_use_safe_media_urls_without_local_paths(
    tmp_path: Path,
) -> None:
    output = tmp_path / "archives"
    clip = output / "90001" / "20260716" / "evidence-clips" / "I694.mp3"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"clip")
    stories = [
        {
            "story_id": "S1",
            "location": "9805",
            "incident_references": [
                {
                    "incident_id": 694,
                    "clip_path": str(clip),
                    "source_audio_path": str(output / "90001" / "day.mp3"),
                    "quote": "9805, Jordan Example, and for a theft report.",
                }
            ],
        }
    ]

    rendered = _area_stories_for_web(output, stories)
    reference = rendered[0]["incident_references"][0]

    assert reference["media_url"] == "/media?path=90001/20260716/evidence-clips/I694.mp3"
    assert reference["filename"] == "I694.mp3"
    assert reference["quote"] == "9805, Jordan Example, and for a theft report."
    assert reference["quote_redacted"] is False
    assert "clip_path" not in reference
    assert "source_audio_path" not in reference
    assert "Jordan Example" in stories[0]["incident_references"][0]["quote"]
    assert "clip_path" in stories[0]["incident_references"][0]


def test_web_cancel_during_credential_load_never_launches_worker(tmp_path, monkeypatch):
    from broadcastify_cli.web_app import JobRecord

    entered = threading.Event()
    release = threading.Event()
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)

    def credentials(_profile):
        entered.set()
        assert release.wait(3)
        return {}

    monkeypatch.setattr(manager.credential_store, "worker_environment", credentials)
    monkeypatch.setattr("broadcastify_cli.web_app.subprocess.Popen", lambda *a, **k: pytest.fail("Canceled job launched"))
    job = JobRecord("canceled-launch", "diagnostics")
    manager._jobs[job.id] = job
    job.thread = threading.Thread(target=manager._run, args=(job, ["diagnostics"], None, "default"))
    job.thread.start()
    try:
        assert entered.wait(3)
        manager.cancel(job.id)
    finally:
        release.set()
        manager.close()
    assert manager.get(job.id)["status"] == "canceled"
    assert job.thread is None or not job.thread.is_alive()

    # Credential failures must release the active-job slot as well, in a live manager.
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    def unavailable(_profile):
        raise OSError("Credential store is unavailable")
    monkeypatch.setattr(manager.credential_store, "worker_environment", unavailable)
    failed = JobRecord("failed-credentials", "diagnostics")
    manager._jobs[failed.id] = failed
    manager._run(failed, ["diagnostics"], None, "default")
    assert manager.get(failed.id)["status"] == "failed"
    assert manager.status()["active"] is None


def test_web_shutdown_reaps_worker_after_retained_checkpoint(tmp_path, monkeypatch):
    import subprocess
    import sys
    from broadcastify_cli.web_app import JobRecord

    checkpoint = tmp_path / "checkpoint.txt"
    # Use a real isolated process, with no model or network dependency. Its
    # checkpoint proves the manager delivered a graceful stop before reaping it.
    program = r"""
import json, signal, sys, time, subprocess
from pathlib import Path
child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
Path(sys.argv[1]+'.child').write_text(str(child.pid))
def stop(*args):
    Path(sys.argv[1]).write_text('retained checkpoint')
    raise SystemExit(0)
signal.signal(signal.SIGINT, stop)
if hasattr(signal, 'SIGBREAK'):
    signal.signal(signal.SIGBREAK, stop)
print(json.dumps({'type':'stage','message':'ready'}), flush=True)
while True:
    time.sleep(0.01)
"""
    real_popen = subprocess.Popen
    processes = []
    def launch(_args, **kwargs):
        process = real_popen([sys.executable, "-u", "-c", program, str(checkpoint)], **kwargs)
        processes.append(process)
        return process
    monkeypatch.setattr("broadcastify_cli.web_app.subprocess.Popen", launch)
    manager = JobManager(tmp_path, tmp_path / "analysis.sqlite3", tmp_path)
    ready = threading.Event()
    append = manager._append
    def observe(job, event):
        append(job, event)
        ready.set()
    monkeypatch.setattr(manager, "_append", observe)
    job = JobRecord("shutdown", "diagnostics")
    manager._jobs[job.id] = job
    job.thread = threading.Thread(target=manager._run, args=(job, ["diagnostics"], None, "default"))
    job.thread.start()
    try:
        assert ready.wait(5)
    finally:
        manager.close()
    assert checkpoint.read_text() == "retained checkpoint"
    assert processes[0].poll() == 0
    from broadcastify_cli.shared_jobs import process_alive
    assert not process_alive(int(Path(str(checkpoint)+".child").read_text()))
    assert manager.get(job.id)["status"] == "canceled"
    assert job.thread is None or not job.thread.is_alive()
    with pytest.raises(WebRequestError, match="shutting down"):
        manager.start("diagnostics", {})
