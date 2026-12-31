"""Transfer only completed, hash-bound day evidence, never a live SQLite file."""
from __future__ import annotations

import base64
from collections import defaultdict
from datetime import date, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import tempfile
from contextlib import closing
from typing import Any
from urllib.parse import urlencode

from .storage import AnalysisStore, sha256_file


def export_day(store: AnalysisStore, feed: str, day: date) -> dict[str, Any] | None:
    """Read one committed revision. No paths, schedules, accounts or question history."""
    with store.read_snapshot():
        source = store.get_day(feed, day)
        if source is None:
            return None
        key = int(source["id"])
        summary = store.get_latest_daily_summary(key)
        if not summary or summary["transcript_sha256"] != source["transcript_sha256"]:
            return None
        connection = store.connection
        incidents = [dict(row) for row in connection.execute(
            "SELECT * FROM incidents WHERE day_id=? ORDER BY id", (key,)
        )]
        checkpoints = [dict(row) for row in connection.execute(
            "SELECT model,prompt_version,window_index,window_fingerprint,incidents_json "
            "FROM analysis_window_checkpoints WHERE day_id=? AND transcript_sha256=?",
            (key, source["transcript_sha256"]),
        )]
        # Start with this day's passages, not every embedding in the archive.
        # Preserve the previous embedding-key order in the hashed receipt.
        vectors = [
            [row["passage_index"], row["model"], row["text_sha256"], row["dimensions"],
             base64.b64encode(row["vector"]).decode("ascii")]
            for row in connection.execute(
                "SELECT p.passage_index,e.* FROM passages p CROSS JOIN embeddings e ON "
                "e.entity_type='passage' AND e.entity_id=p.id WHERE p.day_id=? "
                "ORDER BY p.id,e.model", (key,)
            )
        ]
        return {
            "feed_id": feed, "date": day.isoformat(), "audio_sha256": source["audio_sha256"],
            "summary": dict(summary), "incidents": incidents, "checkpoints": checkpoints,
            "vectors": vectors,
        }


def revision_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _retain_revision(root: Path, value: dict[str, Any]) -> str:
    """Publish once. Never replace an existing record, even during a concurrent sync."""
    data = revision_bytes(value)
    digest = hashlib.sha256(data).hexdigest()
    versions = root / ".storage-versions"
    if root.resolve() != root or versions.resolve() != versions or versions.is_symlink():
        raise ValueError("Invalid storage revision directory.")
    versions.mkdir(exist_ok=True)
    receipt = versions / (digest + ".analysis.json")
    if not receipt.exists():
        with tempfile.TemporaryDirectory(prefix=".preparing-", dir=versions) as stage:
            target = Path(stage) / receipt.name
            with target.open("xb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(target, receipt)
            except FileExistsError:
                pass  # The other writer must have committed identical bytes.
    if (receipt.is_symlink() or not receipt.is_file() or receipt.stat().st_size != len(data)
            or receipt.read_bytes() != data):
        raise ValueError("The retained analysis revision failed verification.")
    return digest


def _check_analysis(database: Path, value: dict) -> None:
    """Compare evidence by content. SQLite row IDs differ across machines."""
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        row = db.execute("""SELECT d.id FROM feed_days d
            WHERE feed_id=? AND archive_date=? AND audio_sha256=? AND transcript_sha256=?""",
            (value["feed_id"], value["date"], value["audio_sha256"],
             value["summary"]["transcript_sha256"])).fetchone()
        if not row:
            raise ValueError("The NAS index is not on the current revision.")
        saved = db.execute("SELECT * FROM daily_summaries WHERE day_id=?", (row["id"],)).fetchone()
        incidents = [dict(r) for r in db.execute("SELECT * FROM incidents WHERE day_id=?", (row["id"],))]

    def comparable(summary, entries):
        summary = dict(summary)
        summary.pop("day_id")
        fingerprints = {i["id"]: i["fingerprint"] for i in entries}
        notable = json.loads(summary.pop("notable_incident_ids_json"))
        items = sorted(revision_bytes({k: v for k, v in entry.items() if k not in {"id", "day_id"}})
                       for entry in entries)
        return summary, [fingerprints[i] for i in notable], items

    if not saved or comparable(saved, incidents) != comparable(value["summary"], value["incidents"]):
        raise ValueError("The NAS report or its evidence differs from Windows.")


def verify_existing_day(client, root: Path, feed: str, day: date) -> dict:
    """Verify an old replica without importing anything into its live library."""
    if not client.primary_storage or not client.storage_database or not re.fullmatch("[0-9]{1,12}", feed):
        raise ValueError("Only the paired primary archive can verify a backup.")
    if day > date.today() - timedelta(days=3):
        raise ValueError("Growing days are verified by normal synchronization.")
    root = root.resolve()
    folder = root / feed / day.strftime("%Y%m%d")
    stem = f"combined_{feed}_{day:%Y%m%d}"
    transcript = folder / "transcripts" / (stem + ".json")
    audio = folder / (stem + ".mp3")

    def identity():
        result = []
        for path in (audio, transcript):
            if path.resolve() != path or not path.is_file() or path.is_symlink():
                raise ValueError("Missing or unsafe local copy.")
            stat = path.stat()
            result.append((stat.st_ino, stat.st_mtime_ns, stat.st_size))
        return result

    before = identity()
    response = client._master_request("GET", "/api/lan/v1/review/archive?" + urlencode({
        "feed_id": feed, "date": day.isoformat(), "verify_existing": 1}))
    value = response.get("day")
    if (not value or value["feed_id"] != feed or value["date"] != day.isoformat()
            or value["summary"]["transcript_sha256"] != sha256_file(transcript)
            or value["audio_sha256"] != sha256_file(audio)):
        raise ValueError("The recording and transcript do not match the committed Windows report.")
    _check_analysis(Path(client.storage_database), value)
    if identity() != before:
        raise ValueError("The recording changed during verification.")
    digest = _retain_revision(folder, value)
    receipt = response.get("receipt_sequence")
    confirmed = False
    if receipt:
        if type(receipt) is not int or receipt < 1:
            raise ValueError("Unexpected publication sequence.")
        result = client._master_request("POST", "/api/lan/v1/storage-receipt",
                                        {"sequence": receipt, "digest": digest})
        confirmed = result.get("accepted") is True
        if not confirmed:
            raise ValueError("The publication changed. Repeat verification on the latest copy.")
    return {"verified": True, "receipt": confirmed}


def receive_day(database: Path, feed: str, day: date, transcript: Path, value: dict[str, Any]) -> str:
    """Resolve IDs on the destination. A different recording cannot inherit citations."""
    root = transcript.parent.parent.absolute()
    audio = root / (transcript.stem + ".mp3")
    summary = value["summary"]
    digest = summary["transcript_sha256"]
    if (value["feed_id"] != feed or value["date"] != day.isoformat()
            or digest != sha256_file(transcript) or value["audio_sha256"] != sha256_file(audio)):
        raise ValueError("The analysis does not match the accepted recording and transcript.")
    # Keep the original portable record for recovery, independent of local row IDs.
    revision = _retain_revision(root, value)
    with AnalysisStore(database) as store:
        imported = store.import_transcript(feed, day, transcript, audio, audio.with_suffix(".manifest.json"))
        if imported.transcript_sha256 != digest:
            raise ValueError("Transcript changed during analysis import.")
        key = imported.day_id
        before = store.get_latest_daily_summary(key)
        if not before or (before["summary"], before["model"], before["prompt_version"], before["created_at"]) != (
            summary["summary"], summary["model"], summary["prompt_version"], summary["created_at"]
        ):
            with store.transaction() as conn:
                ids = {}
                conn.execute("DELETE FROM incidents WHERE day_id=?", (key,))
                for row in value["incidents"]:
                    rec = conn.execute(
                        "INSERT INTO incidents(day_id,fingerprint,event_type,title,summary,location_text,"
                        "start_seconds,end_seconds,priority,confidence,evidence_json,attributes_json,"
                        "model,prompt_version,created_at) VALUES(:local,:fingerprint,:event_type,:title,"
                        ":summary,:location_text,:start_seconds,:end_seconds,:priority,:confidence,"
                        ":evidence_json,:attributes_json,:model,:prompt_version,:created_at)",
                        {**row, "local": key},
                    )
                    ids[row["id"]] = rec.lastrowid
                notable = [ids[i] for i in json.loads(summary["notable_incident_ids_json"]) if i in ids]
                conn.execute(
                    "INSERT OR REPLACE INTO daily_summaries(day_id,summary,notable_incident_ids_json,"
                    "model,prompt_version,transcript_sha256,created_at) VALUES(?,?,?,?,?,?,?)",
                    (key, summary["summary"], json.dumps(notable), summary["model"],
                     summary["prompt_version"], digest, summary["created_at"]),
                )
        with store.transaction() as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO analysis_window_checkpoints(day_id,model,prompt_version,"
                "transcript_sha256,window_index,window_fingerprint,incidents_json,created_at,updated_at)"
                " VALUES(:local,:model,:prompt_version,:digest,:window_index,:window_fingerprint,"
                ":incidents_json,:stamp,:stamp)",
                ({**row, "local": key, "digest": digest, "stamp": summary["created_at"]}
                 for row in value["checkpoints"]),
            )
        by_index = {row["passage_index"]: row["id"] for row in store.get_passages(feed, day, day)}
        vectors = defaultdict(list)
        for index, model, text_hash, dimensions, encoded in value["vectors"]:
            vectors[model].append((by_index[index], text_hash, dimensions, base64.b64decode(encoded, validate=True)))
        for model, rows in vectors.items():
            store.save_embeddings("passage", rows, model)
    return revision
