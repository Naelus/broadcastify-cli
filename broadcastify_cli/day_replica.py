"""Transfer only completed, hash-bound day evidence, never a live SQLite file."""
from __future__ import annotations

import base64
from collections import defaultdict
from datetime import date
import hashlib
import json
from pathlib import Path
from typing import Any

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
        vectors = [
            [row["passage_index"], row["model"], row["text_sha256"], row["dimensions"],
             base64.b64encode(row["vector"]).decode("ascii")]
            for row in connection.execute(
                "SELECT p.passage_index,e.* FROM passages p JOIN embeddings e ON "
                "e.entity_type='passage' AND e.entity_id=p.id WHERE p.day_id=?", (key,)
            )
        ]
        return {
            "feed_id": feed, "date": day.isoformat(), "audio_sha256": source["audio_sha256"],
            "summary": dict(summary), "incidents": incidents, "checkpoints": checkpoints,
            "vectors": vectors,
        }


def revision_bytes(value: dict[str, Any]) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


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
    data = revision_bytes(value)
    versions = root / ".storage-versions"
    if not versions.is_dir() or versions.resolve() != versions:
        raise ValueError("Invalid storage revision directory.")
    receipt = versions / (hashlib.sha256(data).hexdigest() + ".analysis.json")
    if not receipt.exists():
        tmp = receipt.with_suffix(".partial")
        with tmp.open("xb") as handle:
            handle.write(data)
        tmp.replace(receipt)
    if receipt.is_symlink() or receipt.read_bytes() != data:
        raise ValueError("The retained analysis revision failed verification.")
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
    return hashlib.sha256(data).hexdigest()
