"""Durable job records in the existing LAN journal, never model credentials."""
from __future__ import annotations

import ctypes
import json
import os
import sqlite3
from pathlib import Path
from typing import Any

from .pipeline_sync import PIPELINE_SYNC_DATABASE

WORKFLOW_COMMANDS = {"run", "run-scheduled", "continue-local", "analyze-day"}
ACTIVE_STATES = {"running", "canceling", "pausing"}
WAITING_STATES = {"waiting_quota", "waiting_processing"}


def process_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name != "nt":
        try:
            stat = Path(f"/proc/{pid}/stat")
            if stat.exists() and stat.read_text().rsplit(")",1)[-1].split()[0] == "Z":
                return False
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    kernel.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return ctypes.get_last_error() == 5
    try:
        code = ctypes.c_uint32()
        return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
    finally:
        kernel.CloseHandle(handle)


def safe_request(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: safe_request(v) for k, v in value.items()
                if not any(part in k.lower() for part in ("password", "token", "secret", "username"))
                and ("api_key" not in k.lower() or k.lower().endswith("_env"))}
    if isinstance(value, list):
        return [safe_request(v) for v in value]
    return value


def compact_event(event: dict[str, Any]) -> dict[str, Any]:
    keys = {"type","stage","phase","current","total","message","feed_id","date","received_at","event_index","elapsed_seconds","estimated_remaining_seconds"}
    return {k:(v[:1024] if isinstance(v,str) else v) for k,v in event.items() if k in keys}


def workflow_result(event: dict[str, Any] | None) -> dict[str, Any] | None:
    if not event:
        return None
    result = event.get("result") or {}
    keys = {"feed_id","requested_days","completed_days","download_limited","quota_message",
            "pending_processing_days","missing_days","waiting_for_speakers"}
    return {"type":event.get("type"),"result":{k:v for k,v in result.items() if k in keys}}


class RelayOutbox:
    """Follower-side intents only; these rows can never launch a local worker."""

    def __init__(self, root: Path, master: str) -> None:
        self.path = root / PIPELINE_SYNC_DATABASE
        self.master = master
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS relay_outbox (
                id TEXT PRIMARY KEY, master TEXT NOT NULL, feed TEXT NOT NULL,
                start_day TEXT NOT NULL, end_day TEXT NOT NULL, full INTEGER NOT NULL,
                created TEXT NOT NULL, rejected INTEGER NOT NULL DEFAULT 0,
                UNIQUE(master,feed,start_day,end_day,full))""")

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def add(self, feed: str, start: str, end: str, full: bool, created: str) -> dict:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT COUNT(*) FROM relay_outbox").fetchone()[0] >= 100:
                raise ValueError("Too many pending Windows requests. Review the queue before adding another.")
            key = self.master, feed, start, end, full
            db.execute("""INSERT INTO relay_outbox(id, master, feed, start_day, end_day, full, created)
                VALUES(?,?,?,?,?,?,?) ON CONFLICT(master,feed,start_day,end_day,full)
                DO UPDATE SET rejected=0""", (os.urandom(8).hex(), *key, created))
            return dict(db.execute("""SELECT * FROM relay_outbox WHERE master=? AND feed=?
                AND start_day=? AND end_day=? AND full=?""", key).fetchone())

    def rows(self) -> list[dict]:
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM relay_outbox WHERE master=? ORDER BY created", (self.master,))]

    def settle(self, job_id: str, *, rejected: bool = False) -> None:
        with self.connect() as db:
            sql = "UPDATE relay_outbox SET rejected=1" if rejected else "DELETE FROM relay_outbox"
            db.execute(sql + " WHERE master=? AND id=?", (self.master, job_id))


class SharedJobs:
    def __init__(self, output_dir: Path) -> None:
        self.path = output_dir / PIPELINE_SYNC_DATABASE
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS shared_jobs (
                id TEXT PRIMARY KEY, record_json TEXT NOT NULL,
                request_json TEXT NOT NULL, position INTEGER NOT NULL, state TEXT NOT NULL
            )""")
            c.execute("CREATE INDEX IF NOT EXISTS shared_jobs_state ON shared_jobs(state,position)")
            c.execute("CREATE INDEX IF NOT EXISTS shared_jobs_position ON shared_jobs(position)")
            c.execute("""CREATE INDEX IF NOT EXISTS shared_jobs_open ON shared_jobs(position)
                WHERE state NOT IN ('completed','failed','canceled')""")

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=15)

    def save(self, record: dict[str, Any], request: dict[str, Any] | None = None) -> None:
        with self.connect() as c:
            c.execute("BEGIN IMMEDIATE")
            old = c.execute("SELECT request_json,position FROM shared_jobs WHERE id=?", (record["id"],)).fetchone()
            position = old[1] if old else c.execute("SELECT COALESCE(MAX(position),0)+1 FROM shared_jobs").fetchone()[0]
            request_json = json.dumps(safe_request(request)) if request is not None else old[0] if old else "{}"
            c.execute("INSERT OR REPLACE INTO shared_jobs VALUES (?,?,?,?,?)",
                      (record["id"], json.dumps(record), request_json, position,record["status"]))

    def records(self, *, include_history: bool = True) -> list[dict[str, Any]]:
        with self.connect() as c:
            # A single OR over live and recent jobs scanned all historical
            # JSON rows on every heartbeat. Keep the two index walks disjoint.
            sql = """SELECT record_json, position FROM shared_jobs
                WHERE state NOT IN ('completed','failed','canceled')"""
            if include_history:
                sql += """ UNION ALL
                SELECT record_json, position FROM (
                    SELECT record_json, position FROM shared_jobs INDEXED BY shared_jobs_position
                    WHERE state IN ('completed','failed','canceled')
                    ORDER BY position DESC LIMIT 30)"""
            rows = c.execute(sql + " ORDER BY position").fetchall()
        return [json.loads(row[0]) for row in rows]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.connect() as c:
            row = c.execute("SELECT record_json FROM shared_jobs WHERE id=?",(job_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def request(self, job_id: str) -> dict[str, Any]:
        with self.connect() as c:
            row = c.execute("SELECT request_json FROM shared_jobs WHERE id=?", (job_id,)).fetchone()
        return json.loads(row[0]) if row else {}

    def move_next(self, job_id: str) -> None:
        with self.connect() as c:
            c.execute("UPDATE shared_jobs SET position=(SELECT MIN(position)-1 FROM shared_jobs) WHERE id=?", (job_id,))
