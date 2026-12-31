"""Small private status feed from existing job records and committed summaries."""
from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .shared_jobs import SharedJobs


def _time(value):
    try:
        stamp = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
        return stamp.astimezone(timezone.utc) if stamp.tzinfo else None
    except (ValueError, TypeError, OverflowError):
        return None


def notices(jobs: SharedJobs, database: Path, *, now: datetime | None = None) -> list[dict]:
    """Do not forward worker output, provider messages, paths or incident content."""
    now = now or datetime.now(timezone.utc)
    rows: list[dict] = []

    def add(kind, feed, stamp, message, identity=""):
        if stamp is None or stamp > now + timedelta(minutes=1):
            return
        feed = str(feed or "")
        if not re.fullmatch("[0-9]{1,12}", feed):
            feed = ""
        at = stamp.isoformat(timespec="seconds")
        key = hashlib.sha256(f"{kind}:{feed}:{at}:{identity}".encode()).hexdigest()[:24]
        rows.append(dict(key=key, kind=kind, feed=feed, at=at, message=message))

    for job in jobs.records():
        status, feed = job.get("status"), job.get("feed_id")
        finished = _time(job.get("finished_at") or job.get("updated_at"))
        if status == "running":
            events = job.get("events") or []
            last = _time(events[-1].get("received_at")) if events else None
            last = last or _time(job.get("started_at"))
            if last and last <= now - timedelta(minutes=45):
                add("attention", feed, last + timedelta(minutes=45),
                    "No job progress for 45 minutes. Check Jobs before retrying.", job["id"])
        elif status == "failed" and finished and now - finished < timedelta(days=2):
            add("failure", feed, finished, "Job failed. Review Jobs for details.", job["id"])
        elif (status == "completed" and job.get("command") == "run-scheduled" and finished
              and now - finished < timedelta(days=2)
              and (job.get("owner") == "master" or jobs.request(job["id"]).get("schedule_owned") is False)):
            add("complete", feed, finished, "Requested catch-up completed." if job.get("mode") == "full"
                else "Requested download job completed.", job["id"])

    if database.is_file():
        from .analysis import PROMPT_VERSION
        with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            for feed, stamp in db.execute(
                "SELECT feed_id,last_finished_at FROM feed_schedules WHERE enabled=1 AND state='failed'"):
                add("failure", feed, _time(stamp), "Schedule failed. Review the next retry in System activity.")
            # Never count a working revision between transcription and summary commit.
            for feed, day, stamp, total in db.execute("""
                SELECT d.feed_id,d.archive_date,s.created_at,
                       (SELECT COUNT(*) FROM incidents i WHERE i.day_id=d.id)
                FROM daily_summaries s JOIN feed_days d ON d.id=s.day_id
                WHERE s.transcript_sha256=d.transcript_sha256 AND s.prompt_version=?
                ORDER BY s.created_at DESC LIMIT 12
            """, (PROMPT_VERSION,)):
                saved = _time(stamp)
                if saved and now - saved < timedelta(days=2) and re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", day):
                    add("reports", feed, saved, f"{day}: analysis saved · {total} reports on file.", day)
    return sorted(rows, key=lambda r: r["at"], reverse=True)[:24]
