from __future__ import annotations

import json
import os
import re
import sqlite3
import stat
import threading
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any


ARCHIVE_CACHE_INDEX_FILENAME = ".broadcastify-archive-index.json"
ARCHIVE_CACHE_INDEX_SCHEMA_VERSION = 1
ARCHIVE_CACHE_COMPLETION_FILENAME = ".broadcastify-archive-complete.json"
ARCHIVE_CACHE_COMPLETION_SCHEMA_VERSION = 1

_INDEX_WRITE_LOCK = threading.RLock()


def _write_index(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        for delay in (0.02, 0.06, 0.15, None):
            try:
                temporary.replace(path)
                break
            except PermissionError:
                if delay is None or os.name != "nt":
                    raise
                # A short-lived reader can deny replacement on Windows.
                time.sleep(delay)
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def _index_path(day_directory: str | Path) -> Path:
    return Path(day_directory) / ARCHIVE_CACHE_INDEX_FILENAME


def _completion_path(day_directory: str | Path) -> Path:
    return Path(day_directory) / ARCHIVE_CACHE_COMPLETION_FILENAME


def _empty_index(feed_id: str, archive_date: date) -> dict[str, Any]:
    return {
        "schema_version": ARCHIVE_CACHE_INDEX_SCHEMA_VERSION,
        "feed_id": str(feed_id),
        "archive_date": archive_date.isoformat(),
        "archives": {},
    }


def _load_index(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date | None = None,
) -> dict[str, Any]:
    path = _index_path(day_directory)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return _empty_index(feed_id, archive_date or date.min)
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != ARCHIVE_CACHE_INDEX_SCHEMA_VERSION
        or str(payload.get("feed_id") or "") != str(feed_id)
        or not isinstance(payload.get("archives"), dict)
    ):
        return _empty_index(feed_id, archive_date or date.min)
    if archive_date is not None and str(payload.get("archive_date") or "") not in {
        "",
        archive_date.isoformat(),
    }:
        return _empty_index(feed_id, archive_date)
    return payload


def _filename_timestamp(filename: str) -> datetime | None:
    match = re.match(r"^(\d{12})-", filename)
    if match is None:
        return None
    try:
        return datetime.strptime(match.group(1), "%Y%m%d%H%M")
    except ValueError:
        return None


def _canonical_archive_id_for_filename(
    archives: Mapping[str, Any],
    filename: str,
) -> str | None:
    """Choose the one identity a timeline file may represent.

    Older builds allowed several provider IDs to point at one filename. That
    collapsed distinct half-hour timeline positions whenever cache discovery
    mistook a neighboring file for the requested archive. Preserve the
    identity whose listing timestamp best matches the filename, but refuse an
    ambiguous legacy alias set.
    """

    matches = [
        (str(archive_id), raw)
        for archive_id, raw in archives.items()
        if isinstance(raw, dict) and str(raw.get("filename") or "") == filename
    ]
    if len(matches) == 1:
        return matches[0][0]
    if not matches:
        return None
    filename_time = _filename_timestamp(filename)
    if filename_time is None:
        return None
    scored: list[tuple[float, str]] = []
    for archive_id, raw in matches:
        prefix = str(raw.get("listing_prefix") or "")
        if not re.fullmatch(r"\d{12}", prefix):
            continue
        try:
            listing_time = datetime.strptime(prefix, "%Y%m%d%H%M")
        except ValueError:
            continue
        scored.append((abs((listing_time - filename_time).total_seconds()), archive_id))
    if not scored:
        return None
    scored.sort()
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        return None
    return scored[0][1]


def cached_archive_for_id(
    day_directory: str | Path,
    feed_id: str,
    archive_id: str,
) -> Path | None:
    """Resolve an exact provider archive ID without relying on display timestamps."""

    return cached_archives_for_ids(day_directory, feed_id, [archive_id])[0]


def cached_archives_for_ids(
    day_directory: str | Path,
    feed_id: str,
    archive_ids: Sequence[str],
    *,
    entries: Mapping[str, os.DirEntry[str]] | None = None,
) -> list[Path | None]:
    """Resolve a batch against one index and, if supplied, this scan's directory entries."""

    if not archive_ids:
        return []
    day = Path(day_directory)
    archives = _load_index(day, feed_id)["archives"]
    # Keep this snapshot local to the operation. Persisting it across calls
    # would hide index repairs or refreshed audio during a resumed download.
    counts = Counter(str(row.get("filename") or "") for row in archives.values() if isinstance(row, dict))
    if entries is None and os.name == "nt" and len(archive_ids) > 1:
        try:
            with os.scandir(day) as items:
                entries = {item.name: item for item in items}
        except OSError:
            pass  # Fall back to individual file checks.
    return [_cached_archive_from_index(day, archives, str(value), entries, counts) for value in archive_ids]


def _cached_archive_from_index(
    day: Path,
    archives: Mapping[str, Any],
    archive_id: str,
    entries: Mapping[str, os.DirEntry[str]] | None,
    counts: Mapping[str, int],
) -> Path | None:
    raw = archives.get(archive_id)
    if not isinstance(raw, dict):
        return None
    filename = str(raw.get("filename") or "")
    if not filename or Path(filename).name != filename:
        return None
    if counts[filename] > 1 and _canonical_archive_id_for_filename(archives, filename) != archive_id:
        return None
    candidate = day / filename
    try:
        expected_size = int(raw.get("size") or 0)
        entry = entries.get(filename) if entries is not None else None
        info = entry.stat(follow_symlinks=False) if entry is not None else candidate.lstat()
        if not stat.S_ISREG(info.st_mode) or expected_size <= 0 or info.st_size != expected_size:
            return None
    except (OSError, TypeError, ValueError):
        return None
    return candidate


def archive_identity_for_filename(
    day_directory: str | Path,
    feed_id: str,
    filename: str,
) -> tuple[str, str, bool]:
    """Return ``(archive_id, listing_prefix, file_matches_index)``."""

    if Path(filename).name != filename:
        return "", "", False
    payload = _load_index(day_directory, feed_id)
    archive_id = _canonical_archive_id_for_filename(payload["archives"], filename)
    raw = payload["archives"].get(archive_id) if archive_id is not None else None
    if isinstance(raw, dict):
        valid = False
        try:
            source = Path(day_directory) / filename
            expected_size = int(raw.get("size") or 0)
            valid = (
                not source.is_symlink()
                and source.is_file()
                and expected_size > 0
                and source.stat().st_size == expected_size
            )
        except (OSError, TypeError, ValueError):
            pass
        return (archive_id, str(raw.get("listing_prefix") or ""), valid)
    return "", "", False


def archive_identities_for_filename(
    day_directory: str | Path,
    feed_id: str,
    filename: str,
) -> tuple[tuple[str, str], ...]:
    """Return the one exact provider identity proven for a timeline file.

    Equal MP3 bytes do not imply equal timeline positions. Every provider ID
    must therefore have its own local filename, even when the filesystem can
    later deduplicate the underlying bytes.
    """

    if Path(filename).name != filename:
        return ()
    payload = _load_index(day_directory, feed_id)
    try:
        source = Path(day_directory) / filename
        if source.is_symlink() or not source.is_file():
            return ()
        actual_size = source.stat().st_size
    except OSError:
        return ()
    archive_id = _canonical_archive_id_for_filename(payload["archives"], filename)
    raw = payload["archives"].get(archive_id) if archive_id is not None else None
    if not isinstance(raw, dict):
        return ()
    try:
        expected_size = int(raw.get("size") or 0)
    except (TypeError, ValueError):
        return ()
    if expected_size <= 0 or expected_size != actual_size:
        return ()
    return ((archive_id, str(raw.get("listing_prefix") or "")),)


def collapsed_archive_identity_count(
    day_directory: str | Path,
    feed_id: str,
) -> int:
    """Count provider timeline positions collapsed onto another filename."""

    day = Path(day_directory)
    payload = _load_index(day, feed_id)
    by_filename: dict[str, list[dict[str, Any]]] = {}
    for raw in payload["archives"].values():
        if not isinstance(raw, dict):
            continue
        filename = str(raw.get("filename") or "")
        if not filename or Path(filename).name != filename:
            continue
        by_filename.setdefault(filename, []).append(raw)
    collapsed = 0
    for filename, mappings in by_filename.items():
        if len(mappings) < 2:
            continue
        try:
            source = day / filename
            actual_size = source.stat().st_size
        except OSError:
            continue
        valid = 0
        for raw in mappings:
            try:
                if int(raw.get("size") or 0) == actual_size > 0:
                    valid += 1
            except (TypeError, ValueError):
                continue
        collapsed += max(0, valid - 1)
    return collapsed


def remember_complete_archive_day(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date,
    archive_ids: Sequence[str],
    *,
    refresh_checked_at: bool = False,
) -> bool:
    """Persist a locally verifiable, network-free completion snapshot.

    An exact identity index can represent either a partial or a complete day.
    This separate marker is therefore written only after an authenticated
    listing has been satisfied in full, or after an exact trusted-LAN
    completion manifest has been assembled. Every referenced identity is
    revalidated against its retained file before the marker is published.
    """

    normalized_ids = list(
        dict.fromkeys(str(value).strip() for value in archive_ids)
    )
    if (
        len(normalized_ids) > 1_000
        or any(not value or len(value) > 200 for value in normalized_ids)
    ):
        return False
    day = Path(day_directory)
    with _INDEX_WRITE_LOCK:
        retained_names: set[str] = set()
        source_inventory: list[dict[str, object]] = []
        for archive_id, cached in zip(
            normalized_ids, cached_archives_for_ids(day, feed_id, normalized_ids),
        ):
            if cached is None or cached.name in retained_names:
                return False
            retained_names.add(cached.name)
            try:
                retained_size = cached.stat().st_size
            except OSError:
                return False
            source_inventory.append(
                {
                    "archive_id": archive_id,
                    "filename": cached.name,
                    "size": retained_size,
                }
            )
        source_inventory.sort(key=lambda value: str(value["archive_id"]))
        try:
            existing = json.loads(
                _completion_path(day).read_text(encoding="utf-8")
            )
            if not isinstance(existing, dict):
                existing = {}
            existing_ids = existing.get("archive_ids")
            same_completion = (
                existing.get("schema_version")
                == ARCHIVE_CACHE_COMPLETION_SCHEMA_VERSION
                and str(existing.get("feed_id") or "") == str(feed_id)
                and str(existing.get("archive_date") or "")
                == archive_date.isoformat()
                and isinstance(existing_ids, list)
                and sorted(str(value) for value in existing_ids)
                == sorted(normalized_ids)
            )
            if same_completion:
                if refresh_checked_at:
                    # An unchanged authenticated listing still renews the live
                    # day's check interval, without republishing source bytes.
                    existing["completed_at_unix"] = round(time.time(), 6)
                if existing.get("source_inventory") == source_inventory:
                    if refresh_checked_at:
                        _write_index(_completion_path(day), existing)
                    return True
                if "source_inventory" not in existing:
                    # Upgrade an older completion proof without flooding the
                    # delta journal. A changed archive-ID set still follows
                    # the normal write-and-publish path below.
                    existing["source_inventory"] = source_inventory
                    _write_index(_completion_path(day), existing)
                    return True
        except (OSError, TypeError, ValueError, json.JSONDecodeError):
            pass
        day.mkdir(parents=True, exist_ok=True)
        _write_index(
            _completion_path(day),
            {
                "schema_version": ARCHIVE_CACHE_COMPLETION_SCHEMA_VERSION,
                "feed_id": str(feed_id),
                "archive_date": archive_date.isoformat(),
                "archive_ids": normalized_ids,
                "source_inventory": source_inventory,
                "completed_at_unix": round(time.time(), 6),
            },
        )
        # Completion is the immutable synchronization boundary. Recording this
        # tiny event lets the master/follower data plane exchange only new days
        # instead of repeatedly enumerating and hashing an entire archive.
        try:
            from .pipeline_sync import PipelineSyncStore

            with PipelineSyncStore(day.resolve().parent.parent) as journal:
                journal.record_source(feed_id, archive_date)
        except (OSError, ValueError, sqlite3.Error):
            # The completion proof remains authoritative. A server can rebuild
            # missing journal entries once from these markers without media IO.
            pass
    return True


def source_listing_check_due(
    archive_date: date,
    checked_at: datetime | None,
    now: datetime,
) -> bool:
    """Keep recent listings rolling through the provider's publication lag."""
    if checked_at is None or checked_at > now:
        return True
    checked_local = checked_at.astimezone(now.tzinfo)
    if archive_date >= now.date() - timedelta(days=2):
        return now - checked_at >= timedelta(minutes=30)
    # A midnight check can still miss yesterday's final block. Older days
    # need a listing sampled at least one full calendar day after they ended.
    return checked_local.date() <= archive_date + timedelta(days=1)


def complete_cached_archive_day(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date,
    *,
    require_fresh: bool = False,
) -> tuple[list[Path], int] | None:
    """Return a proven complete snapshot using local files only.

    ``None`` means no valid completion proof is available. ``([], 0)`` is a
    valid authenticated empty-day snapshot. Every provider identity must map
    to a distinct timeline filename. Acquisition can require a recent live-day
    listing, or a final historical listing made after that archive day ended.
    """

    day = Path(day_directory)
    try:
        payload = json.loads(
            _completion_path(day).read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version")
        != ARCHIVE_CACHE_COMPLETION_SCHEMA_VERSION
        or str(payload.get("feed_id") or "") != str(feed_id)
        or str(payload.get("archive_date") or "") != archive_date.isoformat()
        or not isinstance(payload.get("archive_ids"), list)
    ):
        return None
    if require_fresh:
        try:
            checked_at = float(payload.get("completed_at_unix") or 0)
            now = time.time()
            if not 0 < checked_at <= now:
                return None
            if source_listing_check_due(
                archive_date,
                datetime.fromtimestamp(checked_at).astimezone(),
                datetime.fromtimestamp(now).astimezone(),
            ):
                return None
        except (OSError, OverflowError, TypeError, ValueError):
            return None
    raw_ids = payload["archive_ids"]
    if len(raw_ids) > 1_000 or any(
        not isinstance(value, str) or not value or len(value) > 200
        for value in raw_ids
    ):
        return None
    archive_ids = list(dict.fromkeys(raw_ids))
    if len(archive_ids) != len(raw_ids):
        return None
    files: list[Path] = []
    retained_names: set[str] = set()
    for cached in cached_archives_for_ids(day, feed_id, archive_ids):
        if cached is None or cached.name in retained_names:
            return None
        retained_names.add(cached.name)
        files.append(cached)
    return sorted(files), len(archive_ids)


def remember_archive_identity(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date,
    archive_id: str,
    source_file: str | Path,
    *,
    listing_prefix: str | None = None,
    allow_filename_alias: bool = False,
) -> None:
    """Atomically retain the exact website-ID-to-file relationship.

    Broadcastify's archive-list ``startTs`` and its download filename are not
    interchangeable identifiers.  Some feeds have exhibited offsets of more
    than thirty minutes.  Keeping the provider ID beside the retained MP3 is
    the only safe way to prove that a later cache hit is the same request.
    ``allow_filename_alias`` is retained for call compatibility only. Distinct
    IDs are timeline positions and are never allowed to share one filename.
    """

    day = Path(day_directory)
    source = Path(source_file)
    try:
        if (
            source.parent.resolve() != day.resolve()
            or source.name != Path(source.name).name
            or source.is_symlink()
            or not source.is_file()
            or source.stat().st_size <= 0
        ):
            return
    except OSError:
        return
    normalized_id = str(archive_id).strip()
    if not normalized_id or len(normalized_id) > 200:
        return

    path = _index_path(day)
    day.mkdir(parents=True, exist_ok=True)
    with _INDEX_WRITE_LOCK:
        payload = _load_index(day, feed_id, archive_date)
        payload["schema_version"] = ARCHIVE_CACHE_INDEX_SCHEMA_VERSION
        payload["feed_id"] = str(feed_id)
        payload["archive_date"] = archive_date.isoformat()
        payload["updated_at_unix"] = round(time.time(), 6)
        conflicting_ids = [
            str(existing_id)
            for existing_id, raw in payload["archives"].items()
            if (
                str(existing_id) != normalized_id
                and isinstance(raw, dict)
                and str(raw.get("filename") or "") == source.name
            )
        ]
        if conflicting_ids:
            # Never steal a timeline file from its first exact identity. A
            # caller handling a provider filename collision must materialize a
            # second filename before it records the new identity.
            return
        identity = {
            "filename": source.name,
            "listing_prefix": str(listing_prefix or "")[:12],
            "size": source.stat().st_size,
        }
        if payload["archives"].get(normalized_id) == identity:
            return
        payload["archives"][normalized_id] = identity
        _write_index(path, payload)


def reconcile_unambiguous_legacy_day(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date,
    archive_ids: Sequence[str],
    listing_prefixes: Mapping[str, str],
) -> int:
    """Claim exact timestamp matches before concurrent cache checks begin.

    A partial legacy day cannot safely use the broad clock-drift migration,
    but filenames within one minute of a listing timestamp are unambiguous.
    Mapping those first prevents a neighboring archive ID from racing to
    claim the same retained file.
    """

    normalized_ids = list(dict.fromkeys(str(value).strip() for value in archive_ids))
    if not normalized_ids or any(not value for value in normalized_ids):
        return 0
    day = Path(day_directory)
    if not day.is_dir():
        return 0
    pattern = re.compile(
        rf"^(?P<stamp>\d{{12}})-.+-{re.escape(str(feed_id))}\.mp3$",
        re.IGNORECASE,
    )
    sources: dict[str, tuple[datetime, Path]] = {}
    try:
        for source in day.glob("*.mp3"):
            match = pattern.fullmatch(source.name)
            if match is None or source.is_symlink() or not source.is_file():
                continue
            if source.stat().st_size <= 0:
                continue
            sources[source.name] = (
                datetime.strptime(match.group("stamp"), "%Y%m%d%H%M"),
                source,
            )
    except (OSError, ValueError):
        return 0

    path = _index_path(day)
    with _INDEX_WRITE_LOCK:
        payload = _load_index(day, feed_id, archive_date)
        archives = payload["archives"]
        changed = False

        claimed_names = {
            str(raw.get("filename") or "")
            for raw in archives.values()
            if isinstance(raw, dict)
        }
        candidates: dict[str, list[tuple[float, Path]]] = {}
        for archive_id in normalized_ids:
            if archive_id in archives:
                continue
            prefix = str(listing_prefixes.get(archive_id) or "")
            if not re.fullmatch(r"\d{12}", prefix):
                continue
            try:
                listing_time = datetime.strptime(prefix, "%Y%m%d%H%M")
            except ValueError:
                continue
            matches = [
                (abs((source_time - listing_time).total_seconds()), source)
                for filename, (source_time, source) in sources.items()
                if filename not in claimed_names
                and abs((source_time - listing_time).total_seconds()) <= 60
            ]
            if matches:
                candidates[archive_id] = sorted(matches, key=lambda value: value[0])

        requested_by_filename: dict[str, list[str]] = {}
        for archive_id, matches in candidates.items():
            if len(matches) == 1:
                requested_by_filename.setdefault(matches[0][1].name, []).append(archive_id)
        added = 0
        for archive_id, matches in candidates.items():
            if len(matches) != 1:
                continue
            source = matches[0][1]
            if len(requested_by_filename.get(source.name, ())) != 1:
                continue
            archives[archive_id] = {
                "filename": source.name,
                "listing_prefix": str(listing_prefixes.get(archive_id) or "")[:12],
                "size": source.stat().st_size,
            }
            claimed_names.add(source.name)
            added += 1
            changed = True

        if changed:
            payload["schema_version"] = ARCHIVE_CACHE_INDEX_SCHEMA_VERSION
            payload["feed_id"] = str(feed_id)
            payload["archive_date"] = archive_date.isoformat()
            payload["updated_at_unix"] = round(time.time(), 6)
            day.mkdir(parents=True, exist_ok=True)
            _write_index(path, payload)
        return added


def reconcile_complete_legacy_day(
    day_directory: str | Path,
    feed_id: str,
    archive_date: date,
    archive_ids: Sequence[str],
    listing_prefixes: Mapping[str, str],
) -> int:
    """Index a complete older day whose filename timestamps drifted.

    Before exact IDs were persisted, cache reuse had to compare a listing
    timestamp with the timestamp in ``Content-Disposition``. Those clocks can
    differ substantially. A one-to-one chronological migration is safe only
    when every unique listing row and every retained source block is present,
    all timestamps are unambiguous, and any already-known mapping agrees.
    Partial or irregular days deliberately remain on the conservative
    per-block fallback.
    """

    normalized_ids = list(dict.fromkeys(str(value).strip() for value in archive_ids))
    if not normalized_ids or any(not value for value in normalized_ids):
        return 0
    identities: list[tuple[datetime, str, str]] = []
    for archive_id in normalized_ids:
        prefix = str(listing_prefixes.get(archive_id) or "")
        if not re.fullmatch(r"\d{12}", prefix):
            return 0
        try:
            started = datetime.strptime(prefix, "%Y%m%d%H%M")
        except ValueError:
            return 0
        identities.append((started, archive_id, prefix))
    if len({value[0] for value in identities}) != len(identities):
        return 0

    day = Path(day_directory)
    if not day.is_dir():
        return 0
    pattern = re.compile(
        rf"^(?P<stamp>\d{{12}})-.+-{re.escape(str(feed_id))}\.mp3$",
        re.IGNORECASE,
    )
    sources: list[tuple[datetime, Path]] = []
    try:
        for source in day.glob("*.mp3"):
            match = pattern.fullmatch(source.name)
            if match is None or source.is_symlink() or not source.is_file():
                continue
            stat = source.stat()
            if stat.st_size <= 0:
                continue
            stamped = datetime.strptime(match.group("stamp"), "%Y%m%d%H%M")
            sources.append((stamped, source))
    except (OSError, ValueError):
        return 0
    if len(sources) != len(identities):
        return 0
    if len({value[0] for value in sources}) != len(sources):
        return 0

    identities.sort(key=lambda value: value[0])
    sources.sort(key=lambda value: value[0])
    # The filename clock may be offset, but a complete day should retain the
    # same sequence. Reject a migration if relative gaps diverge dramatically
    # or if the clock offset itself jumps by more than twenty minutes.
    offsets = [
        (source_stamp - listing_stamp).total_seconds()
        for (listing_stamp, _archive_id, _prefix), (source_stamp, _source) in zip(
            identities,
            sources,
            strict=True,
        )
    ]
    if any(abs(value) > 3 * 60 * 60 for value in offsets):
        return 0
    if max(offsets) - min(offsets) > 20 * 60:
        return 0
    for index in range(1, len(identities)):
        listing_gap = (identities[index][0] - identities[index - 1][0]).total_seconds()
        source_gap = (sources[index][0] - sources[index - 1][0]).total_seconds()
        if abs(listing_gap - source_gap) > 20 * 60:
            return 0

    path = _index_path(day)
    with _INDEX_WRITE_LOCK:
        payload = _load_index(day, feed_id, archive_date)
        archives = payload["archives"]
        pairs = list(zip(identities, sources, strict=True))
        for (_started, archive_id, _prefix), (_stamped, source) in pairs:
            existing = archives.get(archive_id)
            if isinstance(existing, dict) and str(existing.get("filename") or "") not in {
                "",
                source.name,
            }:
                return 0
            for other_id, raw in archives.items():
                if (
                    other_id != archive_id
                    and isinstance(raw, dict)
                    and str(raw.get("filename") or "") == source.name
                ):
                    return 0

        added = 0
        for (_started, archive_id, prefix), (_stamped, source) in pairs:
            if archive_id not in archives:
                added += 1
            archives[archive_id] = {
                "filename": source.name,
                "listing_prefix": prefix,
                "size": source.stat().st_size,
            }
        if added:
            payload["schema_version"] = ARCHIVE_CACHE_INDEX_SCHEMA_VERSION
            payload["feed_id"] = str(feed_id)
            payload["archive_date"] = archive_date.isoformat()
            payload["updated_at_unix"] = round(time.time(), 6)
            day.mkdir(parents=True, exist_ok=True)
            _write_index(path, payload)
        return added
