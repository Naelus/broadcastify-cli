"""On-demand archive inspection. No scheduler, model, website, or history mutation."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from datetime import date, timedelta
from pathlib import Path

from .audio import combine_mp3_files, compare_archive_cuts, find_ffmpeg
from .lan_sync import (
    LAN_PROTOCOL, MAX_ARCHIVE_BLOCK_BYTES, MAX_BLOCKS_PER_DAY, RAW_ARCHIVE_PATTERN,
    ArchiveHashCache, LanArchiveSyncClient, LanSyncError, _archive_stamp_matches_day,
    normalize_peer_url,
)
from .pipeline_sync import PIPELINE_SYNC_DATABASE


def _plain(path: Path) -> bool:
    try:
        return not path.is_symlink() and path.resolve() == path
    except (OSError, RuntimeError):
        return False


def _space_check(folder: Path, size: int) -> None:
    if size > 1024**3 or shutil.disk_usage(folder).free < 2 * size + 1024**3:
        raise ValueError("Not enough safe workspace for this day, or over the 1 GiB export limit.")


def _check_decode(audio: Path, sources: list[Path]) -> str:
    """Decode only an explicit preview. Distinguish a truncated source tail from a new error."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise ValueError("FFmpeg is needed to verify the preview.")

    def decode(path: Path):
        with tempfile.TemporaryFile(dir=audio.parent) as log:
            try:
                run = subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-threads", "1",
                                      "-f", "mp3", "-i", str(path), "-map", "0:a:0", "-f", "null", "-"],
                                     stdout=subprocess.DEVNULL, stderr=log, timeout=600)
            except subprocess.TimeoutExpired as exc:
                raise ValueError("Preview verification timed out. Live files were not changed.") from exc
            log.seek(0)
            return run.returncode, re.sub(rb"0x[0-9a-fA-F]+", b"", log.read(4096)).strip()

    code, messages = decode(audio)
    if code:
        raise ValueError("The preview could not be decoded. Keep the live recording for manual review.")
    if not messages:
        return "clean"
    if (b"invalid new backstep" in messages and len(messages) < 1024
            and any(decode(p) == (0, messages) for p in (sources[-1], sources[0]))):
        return "source_warning"
    return "review_warning"


def _snapshot(root: Path, feed: str, day: date):
    if not re.fullmatch(r"[0-9]{1,12}", feed) or day > date.today():
        raise ValueError("Select a retained feed and date.")
    folder = root / feed / day.strftime("%Y%m%d")
    stem = f"combined_{feed}_{day:%Y%m%d}"
    manifest = folder / (stem + ".manifest.json")
    if not _plain(folder) or not _plain(manifest) or not manifest.is_file() or manifest.stat().st_size > 1_000_000:
        raise ValueError("No safe recording timeline for this day.")
    raw = manifest.read_bytes()
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("combined_file") != stem + ".mp3"
            or str(data.get("feed_id")) != feed or data.get("archive_date") != day.isoformat()
            or data.get("timeline_version") not in (2, 3)
            or not isinstance(data.get("sources"), list)
            or not 0 < len(data["sources"]) <= MAX_BLOCKS_PER_DAY):
        raise ValueError("Unknown recording timeline. Preserve this day for manual review.")
    files = []
    end = 0.0
    for row in data["sources"]:
        name = row.get("source_file") if isinstance(row, dict) else None
        match = RAW_ARCHIVE_PATTERN.fullmatch(name) if isinstance(name, str) and name.isascii() else None
        if (not match or match["feed_id"] != feed or not _archive_stamp_matches_day(match["stamp"], day)
                or (files and files[-1].name >= name)):
            raise ValueError("The original block list is not safe or not in recording order.")
        start = float(row["combined_start_seconds"])
        duration = float(row["trimmed_duration_seconds"])
        if not math.isclose(start, end, abs_tol=.01) or not 0 < duration <= 86400:
            raise ValueError("Invalid timeline offsets.")
        end += duration
        files.append(folder / name)
    return data, files, hashlib.sha256(raw).hexdigest()


def _source_state(files: list[Path]):
    stamps = {}
    folder = files[0].parent
    expected = {p.name for p in files}
    for entry in os.scandir(folder):
        if not RAW_ARCHIVE_PATTERN.fullmatch(entry.name):
            continue
        if entry.name not in expected:
            raise ValueError("The day has additional blocks. Refresh it before review.")
        if entry.is_symlink() or not entry.is_file(follow_symlinks=False):
            raise ValueError("Unsafe source block.")
        stat = entry.stat(follow_symlinks=False)
        if not 0 < stat.st_size <= MAX_ARCHIVE_BLOCK_BYTES:
            raise ValueError("An original block is empty or too large.")
        stamps[entry.name] = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
    return stamps


def _receipts(root: Path, primary: str):
    journal = root / PIPELINE_SYNC_DATABASE
    if not primary or not journal.is_file() or not _plain(journal):
        return {}
    destination = hashlib.sha256(normalize_peer_url(primary).encode()).hexdigest()
    try:
        with closing(sqlite3.connect(journal.as_uri() + "?mode=ro", uri=True, timeout=1)) as db:
            rows = db.execute("""
                SELECT e.feed_id,e.archive_date,r.verified_at FROM
                  (SELECT feed_id,archive_date,MAX(sequence) AS sequence FROM events
                   WHERE kind='result' GROUP BY feed_id,archive_date) e
                INNER JOIN storage_receipts r ON e.sequence=r.sequence AND r.destination=?
                WHERE r.verified_at IS NOT NULL
            """, (destination,))
            return {(feed, day): stamp for feed, day, stamp in rows}
    except sqlite3.Error:
        return {}


def _result_index(root: Path, database: Path | None, feed: str = "", day: str = "") -> dict:
    """Only offer rehydration for recordings still tracked at this exact location."""
    if not database:
        return {}
    path = database.absolute()
    if not _plain(path) or not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
            sql = "SELECT feed_id,archive_date,audio_path,transcript_path,audio_sha256,transcript_sha256 FROM feed_days"
            rows = db.execute(sql + " WHERE feed_id=? AND archive_date=?", (feed, day)) if feed else db.execute(sql)
            return {(f, d): (Path(a), Path(t), ha, ht) for f, d, a, t, ha, ht in rows
                    if a and t and re.fullmatch("[0-9a-f]{64}", ha or "") and re.fullmatch("[0-9a-f]{64}", ht or "")
                    and Path(a).parent == root / f / d.replace("-", "")
                    and Path(a).name == f"combined_{f}_{d.replace('-', '')}.mp3"
                    and Path(t) == Path(a).parent / "transcripts" / (Path(a).stem + ".json")}
    except sqlite3.Error:
        return {}


def inventory(root: Path, primary: str = "", keep_days: int = 30, *, database: Path | None = None) -> dict:
    """Lightweight retention projection only; a receipt is not a raw-block backup."""
    root = root.resolve()
    if not 3 <= keep_days <= 3650:
        raise ValueError("Choose between 3 and 3650 days to keep.")
    receipts = _receipts(root, primary)
    results = _result_index(root, database) if primary else {}
    cutoff = date.today() - timedelta(days=keep_days - 1)
    days = []
    for feed in sorted(root.iterdir()):
        if not re.fullmatch(r"[0-9]{1,12}", feed.name) or not feed.is_dir() or not _plain(feed):
            continue
        for folder in feed.iterdir():
            if not re.fullmatch(r"[0-9]{8}", folder.name) or not folder.is_dir():
                continue
            label = f"{folder.name[:4]}-{folder.name[4:6]}-{folder.name[6:]}"
            try:
                day = date.fromisoformat(label)
            except ValueError:
                continue
            if not _plain(folder):
                continue
            recent = (date.today() - day).days < 3
            row = dict(feed=feed.name, day=label, receipt=receipts.get((feed.name, label), ""),
                       version=0, size=0, missing=0, blocks=0, outside=day < cutoff, recent=recent)
            try:
                if not any(p.suffix.lower() == ".mp3" or p.name.endswith(".manifest.json")
                           for p in folder.iterdir()):
                    continue
                meta, files, _ = _snapshot(root, feed.name, day)
                blocks = _source_state(files)
                row.update(version=meta["timeline_version"], blocks=len(files),
                           missing=len(files)-len(blocks), size=sum(v[1] for v in blocks.values()))
                saved = results.get((feed.name, label))
                if saved and not recent:
                    audio, transcript, _, _ = saved
                    if _plain(transcript.parent):
                        row["missing_result"] = sum(not p.is_file() for p in
                                                    (audio, transcript, transcript.with_suffix(".txt")))
            except (ValueError, OSError, TypeError, KeyError, RuntimeError):
                pass  # Show unknown or changing days; never count them toward retention.
            days.append(row)
    days.sort(key=lambda d: (d["day"], d["feed"]), reverse=True)
    return dict(days=days, keep_days=keep_days, legacy=sum(d["version"] == 2 for d in days),
                receipts=sum(bool(d["receipt"]) for d in days),
                outside_bytes=sum(d["size"] for d in days if d["outside"] and not d["missing"]),
                needs_review=sum(not d["recent"] and (not d["version"] or bool(d["missing"])
                                                       or bool(d.get("missing_result"))) for d in days))


def inspect_day(root: Path, feed: str, day: date, *, compare_primary: str = "",
                preview: bool = False) -> dict:
    root = root.resolve()
    meta, files, signature = _snapshot(root, feed, day)
    initial = _source_state(files)
    if len(files) != len(initial):
        raise ValueError("Original blocks are missing. Check the primary archive before rebuilding.")
    for row, path in zip(meta["sources"], files):
        if row.get("source_size", initial[path.name][1]) != initial[path.name][1]:
            raise ValueError("An original block has changed size. Preserve this day for review.")
    cuts, digests = compare_archive_cuts(files, meta["sources"])
    result = dict(feed=feed, day=day.isoformat(), version=meta["timeline_version"],
                  blocks=len(files), size=sum(s[1] for s in initial.values()), **cuts)
    if compare_primary:
        client, peer = _primary(compare_primary)
        remote, _, complete, proof = client._inventory(peer, feed, day, fresh=True)
        remote_hashes = {b.filename:b.sha256 for b in remote}
        result.update(matched=sum(remote_hashes.get(k) == v for k, v in digests.items()),
                      absent=sum(k not in remote_hashes for k in digests),
                      conflicting=sum(k in remote_hashes and remote_hashes[k] != v for k,v in digests.items()),
                      extra=len(remote_hashes.keys() - digests.keys()),
                      complete=complete and {b.filename:b.sha256 for b in proof} == digests)

    def unchanged():
        if (_snapshot(root, feed, day)[2] != signature or _source_state(files) != initial):
            raise ValueError("The day changed during review. Refresh before continuing.")

    unchanged()
    if preview:
        if day > date.today() - timedelta(days=3) or meta["timeline_version"] != 2 or not cuts["changes"]:
            raise ValueError("A preview needs a historical v2 recording with a verified timing difference.")
        destination = _export_folder(root, feed, day, "preview")
        identity = dict(manifest=signature, originals=digests)
        if destination.exists():
            prior = _review_record(destination)
            audio = destination / meta["combined_file"]
            manifest = audio.with_suffix(".manifest.json")
            if (prior.get("sources") != identity or not _plain(audio) or not _plain(manifest)
                    or not audio.is_file() or not manifest.is_file()
                    or ArchiveHashCache().sha256(audio) != prior.get("sha256")
                    or ArchiveHashCache().sha256(manifest) != prior.get("timeline_sha256")):
                raise ValueError("A different preview already exists. Review it before creating another.")
            result["decode"] = prior.get("decode", "review_warning")
        else:
            _space_check(root, result["size"])
            with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".preparing-") as staging:
                candidate = Path(staging) / "candidate"
                candidate.mkdir()
                audio = combine_mp3_files(candidate, feed, day, source_files=files)
                if not audio or not audio.stat().st_size:
                    raise ValueError("No review recording was produced.")
                result["decode"] = _check_decode(audio, files)
                record = dict(sources=identity, sha256=ArchiveHashCache().sha256(audio),
                              timeline_sha256=ArchiveHashCache().sha256(audio.with_suffix(".manifest.json")),
                              decode=result["decode"], audit=result)
                (candidate / "review.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
                unchanged()
                candidate.rename(destination)
        # Compare at the first divergence, not at the next boundary. Earlier
        # corrections shift subsequent joins by different amounts.
        timeline = json.loads((destination / meta["combined_file"]).with_suffix(".manifest.json").read_bytes())
        for change in cuts["changes"]:
            row = timeline["sources"][change["after_block"] - 1]
            new_end = row["combined_start_seconds"] + row["trimmed_duration_seconds"]
            change["preview_at"] = round(max(0, new_end - max(0, change["delta_seconds"])), 3)
        result["preview"] = str(destination)
        recording = files[0].parent / meta["combined_file"]
        if _plain(recording) and recording.is_file():
            result["recording"] = str(recording)
    return result


def audit_legacy(root: Path, overview: dict, progress) -> None:
    """Rank historical clock cuts on demand, without exporting or retaining any audio."""
    targets = [r for r in overview["days"] if r["version"] == 2 and not r["recent"]]
    total = changes = uncertain = failed = 0
    for index, row in enumerate(targets, 1):
        try:
            report = inspect_day(root, row["feed"], date.fromisoformat(row["day"]))
            if report["version"] != 2:
                raise ValueError("Timeline changed.")
            count = len(report["changes"])
            row.update(differences=count, uncertain=report["uncertain"],
                       difference_seconds=round(report["short_seconds"] + report["repeat_seconds"], 1))
            total += report["verified"]
            changes += count
            uncertain += report["uncertain"]
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            row["skipped"] = True
            failed += 1
        progress(index, len(targets))
    overview["days"].sort(key=lambda r: r.get("difference_seconds", -1), reverse=True)
    overview.update(audited=len(targets)-failed, skipped=failed, differences=changes,
                    verified=total, uncertain=uncertain)


def _primary(primary: str, *, timeout: float = 25):
    if not primary:
        raise ValueError("Configure a primary NAS first.")
    peer = normalize_peer_url(primary)
    client = LanArchiveSyncClient(enabled=True, peer_urls=[peer], discovery_enabled=False,
                                  sync_key=os.getenv("BROADCASTIFY_LAN_SYNC_KEY", ""),
                                  connect_timeout=1.5, read_timeout=timeout)
    if not client._peer_info(peer)["primary_storage"]:
        raise LanSyncError("The configured node does not report primary storage.")
    return client, peer


def _export_folder(root: Path, feed: str, day: date, kind: str) -> Path:
    parent = root / ".archive-review"
    if not _plain(parent):
        raise ValueError("Unsafe archive review folder.")
    parent.mkdir(exist_ok=True)
    target = parent / f"{kind}-{feed}-{day:%Y%m%d}"
    if not _plain(target):
        raise ValueError("Unsafe review destination.")
    return target


def verify_originals(root: Path, overview: dict, primary: str, progress) -> None:
    """Rehash both copies outside the chosen window, without copying audio."""
    import requests

    root = root.resolve()
    targets = [d for d in overview["days"] if d["outside"] and not d["recent"]]
    verified = size = blocks = no_proof = 0
    if targets:
        client, peer = _primary(primary)
    for index, row in enumerate(targets, 1):
        feed, day = row["feed"], date.fromisoformat(row["day"])
        row["originals"] = "Check local originals"
        if not row["version"] or row["missing"]:
            progress(index, len(targets))
            continue
        try:
            meta, files, signature = _snapshot(root, feed, day)
            initial = _source_state(files)
            if (len(files) != len(initial) or any(
                source.get("source_size", initial[p.name][1]) != initial[p.name][1]
                for p, source in zip(files, meta["sources"])
            )):
                continue
            hashes = ArchiveHashCache()
            local = {p.name: (initial[p.name][1], hashes.sha256(p)) for p in files}
            remote, _, complete, proof = client._inventory(peer, feed, day, fresh=True)
            if _snapshot(root, feed, day)[2] != signature or _source_state(files) != initial:
                continue
            if {b.filename: (b.size, b.sha256) for b in remote} != local:
                row["originals"] = "Different NAS originals"
            elif not complete or len(proof) != len(local):
                row["originals"] = "Bytes match · no completion proof"
                no_proof += 1
            else:
                row["originals"] = "Originals verified"
                verified += 1
                blocks += len(local)
                size += sum(s for s, _ in local.values())
        except (requests.RequestException, LanSyncError):
            raise
        except (ValueError, OSError, TypeError, KeyError, RuntimeError):
            pass  # Unreadable or changing day. Never count it as verified.
        finally:
            progress(index, len(targets))
    overview["days"].sort(key=lambda r: ("originals" not in r, r.get("originals") == "Originals verified"))
    overview.update(verified=verified, verified_bytes=size, verified_blocks=blocks,
                    no_proof=no_proof, rejected=len(targets)-verified-no_proof)


def verify_backups(root: Path, overview: dict, primary: str, progress) -> None:
    """One explicit, sequential pass. A missing publication is not a failed backup."""
    client, peer = _primary(primary)
    targets = [d for d in overview["days"] if not d["recent"]]
    verified = published = failed = consecutive = 0
    with client._lan_session() as session:
        for index, row in enumerate(targets, 1):
            with session.post(peer + "/api/lan/v1/storage-verify", headers=client._headers(),
                              json={"feed": row["feed"], "day": row["day"]},
                              timeout=(client.connect_timeout, client.read_timeout),
                              allow_redirects=False, stream=True) as response:
                if response.status_code == 409:
                    row["backup"] = "Check NAS"
                    failed += 1
                    consecutive += 1
                else:
                    response.raise_for_status()
                    data = client._bounded_json(response, 4096)
                    if (not isinstance(data, dict) or data.get("protocol") != LAN_PROTOCOL
                            or data.get("verified") is not True or not isinstance(data.get("receipt"), bool)):
                        raise LanSyncError("Unexpected storage verification response.")
                    verified += 1
                    consecutive = 0
                    published += int(data["receipt"])
                    row["backup"] = "NAS verified" if data["receipt"] else "Verified · no publication"
            progress(index, len(targets))
            if consecutive == 3:
                break  # Do not hammer a busy or misconfigured primary.
    current = _receipts(root.resolve(), primary)
    for row in overview["days"]:
        row["receipt"] = current.get((row["feed"], row["day"]), "")
    overview["days"].sort(key=lambda r: r.get("backup") != "Check NAS")
    overview.update(receipts=sum(bool(r["receipt"]) for r in overview["days"]),
                    verified=verified, published=published, rejected=failed,
                    unchecked=len(targets) - verified - failed)


def _review_record(destination: Path):
    path = destination / "review.json"
    if not _plain(path) or not path.is_file() or path.stat().st_size > 1_000_000:
        raise ValueError("Review the existing export before continuing.")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError("Review the existing export before continuing.")
    return value


def restore_result(root: Path, database: Path, feed: str, day: date, primary: str) -> dict:
    """Explicitly fill holes in a still-indexed working copy. No overwrite or re-import."""
    if day > date.today() - timedelta(days=3):
        raise ValueError("Growing days must use the active schedule.")
    root = root.resolve()
    _, files, manifest_hash = _snapshot(root, feed, day)
    key = (feed, day.isoformat())
    saved = _result_index(root, database, *key).get(key)
    if not saved:
        raise ValueError("Cannot verify the expected recording and transcript from this library.")
    audio, transcript, audio_hash, transcript_hash = saved
    paths = {"audio": audio, "json": transcript, "text": transcript.with_suffix(".txt")}
    if (audio.parent != files[0].parent or not _plain(transcript.parent)
            or not all(_plain(path) for path in paths.values())):
        raise ValueError("Check the local paths before restoring this day.")
    missing = [k for k, p in paths.items() if not p.exists()]
    if not missing:
        raise ValueError("The recording and transcript are already present.")
    client, peer = _primary(primary)
    fingerprints, _ = client._transcript_fingerprints(peer, feed, day)
    for fingerprint in fingerprints:
        inventory_rows, _ = client._transcript_inventory(peer, feed, day, fingerprint)
        group = {r.kind: r for r in inventory_rows if r.audio_filename == audio.name}
        if (set(group) == {"audio", "manifest", "json", "text"}
                and group["audio"].sha256 == audio_hash and group["json"].sha256 == transcript_hash
                and group["manifest"].sha256 == manifest_hash):
            break
    else:
        raise ValueError("No NAS copy matches the exact recording, transcript and local timeline.")
    for kind, path in paths.items():
        if kind not in missing and (not path.is_file() or client.hashes.sha256(path) != group[kind].sha256):
            raise ValueError("A local copy differs from the NAS. No files were restored.")
    _space_check(root, sum(group[k].size for k in missing))
    with tempfile.TemporaryDirectory(prefix=".restoring-", dir=root) as staging:
        staged = {k: Path(staging) / paths[k].name for k in missing}
        for kind, path in staged.items():
            client._download_transcript_artifact(peer, group[kind], path)
        data = json.loads(staged.get("json", transcript).read_bytes())
        if (data.get("audio_file") != audio.name or data.get("audio_sha256") != audio_hash
                or data.get("rendered_text_sha256") != group["text"].sha256):
            raise ValueError("The restored transcript does not reference these exact files.")
        if (_result_index(root, database, *key).get(key) != saved
                or _snapshot(root, feed, day)[2] != manifest_hash or not _plain(transcript.parent)):
            raise ValueError("The saved day changed. Check the library again.")
        transcript.parent.mkdir(exist_ok=True)
        for kind, path in paths.items():
            if kind in staged:
                if path.exists() or path.is_symlink():
                    raise ValueError("A file appeared during retrieval. Check the day again.")
            elif not _plain(path) or ArchiveHashCache().sha256(path) != group[kind].sha256:
                raise ValueError("A local file changed during retrieval. Check the day again.")
        # Publish the JSON last. A concurrent creator wins, never overwritten.
        # Each link is an independently verified complete file and retry skips it.
        for kind in ("audio", "text", "json"):
            if kind in staged:
                os.link(staged[kind], paths[kind])
    return {"restored": len(missing), "size": sum(group[k].size for k in missing)}


def recover_missing(root: Path, feed: str, day: date, primary: str) -> dict:
    """Retrieve missing files to a review folder, never overwrite the working archive."""
    if day > date.today() - timedelta(days=3):
        raise ValueError("Use the active schedule for recent days.")
    root = root.resolve()
    meta, files, signature = _snapshot(root, feed, day)
    before = _source_state(files)
    missing = [p.name for p in files if p.name not in before]
    if not missing:
        raise ValueError("No original blocks are missing.")
    client, peer = _primary(primary)
    inventory, _, complete, proof = client._inventory(peer, feed, day, fresh=True)
    blocks = {item.filename:item for item in proof}
    if (not complete or set(blocks) != {p.name for p in files}
            or len(inventory) != len(files)):
        raise ValueError("The NAS has not proven the exact original block list for this recording.")
    hashes = ArchiveHashCache()
    for p, row in zip(files, meta["sources"]):
        if (row.get("source_size", blocks[p.name].size) != blocks[p.name].size
                or (p.name in before and hashes.sha256(p) != blocks[p.name].sha256)):
            raise ValueError("Local and NAS originals conflict. No files were copied.")
    destination = _export_folder(root, feed, day, "recovery")
    expected = {name:blocks[name].sha256 for name in missing}
    record = dict(manifest=signature, recovered=expected)
    if destination.exists():
        if _review_record(destination) != record or any(
            not _plain(destination / name) or hashes.sha256(destination / name) != digest
            for name, digest in expected.items()
        ):
            raise ValueError("A different recovery copy already exists. Preserve it for review.")
    else:
        _space_check(root, sum(blocks[name].size for name in missing))
        with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".recovering-") as staging:
            candidate = Path(staging) / "originals"
            candidate.mkdir()
            for name in missing:
                client._download_block(peer, blocks[name], candidate / name)
            if _snapshot(root, feed, day)[2] != signature or _source_state(files) != before:
                raise ValueError("Local files changed during recovery. Check the day again.")
            (candidate / "review.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
            candidate.rename(destination)
    return dict(recovered=len(missing), preview=str(destination))
