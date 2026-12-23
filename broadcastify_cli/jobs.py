from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from . import nas_speech
from .audio import combine_mp3_files, combined_output_is_current
from .broadcastify import BroadcastifyClient, DownloadLimitExceeded
from .lan_sync import (
    LanArchiveCatalog,
    LanArchiveSyncClient,
    LanDownloadTurn,
    LanFeedSyncResult,
    LanProcessingTurn,
    LanSyncResult,
    LanTranscriptSyncResult,
    LanSyncError,
    merge_lan_sync_results,
)
from .models import JobRequest
from .pipeline_sync import PipelineSyncStore
from .transcription import LocalTranscriber
from .workflow_eta import workflow_scope, measure


EventCallback = Callable[[dict[str, Any]], None]


class JobRunner:
    def __init__(
        self,
        request: JobRequest,
        emit: EventCallback | None = None,
        client: BroadcastifyClient | None = None,
        lan_sync: LanArchiveSyncClient | None = None,
    ) -> None:
        request.validate()
        self.request = request
        self.emit = emit or (lambda _: None)
        self.client = client or BroadcastifyClient()
        self.lan_sync = lan_sync or LanArchiveSyncClient.from_settings(
            enabled=request.lan_sync_enabled,
            peer_urls=request.lan_peer_urls,
            discovery_enabled=request.lan_discovery_enabled,
        )

    @workflow_scope
    def run(self) -> dict[str, Any]:
        dates = list(self.request.dates())
        follower = getattr(self.lan_sync, "role", "master") == "follower"
        lan_enabled = self.lan_sync.enabled and not self.request.local_only
        if follower and not self.request.local_only:
            try:
                self.lan_sync.request_master_pipeline(
                    self.request.output_dir,
                    self.request.feed_id,
                    min(dates),
                    max(dates),
                    feed_name=self.request.feed_name,
                )
                self.emit(
                    {
                        "type": "log",
                        "stage": "master_request",
                        "message": (
                            "The requested range was queued on the Windows master; "
                            "this follower may acquire source blocks but will not "
                            "author model results."
                        ),
                    }
                )
            except Exception as exc:
                self.emit(
                    {
                        "type": "log",
                        "stage": "master_request",
                        "message": f"The Windows master request is pending: {exc}",
                    }
                )
        feed_reconciliation = LanFeedSyncResult(enabled=False)
        lan_results: dict[str, LanSyncResult] = {}
        lan_transcript_results: dict[str, LanTranscriptSyncResult] = {}
        if lan_enabled:
            self.emit(
                {
                    "type": "stage",
                    "stage": "lan_sync",
                    "message": (
                        "Checking the trusted LAN for each requested day "
                        "immediately before its Broadcastify fallback"
                    ),
                }
            )

        downloaded_days: list[tuple[Any, list[Path]]] = []
        quota_message: str | None = None
        quota_status = getattr(self.client, "archive_quota_status", None)
        initial_quota = (
            quota_status()
            if callable(quota_status) and not self.request.local_only
            else {}
        )
        if initial_quota and not bool(initial_quota.get("available", True)):
            quota_message = (
                "The local rolling archive-request guard has no automated "
                "slot available."
            )
            self.emit(
                {
                    "type": "log",
                    "stage": "download",
                    "message": (
                        "The rolling archive-request guard is full. This job "
                        "will process complete local or trusted-LAN days only; "
                        "Broadcastify will not be contacted until the ledger's "
                        "next safe slot."
                    ),
                }
            )
        authenticated = False
        queue_roles = {
            "leader": 0,
            "completed": 0,
            "quota_limited": 0,
            "deferred": 0,
            "uncoordinated": 0,
        }

        def ensure_authenticated() -> None:
            nonlocal authenticated
            if authenticated:
                return
            self.emit(
                {"type": "log", "message": "Authenticating with Broadcastify..."}
            )
            self.client.authenticate()
            authenticated = True

        for day_number, archive_date in enumerate(dates, start=1):
            day_label = archive_date.isoformat()
            if self.request.local_only:
                # Acquisition runs independently while model work uses a proven
                # retained snapshot. A newly available quota slot must never
                # turn this worker into a second website or LAN source writer.
                cache_state = self.client.cached_day_local(
                    self.request.feed_id,
                    archive_date,
                    self.request.output_dir,
                )
                if cache_state is not None:
                    cached, _expected = cache_state
                    downloaded_days.append((archive_date, cached))
                else:
                    self.emit(
                        {
                            "type": "log",
                            "stage": "download",
                            "message": (
                                f"Leaving {day_label} queued for acquisition: "
                                "this worker processes complete retained days only."
                            ),
                        }
                    )
                continue
            if self.request.reuse_completed_sources:
                cached = self.client.cached_day_local(
                    self.request.feed_id,
                    archive_date,
                    self.request.output_dir,
                    require_fresh=True,
                )
                if cached is not None:
                    downloaded_days.append((archive_date, cached[0]))
                    continue
            if lan_enabled:

                def lan_progress(message: str) -> None:
                    self.emit(
                        {
                            "type": "progress",
                            "stage": "lan_sync",
                            "current": day_number,
                            "total": len(dates),
                            "message": message,
                        }
                    )

                try:
                    sync_result = self.lan_sync.sync_day(
                        self.request.output_dir,
                        self.request.feed_id,
                        archive_date,
                        progress=lan_progress,
                    )
                except Exception as exc:
                    sync_result = LanSyncResult(
                        enabled=True,
                        failures=(str(exc),),
                    )
                lan_results[day_label] = sync_result

            if quota_message is not None:
                local_cache = getattr(self.client, "cached_day_local", None)
                cache_state = (
                    local_cache(
                        self.request.feed_id,
                        archive_date,
                        self.request.output_dir,
                    )
                    if callable(local_cache)
                    else None
                )
                if cache_state is not None:
                    cached, expected = cache_state
                    downloaded_days.append((archive_date, cached))
                    self.emit(
                        {
                            "type": "log",
                            "message": (
                                f"Reusing a locally proven completion snapshot for "
                                f"{day_label} ({expected} archive identities in "
                                f"{len(cached)} retained source files)."
                            ),
                        }
                    )
                else:
                    self.emit(
                        {
                            "type": "log",
                            "message": (
                                f"Skipping {day_label}: its local cache is incomplete, "
                                "and the Broadcastify download quota is already exhausted."
                            ),
                        }
                    )
                continue

            def queue_progress(message: str) -> None:
                self.emit(
                    {
                        "type": "progress",
                        "stage": "lan_queue",
                        "current": day_number,
                        "total": len(dates),
                        "message": message,
                    }
                )

            coordinate = getattr(self.lan_sync, "wait_for_download_turn", None)
            turn = (
                coordinate(
                    self.request.output_dir,
                    self.request.feed_id,
                    archive_date,
                    progress=queue_progress,
                    defer_active=True,
                )
                if lan_enabled and callable(coordinate)
                else LanDownloadTurn(role="uncoordinated")
            )
            queue_roles[turn.role] = queue_roles.get(turn.role, 0) + 1
            if turn.sync_result.enabled:
                lan_results[day_label] = merge_lan_sync_results(
                    (
                        lan_results.get(
                            day_label,
                            LanSyncResult(enabled=True),
                        ),
                        turn.sync_result,
                    )
                )
            for warning in turn.warnings:
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_queue",
                        "message": warning,
                    }
                )
            if turn.role == "completed":
                downloaded_days.append((archive_date, list(turn.audio_files)))
                remember_complete = getattr(
                    self.client,
                    "remember_cached_day_complete",
                    None,
                )
                if callable(remember_complete) and not remember_complete(
                    self.request.feed_id,
                    archive_date,
                    self.request.output_dir,
                    turn.audio_files,
                ):
                    self.emit(
                        {
                            "type": "log",
                            "stage": "lan_queue",
                            "message": (
                                f"The LAN completion for {day_label} is usable now, "
                                "but its local completion snapshot could not be "
                                "persisted for an offline retry."
                            ),
                        }
                    )
                completion_kind = (
                    "rolling current-day snapshot"
                    if turn.rolling
                    else "LAN acquisition"
                )
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_queue",
                        "message": (
                            f"Reused the completed {completion_kind} for {day_label} "
                            f"({len(turn.audio_files)} verified source blocks); "
                            "Broadcastify was not contacted for this day."
                        ),
                    }
                )
                continue
            if turn.role == "quota_limited":
                quota_message = (
                    "A trusted-LAN producer reached Broadcastify's shared "
                    "archive download quota."
                )
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_queue",
                        "message": (
                            f"Skipping upstream acquisition for {day_label}: "
                            "another LAN producer already reached the shared "
                            "download limit. Its completed partial blocks remain "
                            "available for a later resume."
                        ),
                    }
                )
                continue
            if turn.role == "deferred":
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_queue",
                        "message": (
                            f"Deferred {day_label}: its LAN producer is still "
                            "active or temporarily unreachable, so this client "
                            "will not duplicate the upstream archive requests."
                        ),
                    }
                )
                continue
            if turn.role == "leader":
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_queue",
                        "message": (
                            f"This client is the sole LAN upstream producer for "
                            f"{day_label}; peers can copy blocks as they complete."
                        ),
                    }
                )

            self.emit(
                {
                    "type": "stage",
                    "stage": "download",
                    "message": f"Downloading {day_label} ({day_number}/{len(dates)})",
                }
            )

            def download_progress(current: int, total: int, message: str) -> None:
                self.emit(
                    {
                        "type": "progress",
                        "stage": "download",
                        "current": current,
                        "total": total,
                        "message": message,
                    }
                )

            try:
                if turn.is_leader:
                    with self.lan_sync.maintain_download_lease(turn) as heartbeat:
                        try:
                            ensure_authenticated()
                            audio_files = self.client.download_day(
                                self.request.feed_id,
                                archive_date,
                                self.request.output_dir,
                                jobs=self.request.download_jobs,
                                progress=download_progress,
                                admit_download=heartbeat.assert_active,
                            )
                        except DownloadLimitExceeded:
                            quota = self.client.archive_quota_status()
                            warning = self.lan_sync.finish_download_turn(
                                turn,
                                outcome="quota_limited",
                                block_count=len(
                                    self.lan_sync.local_source_files(
                                        self.request.output_dir,
                                        self.request.feed_id,
                                        archive_date,
                                    )
                                ),
                                retry_after_seconds=max(
                                    5.0,
                                    float(
                                        quota.get("next_request_seconds")
                                        or 5.0
                                    ),
                                ),
                            )
                            if warning:
                                self.emit(
                                    {
                                        "type": "log",
                                        "stage": "lan_queue",
                                        "message": warning,
                                    }
                                )
                            raise
                        except Exception:
                            warning = self.lan_sync.finish_download_turn(
                                turn,
                                outcome="failed",
                            )
                            if warning:
                                self.emit(
                                    {
                                        "type": "log",
                                        "stage": "lan_queue",
                                        "message": warning,
                                    }
                                )
                            raise
                        else:
                            warning = self.lan_sync.finish_download_turn(
                                turn,
                                outcome="complete",
                                block_count=len(audio_files),
                                source_files=audio_files,
                            )
                            if warning:
                                self.emit(
                                    {
                                        "type": "log",
                                        "stage": "lan_queue",
                                        "message": warning,
                                    }
                                )
                    for warning in heartbeat.warnings:
                        self.emit(
                            {
                                "type": "log",
                                "stage": "lan_queue",
                                "message": warning,
                            }
                        )
                else:
                    ensure_authenticated()
                    audio_files = self.client.download_day(
                        self.request.feed_id,
                        archive_date,
                        self.request.output_dir,
                        jobs=self.request.download_jobs,
                        progress=download_progress,
                    )
            except DownloadLimitExceeded as exc:
                quota_message = str(exc)
                self.emit(
                    {
                        "type": "log",
                        "stage": "download",
                        "message": (
                            f"Download quota reached while acquiring {day_label}. "
                            "No more archive download requests will be made in this job; "
                            "complete cached days will still be processed."
                        ),
                    }
                )
                continue
            downloaded_days.append((archive_date, audio_files))

        if lan_enabled:
            copied = sum(value.blocks_copied for value in lan_results.values())
            copied_bytes = sum(value.bytes_copied for value in lan_results.values())
            failures = [
                failure
                for value in lan_results.values()
                for failure in value.failures
            ]
            reached = max(
                (value.peers_reached for value in lan_results.values()),
                default=0,
            )
            if copied:
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_sync",
                        "message": (
                            f"LAN archive reuse supplied {copied} source block"
                            f"{'s' if copied != 1 else ''} "
                            f"({copied_bytes / (1024 * 1024):.1f} MiB). "
                            "Those blocks did not consume Broadcastify download quota."
                        ),
                    }
                )
            elif reached:
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_sync",
                        "message": (
                            "Trusted-LAN peers were reachable, but they had no missing "
                            "source blocks for this request."
                        ),
                    }
                )
            else:
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_sync",
                        "message": (
                            "No trusted-LAN archive peer answered; the job used the "
                            "local cache and quota-safe website fallback."
                        ),
                    }
                )
            if failures:
                self.emit(
                    {
                        "type": "log",
                        "stage": "lan_sync",
                        "message": (
                            f"LAN reuse reported {len(failures)} peer warning"
                            f"{'s' if len(failures) != 1 else ''}; website fallback "
                            f"remained available. First warning: {failures[0]}"
                        ),
                    }
                )

        # Secure every available source day before model setup can delay or fail.
        transcriber = None
        cache_checker = None
        transcription_options: dict[str, Any] = {}
        if self.request.transcribe and not follower and any(files for _, files in downloaded_days):
            transcription_options = {
                "model_name": self.request.model,
                "asr_engine": self.request.asr_engine,
                "device": self.request.device,
                "device_index": self.request.device_index,
                "compute_type": self.request.compute_type,
                "asr_model_path": self.request.asr_model_path,
                "diarization_engine": self.request.diarization_engine,
                "diarization_device": self.request.diarization_device,
                "diarize": self.request.diarize,
                "huggingface_token": (
                    self.request.huggingface_token
                    or os.getenv("HUGGINGFACE_TOKEN")
                    or os.getenv("HF_TOKEN")
                ),
                "batch_size": self.request.batch_size,
                "min_speakers": self.request.min_speakers,
                "max_speakers": self.request.max_speakers,
            }
            cache_checker = LocalTranscriber(**transcription_options, load_models=False)

        def inference_transcriber(*, prepared_speakers: bool) -> LocalTranscriber:
            nonlocal transcriber
            if transcriber is not None:
                return transcriber
            self.emit(
                {
                    "type": "log",
                    "message": (
                        f"Archive acquisition is checkpointed; loading local model {self.request.model}..."
                    ),
                }
            )
            with measure("audio_setup"):
                transcriber = LocalTranscriber(
                    **transcription_options, defer_diarization=prepared_speakers,
                )
            self.emit(
                {
                    "type": "log",
                    "message": (
                        "Transcription: "
                        f"{getattr(transcriber, 'backend_description', f'{transcriber.device}:{transcriber.device_index} ({transcriber.compute_type})')}. "
                        "Diarization: "
                        f"{getattr(transcriber, 'diarization_engine', 'community-1')} "
                        f"on {getattr(transcriber, 'diarization_device', 'auto')}."
                    ),
                }
            )
            return transcriber

        processing_fingerprint = str(
            getattr(cache_checker, "processing_fingerprint", "") or ""
        )

        day_results: list[dict[str, Any]] = []
        pending_processing_days: list[str] = []
        batched_processing_days: set[str] = set()
        waiting_for_speakers = False
        processing_roles = {
            "leader": 0,
            "completed": 0,
            "deferred": 0,
            "uncoordinated": 0,
            "local_cache": 0,
        }
        processing_days_started = 0
        primary_url = os.environ.get("BROADCASTIFY_PRIMARY_URL", "").strip()
        offer_speakers = bool(
            primary_url and os.environ.get("BROADCASTIFY_NAS_SPEAKERS") == "true"
            and not follower and cache_checker and self.request.max_processing_days is not None
            and self.request.combine and self.request.diarize
            and self.request.diarization_engine == "community-1"
            and (self.request.min_speakers, self.request.max_speakers) == (2, 8)
            and cache_checker.asr_engine == "faster-whisper"
        )

        def matching_transcripts(inputs: list[Path]) -> list[Path]:
            current = getattr(cache_checker, "current_transcripts", None)
            if not callable(current):
                return []
            return list(current(inputs))

        def sync_matching_transcripts(
            archive_date: Any,
            inputs: list[Path],
        ) -> list[Path]:
            return matching_transcripts(inputs)

        # Acquisition follows newest-first quota policy. Bounded model turns
        # must drain closed, older days first: a growing recent day must not
        # repeatedly consume the only model slot and starve retained backlog.
        if self.request.max_processing_days is not None:
            downloaded_days.sort(key=lambda value: value[0])
        for archive_date, audio_files in downloaded_days:
            day_label = archive_date.isoformat()
            day_dir = (
                Path(self.request.output_dir)
                / self.request.feed_id
                / archive_date.strftime("%Y%m%d")
            )

            if follower:
                master_result = (
                    self.lan_sync.sync_master_results(
                        self.request.output_dir,
                        self.request.feed_id,
                        archive_date,
                    )
                    if not self.request.local_only
                    else LanTranscriptSyncResult(enabled=False)
                )
                lan_transcript_results[day_label] = master_result
                transcripts = list(master_result.transcripts)
                if not transcripts:
                    pending_processing_days.append(day_label)
                day_results.append(
                    {
                        "date": day_label,
                        "audio_files": [str(path) for path in audio_files],
                        "transcripts": [str(path) for path in transcripts],
                        "combined_file": None,
                    }
                )
                continue

            combined = None
            offered = False
            if (self.request.max_processing_days is not None
                    and self.request.transcribe and self.request.diarize
                    and self.request.diarization_engine == "community-1"):
                from .library import current_day_processing_not_before
                stem = f"combined_{self.request.feed_id}_{archive_date:%Y%m%d}"
                previous_audio = day_dir / f"{stem}.mp3"
                offered = offer_speakers and bool(nas_speech.pending(previous_audio))
                transcript = day_dir / "transcripts" / f"{stem}.json"
                due = current_day_processing_not_before(transcript, archive_date)
                if due and not offered and not combined_output_is_current(
                    previous_audio, day_dir / f"{stem}.manifest.json", audio_files,
                ):
                    pending_processing_days.append(day_label)
                    batched_processing_days.add(day_label)
                    self.emit({"type": "log", "stage": "transcribe", "message": (
                        f"New audio for {day_label} is retained; automatic speaker/"
                        f"transcript rebuilding is batched until {due}. "
                        "Finish locally can update it now."
                    )})
                    day_results.append({"date": day_label,
                        "audio_files": [str(path) for path in audio_files],
                        "transcripts": [], "combined_file": str(previous_audio)})
                    continue
            if offered:
                # New raw blocks are safe. Keep the exact recording already
                # being labeled until this pass imports it or falls back.
                combined = previous_audio
            elif self.request.combine and audio_files:
                self.emit(
                    {
                        "type": "stage",
                        "stage": "combine",
                        "message": f"Combining {day_label}",
                    }
                )
                combined = combine_mp3_files(
                    day_dir,
                    self.request.feed_id,
                    archive_date,
                    source_files=audio_files,
                    delete_sources=not self.request.keep_originals and not primary_url,
                    feed_name=self.request.feed_name,
                )

            # A combined job must be transcribed after concatenation. This gives
            # pyannote one continuous timeline and prevents speaker labels from
            # restarting independently in every source archive.
            transcription_inputs = [combined] if combined else audio_files
            transcripts: list[Path] = []
            if cache_checker and transcription_inputs:
                transcripts = sync_matching_transcripts(
                    archive_date,
                    transcription_inputs,
                )
                if transcripts:
                    processing_roles["local_cache"] += 1
                    self.emit(
                        {
                            "type": "log",
                            "stage": "lan_processing",
                            "message": (
                                f"Reused matching local or LAN transcript artifacts "
                                f"for {day_label}; the model was not run again."
                            ),
                        }
                    )

                if (
                    not transcripts
                    and self.request.max_processing_days is not None
                    and processing_days_started >= self.request.max_processing_days
                ):
                    pending_processing_days.append(day_label)
                    self.emit(
                        {
                            "type": "log",
                            "stage": "lan_processing",
                            "message": (
                                f"Queued local model work for {day_label}; this scheduled "
                                "pass reached its processing-day limit and will return "
                                "to archive acquisition before continuing."
                            ),
                        }
                    )
                    day_results.append(
                        {
                            "date": day_label,
                            "audio_files": [str(path) for path in audio_files],
                            "transcripts": [],
                            "combined_file": str(combined) if combined else None,
                        }
                    )
                    continue

                processing_turn = LanProcessingTurn(role="uncoordinated")
                if not transcripts:
                    processing_roles[processing_turn.role] = (
                        processing_roles.get(processing_turn.role, 0) + 1
                    )
                for warning in processing_turn.warnings:
                    self.emit(
                        {
                            "type": "log",
                            "stage": "lan_processing",
                            "message": warning,
                        }
                    )

                if not transcripts and processing_turn.role in {
                    "completed",
                    "deferred",
                }:
                    transcripts = sync_matching_transcripts(
                        archive_date,
                        transcription_inputs,
                    )
                    if not transcripts:
                        pending_processing_days.append(day_label)
                        self.emit(
                            {
                                "type": "log",
                                "stage": "lan_processing",
                                "message": (
                                    f"Deferred model work for {day_label}; another "
                                    "node owns or just completed the identical model/day. "
                                    "This job will reconcile its artifacts again before exit."
                                ),
                            }
                        )
                elif not transcripts:
                    prepared = None
                    if offer_speakers and combined:
                        prepared = nas_speech.offer(
                            combined, cache_checker, primary_url, self.lan_sync.sync_key,
                        )
                        if prepared == "pending":
                            waiting_for_speakers = True
                            pending_processing_days.append(day_label)
                            batched_processing_days.add(day_label)
                            processing_roles["deferred"] += 1
                            self.emit({"type": "log", "stage": "lan_processing", "message":
                                       f"NAS labeling speakers for {day_label}; acquisition can continue."})
                            day_results.append({"date": day_label, "audio_files": [str(path) for path in audio_files],
                                                "transcripts": [], "combined_file": str(combined)})
                            continue
                        if prepared is None:
                            self.emit({"type": "log", "stage": "lan_processing", "message":
                                       f"Windows handling speaker overflow for {day_label}."})
                    processing_days_started += 1
                    transcriber = inference_transcriber(
                        prepared_speakers=isinstance(prepared, nas_speech.PreparedSpeakers),
                    )
                    self.emit(
                        {
                            "type": "stage",
                            "stage": "transcribe",
                            "message": f"Transcribing {day_label}",
                        }
                    )

                    def transcription_progress(
                        current: int,
                        total: int,
                        message: str,
                    ) -> None:
                        self.emit(
                            {
                                "type": "progress",
                                "stage": "transcribe",
                                "current": current,
                                "total": total,
                                "message": message,
                            }
                        )

                    if isinstance(prepared, nas_speech.PreparedSpeakers) and combined:
                        transcripts = [transcriber.transcribe_file(
                            combined, progress=lambda detail: transcription_progress(1, 1, detail),
                            prepared=prepared,
                        )]
                    elif processing_turn.is_leader:
                        heartbeat_manager = self.lan_sync.maintain_processing_lease(
                            processing_turn
                        )
                        with heartbeat_manager as heartbeat:
                            try:
                                heartbeat.assert_active()
                                transcripts = transcriber.transcribe_files(
                                    transcription_inputs,
                                    progress=transcription_progress,
                                )
                                heartbeat.assert_active()
                                artifact_count = len(
                                    LanArchiveCatalog(
                                        self.request.output_dir,
                                        enabled=True,
                                        queue_enabled=False,
                                    ).transcript_inventory(
                                        self.request.feed_id,
                                        archive_date,
                                        processing_fingerprint,
                                    )
                                )
                                minimum_artifacts = 3 * len(transcription_inputs)
                                if artifact_count < minimum_artifacts:
                                    raise LanSyncError(
                                        "The completed model run did not publish a "
                                        "complete hash-verified transcript artifact set."
                                    )
                            except Exception:
                                warning = self.lan_sync.finish_processing_turn(
                                    processing_turn,
                                    outcome="failed",
                                )
                                if warning:
                                    self.emit(
                                        {
                                            "type": "log",
                                            "stage": "lan_processing",
                                            "message": warning,
                                        }
                                    )
                                raise
                            else:
                                warning = self.lan_sync.finish_processing_turn(
                                    processing_turn,
                                    outcome="complete",
                                    artifact_count=artifact_count,
                                )
                                if warning:
                                    self.emit(
                                        {
                                            "type": "log",
                                            "stage": "lan_processing",
                                            "message": warning,
                                        }
                                    )
                        for warning in heartbeat.warnings:
                            self.emit(
                                {
                                    "type": "log",
                                    "stage": "lan_processing",
                                    "message": warning,
                                }
                            )
                    else:
                        transcripts = transcriber.transcribe_files(
                            transcription_inputs,
                            progress=transcription_progress,
                        )

            if transcripts and combined and offered:
                nas_speech.finish(combined)
            day_results.append(
                {
                    "date": day_label,
                    "audio_files": [str(path) for path in audio_files],
                    "transcripts": [str(path) for path in transcripts],
                    "combined_file": str(combined) if combined else None,
                }
            )
            if transcripts and processing_fingerprint:
                # Legacy local caches remain usable, but cannot be advertised
                # under today's model identity without their original hashes.
                # The LAN catalog verifies the actual bytes before transfer.
                for transcript in transcripts:
                    try:
                        metadata = json.loads(Path(transcript).read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        break
                    if not isinstance(metadata, dict) or (
                        metadata.get("processing_fingerprint") != processing_fingerprint
                        or any(not re.fullmatch(r"[0-9a-f]{64}", str(metadata.get(key) or ""))
                               for key in ("audio_sha256", "rendered_text_sha256"))
                    ):
                        break
                else:
                    with PipelineSyncStore(self.request.output_dir) as journal:
                        journal.record_result(
                            self.request.feed_id,
                            archive_date,
                            processing_fingerprint,
                        )

        # A peer may finish while this node processes another day. Pull those
        # artifacts once more without waiting; anything still active remains a
        # durable scheduled retry instead of being duplicated here.
        if cache_checker and pending_processing_days:
            still_pending: list[str] = []
            by_date = {value["date"]: value for value in day_results}
            for day_label in pending_processing_days:
                if day_label in batched_processing_days:
                    still_pending.append(day_label)
                    continue
                value = by_date[day_label]
                inputs = (
                    [Path(value["combined_file"])]
                    if value["combined_file"]
                    else [Path(path) for path in value["audio_files"]]
                )
                transcripts = sync_matching_transcripts(
                    date.fromisoformat(day_label),
                    inputs,
                )
                if transcripts:
                    value["transcripts"] = [str(path) for path in transcripts]
                else:
                    still_pending.append(day_label)
            pending_processing_days = still_pending

        completed_dates = {day for day, _files in downloaded_days}
        missing_days = [
            value.isoformat()
            for value in dates
            if value not in completed_dates
        ]
        download_limited = quota_message is not None and bool(missing_days)
        result = {
            "feed_id": self.request.feed_id,
            "feed_name": self.request.feed_name,
            "output_dir": str(self.request.output_dir),
            "days": day_results,
            "requested_days": len(dates),
            "completed_days": len(day_results),
            "download_limited": download_limited,
            "missing_days": missing_days,
            "pending_processing_days": pending_processing_days,
            "waiting_for_speakers": waiting_for_speakers,
            "lan_sync": {
                "enabled": lan_enabled,
                "blocks_copied": sum(
                    value.blocks_copied for value in lan_results.values()
                ),
                "bytes_copied": sum(
                    value.bytes_copied for value in lan_results.values()
                ),
                "days": {
                    day: value.to_dict() for day, value in lan_results.items()
                },
                "acquisition_queue": queue_roles,
                "processing_queue": processing_roles,
                "transcripts": {
                    day: value.to_dict()
                    for day, value in lan_transcript_results.items()
                },
                "feed_reconciliation": feed_reconciliation.to_dict(),
            },
        }
        if pending_processing_days:
            message = (
                f"Archive acquisition completed; {len(pending_processing_days)} "
                "day(s) still need local model processing and "
                "will continue on the next scheduled pass."
            )
        elif not download_limited:
            message = "All operations completed."
        else:
            message = (
                f"Completed {len(day_results)}/{len(dates)} requested days. "
                "Broadcastify's download quota stopped new archive requests; "
                "incomplete days remain safely resumable."
            )
        self.emit({"type": "complete", "message": message, "result": result})
        return result
