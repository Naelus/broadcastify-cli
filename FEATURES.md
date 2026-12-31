# Feature inventory

Last updated: December 31, 2026

Status labels: **Validated**, **Implemented**, **Evaluated**, **Foundation**, or
**Planned**. Detailed behavior and retained validation evidence belong in
[`docs/`](docs/README.md). Actionable work is tracked in
[GitHub Issues](https://github.com/Naelus/broadcastify-cli/issues).

## Acquisition and discovery

| Capability | Status | Notes |
|---|---|---|
| Website-login feed search | Validated | Agency/place/ZIP search through Broadcastify website endpoints, not the official API. |
| Radius and ordered-ZIP profiles | Validated | Approximate ZCTA radius expansion, county-directory parsing, public-safety filter, explicit feed review. |
| Cache-aware archive acquisition | Validated | One-to-one provider-ID/timeline index with legacy collapse detection and targeted repair, duplicate-listing suppression, sequential pacing, newest/previous priority, current-day refresh, process-safe 248-primary/250-additional rolling ledgers, and immediate 429 stop. |
| Source-specific progress | Validated | Each ready block reports local cache versus Broadcastify download; LAN copies name the exact peer-sourced block. |
| Nearest-first area queue | Validated | Persists stop points, skips complete feeds, resumes partial work, stops lower priorities on quota exhaustion. |
| Per-feed daily schedules | Validated | Explicitly selected feeds retain their processing profile, recent-day lookback, optional historical catch-up boundary in either self-clearing or recurring full-range mode, and a non-secret account policy. Windows checks the recent three days across all enabled feeds before historical acquisition; third-and-later accounts keep 50 rolling requests reserved for that current range and can use remaining headroom for older days. Range work starts with the newest day and moves backward toward the saved boundary. Written-authorization mode uses acquisition-only turns to rotate immediately and sequentially across isolated account credentials, cookies, and 248-primary/250-additional rolling ledgers before local model work; each scheduled model pass then yields after one retained day so every account's newly released allowance is checked before the next long inference run. Already-current transcript and analysis fingerprints are skipped during quota-only rechecks. Otherwise schedules remain single-account. Visible default-on Windows startup uses a per-user supervised task, independent of the installer or editor; failures retry up to three times and normal close stays closed. It keeps the desktop scheduler available, interrupted/incomplete runs and app-maintenance shutdowns resume retained work, an explicit user cancellation remains final for that day, failed runs retry the same due date after a bounded backoff, and quota-paused schedules recheck LAN/local progress every five minutes while the persistent guard leaves provider requests deferred to the next safe rolling slot. Every scheduler binds jobs to its currently selected Library so a stale path cannot re-fetch the same archive IDs into another root. |
| Optional trusted-LAN followers | Validated | Windows is the standalone post-download master and owns the only authoritative model and analysis pipeline. It serves follower requests without background-pulling their journals, never waits on a follower, and contacts followers only for the selected feed/day when the user explicitly enables LAN source reuse. Optional follower Web surfaces can relay jobs, cancellation, schedules, and catch-up intent over the authenticated private-LAN channel; master loss returns a visible service error instead of starting a competing pipeline. Followers may acquire guarded source days and pull bounded completed Windows-authored deltas. Credentials, cookies, models, analysis databases, incidents, and summaries are never accepted from followers. |
| Shared master Jobs | Implemented | NAS Master jobs and desktop Jobs show the same durable queue and native/remote job identities, scoped catch-up submission using saved Windows profiles, pause/resume/cancel/run-next, retained-stage progress, and reconnect/restart recovery. Windows owns follow-up processing; NAS review reads saved master summaries, citations, transcripts and ranged audio. Copy status is separate from model completion. See [shared jobs](docs/features/shared-master-jobs.md). |
| Full workflow ETA | Implemented | Master-computed estimates cover all unfinished retained feed-days and each job's requested scope, with queue delays, successful per-machine/profile timing, checkpoint reuse, and honest learning/source/quota/pause states. Both clients use the same timestamped result; current-step counters remain separate. |

See [archive acquisition](docs/features/archive-acquisition.md),
[rate limits](docs/rate-limits.md), and [LAN sharing](docs/lan-archive-sync.md).

## Processing and persistence

| Capability | Status | Notes |
|---|---|---|
| Continuous daily audio | Validated | Combination precedes ASR/diarization; overlap-aware timeline manifest and atomic refresh. |
| faster-whisper CUDA/CPU | Validated | Windows CUDA remains the reference. [Matched Turbo refreshes](docs/validation/speech-placement.md#matched-nas-turbo-replay) ran faster than real time on the NAS CPU, but the saved word timings and content did not agree closely enough to switch. |
| whisper.cpp Vulkan/Metal/CPU | Validated/Implemented | Vulkan is real-machine validated; Metal is implemented but awaits a real Mac run. |
| OpenVINO Whisper | Validated | Real decode with honest recorded CPU fallback when an accelerator rejects the model. |
| Windows ML Whisper | Validated | Packaged helper and real CPU Base decode; each completed audio chunk is atomically checkpointed so Cancel, app updates, or interrupted coding sessions resume the same transcript instead of restarting the day. GPU validation is scoped to the future packaged app in [#4](https://github.com/Naelus/broadcastify-cli/issues/4). |
| Qwen3-ASR CPU preview | Evaluated | [Three complete days](docs/validation/speech-placement.md) showed critical-word drift. Silent and steady regions are screened; timestamps describe the source region, not individual words. Keep this opt-in. |
| Community-1 diarization | Validated | Accuracy default on CUDA/CPU; can improve an existing transcript without repeating ASR. A paired primary NAS can label one scheduled clip and queue one more within a shared time budget. Windows verifies the labels and handles overflow. [Matched NAS and CUDA refreshes](docs/validation/speech-placement.md#nas-worker-and-windows-overflow-on-the-same-refreshes). |
| Portable CPU speaker preview | Validated | Checksum-managed sherpa-onnx models, bounded chunks, atomic resume and chunk-local anonymous labels. [CUDA took longer on the trial clips](docs/validation/speech-placement.md#speaker-preview-on-windows); [human scoring](https://github.com/Naelus/broadcastify-cli/issues/3) remains open. |
| Persistent evidence store | Validated | SQLite/FTS, embeddings, incidents, summaries, Q&A, profiles/queues, prompt/source versioning and checkpoints; every review/query/brief/clip consumer enforces the retained revision. |

See [audio processing](docs/features/audio-processing.md),
[storage and resume](docs/reference/storage-and-resume.md), and
[hardware backends](docs/hardware-backends.md).

## Analysis and evidence

| Capability | Status | Notes |
|---|---|---|
| Quantized local analysis | Validated | Gemma 4 12B `Q4_0` through llama.cpp; Vulkan/CPU/auto-offload, payload-bounded windows, and per-window resume. |
| Semantic retrieval | Validated | BGE Small/FastEmbed passage index persisted in SQLite. |
| Evidence-gated incidents | Validated | Exact citations, critical-concept support, bounded gaps, outcome rejection, category/priority correction. |
| Cited-name private review | Validated | Spoken names preserved; inferred/normalized identities forbidden; high-risk identifiers masked. |
| Daily and weekly briefs | Validated | Current-version incidents only, explicit coverage gaps and grounding checks. |
| Repetition warnings | Implemented | [Read-time screening](docs/features/library-and-review.md#suspected-transcription-loops) on Windows and web keeps old reports reviewable without quoting rapid loops in daily review or new answers. |
| Report counts by category | Validated | Local, cited counts across the selected analyzed days, without embeddings or model startup. Missing analysis stays visible. |
| What changed | Validated | Shipped in 0.4.93: cited new/updated saved incidents, per-feed date range, explicit coverage gaps, stable revision bookmarks, and Windows-master browser relay. Offline restart and acknowledgement checks cover the retained behavior. |
| Range, monthly, and whole-feed Q&A | Validated | Friendly-name feed picker, visibly labeled responsive question-scope controls, one-click calendar-month or entire-downloaded-span scope, local downloaded/question-ready coverage preview that distinguishes complete local work from partial audio still needing acquisition, compact gap enforcement, date-diverse retrieved evidence, deterministic category/location/weekday/time-block pattern records with required E/I/P citations, backend-owned cited event dates/times (or an explicit archive offset when clock time is unavailable), deterministic withholding when any generated material statement lacks a valid inline citation, bounded multi-turn follow-ups, visible month/hotspot starters, and local Q&A audit persistence; New chat returns to scope selection instead of scrolling it away, and quantized Gemma 4 12B remains the default provider. |
| Evidence clips and export | Validated | Exact hashed citation clip plus separately labeled surrounding context. |
| External provider contracts | Validated | OpenAI Responses, compatible `/v1`, and saved-login Codex behind explicit transcript-sharing consent. |

See [evidence analysis](docs/features/evidence-analysis.md),
[privacy decisions](docs/decisions/evidence-and-privacy.md), and
[model providers](docs/model-providers.md).

## User experience and deployment

**System activity → [Archive care](docs/reference/storage-and-resume.md#archive-care)**
checks older recording boundaries, ranks days by estimated timing differences
and projects local storage use on either host. Windows can check NAS recovery
records, restore only verified missing library files, rehash original blocks
on both machines for a day or outside the chosen storage window, and recover
missing blocks to a separate folder.
Compare the original and a decoded preview at the same audio change without
rewriting the library. No automatic eviction or reanalysis.

**System activity → Operational alerts** shows recent job problems, requested
completions and committed reports. Local Windows notifications and in-page
web alerts are separate opt-ins; neither distributes scanner content.

| Capability | Status | Notes |
|---|---|---|
| Native WinUI 3 shell | Validated | Task navigation for Library, New Archive, Review & Ask, Area Watch, Settings, and About & Support; the support surface shows the installed version/runtime and opens local data or copies credential-free diagnostic context. Acquisition/transcription runs as a background pipeline while non-conflicting review/chat/library actions remain available, same-feed file handles are guarded, model analysis is serialized, and bursty worker output remains off the UI thread and in the rotating diagnostic log. A fixed 48-pixel app-owned chrome row supplies its own drag surface, pin, minimize, maximize/restore, close, and docked-sidebar controls instead of depending on framework title-bar visibility. Pinning reserves either Windows desktop edge through an AppBar, retains the target monitor plus independent floating/maximized placement, uses a captured inner-edge resize grip, removes the floating non-client border and rounded corners while pinned, keeps the chrome row visible, and switches every major surface to a stacked compact layout. The build-owned rendered E2E gate validates nine window sizes around every responsive boundary; all named page, list, transcript, activity-log, dialog, and flyout scroll surfaces; active/inactive light/dark dock borders; startup, left/right, resize/reclaim, shell restart, available-monitor, DPI, visible and hittable chrome controls after normal/maximized unpin, custom minimize/maximize/restore/close actions, and abrupt-process cleanup without desktop-control fallbacks or live-provider use. |
| Local Library | Validated | Five-stage timeline, playback, transcript preview, stale-result detection, retained-versus-temporary storage, schedule-aware feed backlog/last-known source coverage, always-available existing-feed catch-up entry even while another sequential pipeline is active, durable catch-up from one prior date through current that queues only absent or unfinished days, survives restart/quota/cancellation, uses the authorized account pool one profile at a time, can be promoted to a recurring daily schedule, and rejoins global Resume, guarded retrying whole-feed deletion with media players detached through the directory rename and nonmodal completion feedback, shell-based folder/transcript launching, selector-driven quota-safe Resume/prioritize, safe orphan cleanup, and exact per-day resume/upgrade/review actions. |
| Area Watch | Validated | Profile discovery, queue, coverage-aware ranked leads, selected evidence, clips and exports. |
| Neighborhood subscription delivery | Foundation | Story eligibility and neighborhood/topic tags exist; opt-in delivery is explicitly low priority in [#5](https://github.com/Naelus/broadcastify-cli/issues/5). |
| Cross-platform browser UI | Validated | Windows/Linux desktop and mobile validation; loopback default and explicit trusted-LAN mode; visible About/build identity, existing-feed missing-day catch-up, recurring schedules, month/whole-feed questions, and automatic account-pool status and selection. |
| One-click isolated preview | Implemented | About opens synthetic saved evidence in a separate Windows window or browser preview. Fresh temporary state supports Library, cited review, sample playback and acknowledgement without model jobs, archive requests or production changes. See [preview and release verification](docs/validation/pre-release-review.md). |
| Encrypted local credentials | Validated | One-click Windows Credential Locker UI; browser/server DPAPI or AES-GCM store; named authorized account profiles keep credentials and sessions isolated, and only short non-secret previews return to either UI. |
| First-run/profile verifier | Validated | Real generated-input execution across ASR, speakers, and analysis without archive quota. |
| Linux user service | Validated | Install/start/stop/status/log/restart and data-preserving uninstall. |
| TrueNAS App | Validated | Persistent host-path data, trusted-LAN UI, AMD Vulkan, unprivileged/read-only container boundary, the same named-account/catch-up/schedule controls as the desktop workflow, and a live ten-second System activity surface for coordinated acquisition, model claims, reconciliation, per-account allowances, and schedules. |
| Verified Windows publish | Validated | WinUI resources, namespaced Windows ML helper, normal/private environment isolation. |
| Standalone Windows installer | Validated | Per-user Inno Setup package with self-contained .NET app/helper, embedded Python, FFmpeg, Windows ML and portable inference runtimes; every native/package build requires committed source and the full offline product regression gate before compilation, while a fast executable packaging preflight first validates release metadata, required tools, the current PowerShell parser, and native-version comparison compatibility. The preflight is compatible with both Windows PowerShell 5.1 and PowerShell 7. The package embeds the source commit in ProductVersion and the manifest, removes third-party test trees while preserving runtime testing modules, runs the packaged worker diagnostics entry point from isolated temporary state, rejects PDBs/private state, and must pass a CI-only fresh-install, installed-app E2E, same-version upgrade, data-preserving uninstall, and clean-reinstall lifecycle before upload. Interactive setup discloses default-on login startup, and silent setup requires explicit startup/launch flags. |
| Packaged CUDA runtime manager | Validated | Explicit isolated Python/CUDA install from a fully hashed Windows lock; source/license/size/path disclosure, progress, cancellation, retained cache, safe resume, atomic promotion, app-update reuse, and clean staged-package ASR/Community-1 execution are proven. |
| Packaged OpenVINO add-on | Implemented | Optional SHA-256 pinned Windows x64 wheels, isolated install and offline resume. No Python, engine, CUDA or driver switch. Use Test engine separately to check actual inference. |
| Local report server | Validated | [Opt-in Windows setup](docs/guides/windows-setup.md) for llama.cpp Vulkan/CPU, separate from speech, drivers and model downloads. [Two-day reports, reuse and cited Ask](docs/validation/retained-corpus.md#windows-local-report-server-04126) verified in isolation. Existing server installations take precedence. |
| Additional accelerator work | Foundation | Packaged whisper.cpp Vulkan and release signing remain open; externally configured backends remain available. |

See [Library and Review](docs/features/library-and-review.md),
[Area Watch](docs/features/area-watch.md),
[UI/platform decisions](docs/decisions/ui-and-platforms.md), and the
[documentation index](docs/README.md).

## Evaluated alternatives

| Candidate | State | Decision |
|---|---|---|
| Qwen3 ForcedAligner | Evaluated | Useful possible seek aid; wrong supplied words still receive timestamps, so it cannot validate quotes. |
| Parakeet TDT 0.6B | Evaluated | Fast with token timing but weak on sparse-radio segmentation/critical wording. |
| VibeVoice-ASR 8B | Evaluated | Promising unified speaker/time/text output, but high VRAM and retained hallucination/address/speaker errors prevent promotion. |

The rationale and current measurements are in
[model-stack decisions](docs/decisions/model-stack.md) and
[retained-corpus validation](docs/validation/retained-corpus.md).
