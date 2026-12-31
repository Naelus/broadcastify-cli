# Storage and resumability

## Archive care

Open **System activity → Archive care → Check library** on the machine holding
the files. The 7/30/90-day choice estimates original block bytes outside the
selected window, excluding incomplete or unknown inventories. This choice
is remembered on this device; it is a
projection, not a cleanup policy or a promise that those bytes can be removed.
A publication receipt proves a specific revision of the combined recording,
transcript and analysis. It does not prove that all original blocks are backed up.

- **Check audio joins** compares the old clock cuts with exact overlaps in the
  source MP3 frames. Estimates count audio, including silence, not lost words.
  Ambiguous matches are reported separately. **Check all older joins** reads
  historical originals on this host only, sorts by total absolute difference
  and can be stopped. It skips today and the prior two days. Neither check
  runs during ordinary synchronization or fetches from the provider.
- On Windows, **Compare originals with NAS** verifies the selected day's block
  hashes against the configured primary. Extra, missing or differing blocks
  and an absent completion proof are distinct outcomes. **Get missing originals
  from NAS** requires a matching, complete remote inventory and matching
  retained blocks. It retrieves only missing files, verifying each transfer.
- **Verify originals outside window** checks all older days beyond the
  selected 7, 30 or 90 days. Each machine reads its own original blocks
  again, even if size and modification time have not changed. Only metadata
  and hashes cross the paired connection. The check is sequential and
  stoppable. Matching names, sizes and SHA-256 digests alone are not counted
  as recoverable: the NAS also needs a completion proof for the exact set.
  Review days with missing or different files and days without that proof
  first. Updating both hosts is required for fresh verification. This is a
  point-in-time comparison, not a new backup, a reason to delete the only
  other copy, or a check of the contents of the original provider listing.
- **Verify NAS backups** checks older days one at a time on the paired primary.
  The NAS checks its audio and transcript digests, summary, incidents and
  citations against the Windows master. It can save a missing portable analysis
  record, never replace a conflicting one. Only an actual publication can get
  a receipt. A verified older day with no publication is still recoverable.
  Stop at any point; rerunning rechecks the files without duplicating records.
  Three consecutive rejections stop the check. Recent days use ordinary sync.
- **Restore missing library files** appears for a still-indexed, older Windows
  day with a retained timeline and missing combined MP3, JSON or text. The NAS
  recording, transcript and timeline must match the saved revision, and every
  surviving local file must agree. Only verified, absent files are added, never
  replaced. If interrupted, recheck and resume. A missing timeline, different
  local edits, or a missing database entry requires manual review.
- **Build corrected preview** writes a separate recording and timing manifest
  for an older day with a proven timing difference. The app decodes the entire
  result and distinguishes a known warning reproduced in a source block.
  A clean decode does not resolve uncertain joins. On Windows choose a change
  and play **Original** or **Preview** to compare up to 24 seconds around the
  first differing audio. Each side uses its own timeline. Times are approximate;
  listen before relying on a correction. The NAS page lists the largest changes
  by their positions in the original recording.

Previews and original-block recovery copies are kept at
`<library>/.archive-review/` with a local
`review.json` record. Repeated requests reuse unchanged verified exports.
Changed or conflicting copies are left for review. If an export is interrupted,
review any staging directory there before removing it. Nothing here replaces
live recordings, adjusts transcript times, runs models, or purges data.

## Default locations

Repository/development defaults:

- archive library: `archives/`
- analysis database: `archives/broadcastify-analysis.sqlite3`
- session cookies: ignored `cookies.json`
- repository environment: ignored `.env`

Native Windows state:

- settings: `%LOCALAPPDATA%\Broadcastify Desktop\settings.json`
- activity log: `%LOCALAPPDATA%\Broadcastify Desktop\activity.log`
- exception log: `%LOCALAPPDATA%\Broadcastify Desktop\crash.log`
- archive request ledger: `%LOCALAPPDATA%\Broadcastify Desktop\archive-quota.sqlite3`
- installed default library: `%LOCALAPPDATA%\Broadcastify Desktop\archives`
- managed model root: `%LOCALAPPDATA%\Broadcastify Desktop\models`
- managed accelerator profiles, partials, and wheel cache:
  `%LOCALAPPDATA%\Broadcastify Desktop\managed-runtimes`
- program runtime: `%LOCALAPPDATA%\Programs\Broadcastify Desktop`

The program runtime is replaceable and is removed by uninstall. The data
directory is explicitly retained. New settings persist the selected library as
an absolute path. The installed app can reconnect an older source build's
relative `archives` setting to a valid prior library recorded in the local
activity history; it does not copy or delete that library.

Native secrets are separate from these files. Windows Credential Locker stores
the Broadcastify password, Hugging Face token, and any explicitly remembered
analysis key for the current account.

The native activity pane intentionally keeps only a bounded recent window. Worker
output is read away from the UI thread and bursts are applied in one UI refresh,
so a multi-day cached-file scan cannot starve window input or backpressure the
worker progress stream. Every message is still appended to `activity.log`, with
the previous file retained as `activity.previous.log` when the current log
reaches 5 MiB.

Long-running acquisition/processing uses a background pipeline rather than a
window-wide busy state. Read-only SQLite consumers and unrelated-feed deletion
can continue through WAL mode with a 30-second busy timeout. Same-feed playback
and file mutation are held while that feed is being refreshed so Windows media
handles cannot prevent atomic replacement or deletion. Local model-backed
analysis is serialized separately from download/ASR work, allowing archive chat
to run during those stages without loading a second competing Gemma server.

Linux service defaults:

- data/working directory: `~/.local/share/radio-archive`
- configuration: `~/.config/radio-archive`
- archive request ledger: `.broadcastify-archive-quota.sqlite3` in the service
  working directory unless `BROADCASTIFY_QUOTA_LEDGER` selects another durable
  installation-local path

The Linux and TrueNAS layouts are configurable so an existing library can be
adopted without moving it.

## Feed-day layout

```text
archives/
  5318/
    20260713/
      .broadcastify-archive-index.json
      .broadcastify-archive-complete.json
      202607130000-…-5318.mp3
      combined_5318_20260713.mp3
      combined_5318_20260713.manifest.json
      evidence-clips/
        5318_2026-07-13_I42.mp3
      transcripts/
        combined_5318_20260713.json
        combined_5318_20260713.txt
      .broadcastify-derived/
        <processing-fingerprint>/
          <audio-sha256>/
            combined_5318_20260713.mp3
            combined_5318_20260713.manifest.json
            transcripts/
              combined_5318_20260713.json
              combined_5318_20260713.txt
```

Text transcript entries look like:

```text
[00:03:21.420] SPEAKER_01: Unit 12, copy that.
```

Speaker values are anonymous acoustic clusters, not identified people or radio
units.

## SQLite contents

The persistent database stores:

- feed catalog and feed-days;
- timestamped transcript segments and FTS index;
- passages and embeddings;
- incidents and exact evidence references;
- daily and weekly summaries;
- question history;
- area profiles, acquisition queues, story digests, and per-feed schedules;
- one explicit saved Library catch-up intent per feed, including its start date,
  last evaluated end date, and whether the effective end follows today; and
- model-window checkpoints and prompt/source identities.

SQLite is derived from retained transcripts/audio but is worth backing up with
the archive tree because it also contains review and queue state.

The archive request ledger is separate from the evidence database. Back it up
with the installation state and never delete or clone it to obtain more request
capacity. Each installation mints its own stable ledger identity; ledgers are
not synchronized over LAN.

## Stage identities

Each expensive stage has an independent cache contract:

- archive blocks: one exact provider archive ID per retained timeline
  filename/size, deterministic alternate names for repeated provider
  filenames, and bounded feed-timezone/source-time migration for older
  unindexed files;
- feed-day completion: an atomic exact-ID snapshot written only after the full
  authenticated listing or a hash-verified LAN completion manifest is present;
  every referenced local block is revalidated before offline reuse;
- combined audio: exact ordered source list, modification times, and timeline
  manifest;
- ASR: audio/model/engine/backend plus rendered-text integrity;
- diarization: audio signature, model/runtime/quality/chunk policy;
- embeddings: model and passage identity;
- incidents: transcript SHA, model, prompt version, and window fingerprint;
- summaries/area digests: current incident versions and source fingerprint.

A later stage cannot make an earlier stale stage look complete.

The desktop checks the local completion proofs at each scheduled claim. Today
and the two preceding days use rolling LAN receipts and 30-minute listing
checks. Even an empty, authenticated listing counts while fresh. Missing,
changed-size, or ambiguous blocks still require acquisition. A pending speaker
job is a processing wait, not evidence that an account exhausted its quota.

New or changed source sets use the [content-based combiner](../features/audio-processing.md).
An unchanged v2 recording stays on its original timeline: installing an update
does not rewrite historical audio or queue a library-wide transcription pass.
An existing v2 recording is not evidence that an earlier clock-based cut was
correct. Retain the original blocks for any later repair.

The direct path verifies every source against the assembled MP3. For normalized
recordings a growing day can reuse a verified previously encoded prefix: the
worker checks source and recording hashes, aligns the tail and verifies the
output packets. If this cannot be proved it normalizes from the original blocks.
Word and speaker checkpoints cannot cross timeline versions or switch between
original and normalized audio. Unchanged inputs within the same layout can
resume from a verified prefix.

Analysis promotes matching evidence windows across revisions. Only an
interruption of the **same revision** triggers preemptive subdivision on
resume. An overlong incident response splits the evidence rather than
regenerating larger answers from token zero; a truncated brief falls back to
the saved incidents. Interactive Ask limits are unchanged.

Retained-job cache checks use only processing settings and file identities;
they do not load ASR or speaker models. After acquisition and combination, the
first genuinely stale day loads the selected models. Further stale days in
that pass share those models, subject to the scheduled processing-day limit.
An entirely current pass therefore does not allocate inference models, and a
missing optional model runtime cannot prevent reuse of valid saved results.

After CUDA speaker inference, unused PyTorch allocator workspace is released
before ASR. This matters because CUDA Whisper uses a separate allocator;
keeping idle speaker workspace can crowd out Whisper or other GPU work.
Live model tensors and retained speaker results remain valid.

## Interruption behavior

- Downloads use partial files and publish only completed MP3s.
- Combined audio is written to a sibling partial and atomically replaces the
  prior recording only after validation.
- Transcript JSON/TXT and manifests use atomic replacement.
- Windows ML transcription atomically checkpoints each completed audio chunk;
  cancellation or an app update reuses the verified prefix and cleans the
  checkpoint only after final transcript-cache commit.
- Portable diarization checkpoints every completed chunk and retains the
  checkpoint until final-cache commit.
- Community-1 reports its lossless retry input and float32 mapped waveform as
  temporary-working storage rather than retained archive size. A completed
  retry input survives an interruption, then is removed after an exact final
  diarization cache exists.
- Incident analysis checkpoints every completed model window.
- Feed schedules store last-run, next-safe quota, and optional historical
  catch-up state plus its one-time/recurring choice. One-time catch-up clears
  only after the whole range is present; recurring catch-up preserves the same
  start for the next daily through-current check. An authorized automatic pool
  checkpoints acquisition separately from local model stages, so an exhausted
  profile can hand off before combination or transcription and either node can
  resume both phases from retained artifacts. Scheduled local processing is
  limited to one model/day per pass; later retained days remain pending and the
  next pass rechecks all account ledgers before resuming inference. Manual jobs
  remain unbounded. A startup recovery defers any schedule left running for one
  collision-avoidance minute and resumes from retained work. Windows login
  startup runs this recovery before claiming scheduled work. A checkpointed
  Windows app close is also deferred and keeps the current due date eligible;
  only the explicit in-app Cancel action finalizes that date. Other worker
  interruptions also defer retained work, even while the app remains open;
  the activity log distinguishes those retries from explicit user stops. While every
  authorized profile is quota-paused, the schedule remains eligible for a
  five-minute retained-work pass; the ledger blocks provider traffic while LAN
  copies and local model work continue.
- Explicit Library catch-ups are stored independently of the recent-day schedule
  lookback. New catch-ups retain one start date and recompute their effective end
  as today on every Library/Resume load while work remains. They synthesize
  absent calendar days, include partially processed retained days, and omit
  complete days. They survive cancellation, quota pauses, app/machine restarts,
  and upgrades, participate in the normal global Resume plan, and self-clear
  only after every day through current is locally complete.
- A LAN-enabled job reconciles the current requested date immediately before
  deciding whether that date needs a provider fallback. A multi-day backlog
  therefore progresses as LAN reuse, acquisition decision, then the next day;
  it does not sweep or copy every later peer-retained date before the first
  missing day can download. It pulls every hash-verified source block needed
  for the date being considered. Active peer-owned acquisition/model days are
  recorded as incomplete rather than waited on or duplicated; daily schedules
  retry them, and expired or failed renewable claims become eligible again. If
  a different local model/audio result already owns the conventional filenames,
  the complete peer set is preserved under
  `.broadcastify-derived/<processing-fingerprint>/<audio-sha256>/` rather than
  overwritten or rejected; it remains hash-bound, reusable, automatically
  discoverable on later feed passes, and shareable onward to another node.
- The Windows master does not background-pull follower journals. It remains
  independent and checks a follower only for the selected feed/day when the
  user enables LAN source reuse. Optional follower browser hosts may run a
  bounded LAN-only delta pull so they can receive completed Windows-authored
  results; that pass never admits a provider request. Non-secret transfer
  status remains available on the trusted-LAN info surface.
- Native settings are atomically written; activity/crash logs append.
- A paired **primary NAS archive** is opt-in. Windows owns scheduling, quota,
  transcription and analysis. It retains a local working copy and gives the
  configured private URL priority for source recovery. The NAS pulls only
  changed days, verifies the files, retains displaced generations under
  `.storage-versions`, and publishes the accepted recording and transcript.
  For a growing combined MP3 larger than 256 KiB, the receiving host seeds
  a private inode from the previous recording (Linux filesystem clone where
  supported, otherwise a local copy). It requests the first 64 KiB and the
  changed tail including a 64 KiB seam. If the full reconstructed digest
  differs it fetches the complete artifact once. Only an exact match may
  be published. Existing generations are not migrated, patched or purged.
  Completed day analysis follows by content hash. A failed copy stays in the
  journal; an enabled setting alone is not a storage receipt. A matching NAS
  version acknowledges a publication only after verifying the audio,
  transcript and portable analysis revision and committing the import.
  Windows shows receipts for the latest published revisions in System.
  A correction invalidates its previous receipt. Pre-upgrade copies without
  receipts are unconfirmed, not missing. No automatic
  cache eviction is supported. Do not put an active SQLite database on SMB.
- Growing recordings reuse timed words and turns only across a verified
  prefix of the same source bytes, timeline and model settings. A quiet seam
  and context overlap protect the join; speaker IDs in separate inference
  windows are local labels, not evidence of shared identity. A legacy day
  needs one successful refresh to establish the prefix proof.
- Scheduled Community-1 jobs (two to eight speakers) may offer a clip of
  up to three hours to one isolated NAS CPU worker. One more clip can wait
  in arrival order if both total at most four hours and fifteen minutes,
  including overlap. This covers two regular refreshes without starting a
  second model. Downloads do not wait for either result. Extra work, a stale
  heartbeat, an invalid result, or a wait past 75 minutes falls back to
  Windows. A retry cannot reset a running clip's deadline.
- Windows verifies the recording, model profile and time range before using
  NAS speaker turns. It loads the local speaker model only if needed on that
  path. Windows still transcribes, analyzes and handles manual jobs. Keep
  the desktop scheduler running. The NAS never supplies replacement words.
- For new batched faster-whisper Turbo work with Community-1, Windows checks
  for 5–9 second speaker turns that have no timed speech even with 0.75 s of
  padding on each side. It retries up to 64 non-overlapping clips, newest
  first, removing only the clip's average offset and retaining voice detection.
  At least half the turn must register as speech. At least two timed words
  must land inside it. Padding provides context, not additional evidence.
  This also applies when merging staged words with returned NAS labels.
  For the same profile, exact decoder loops (cycle length up to 24 tokens,
  at least 12 tokens total, four cycles and eight tokens per second) are excluded from new timed
  speech. A loop lasting up to nine seconds can use the same replay budget
  if it has room for padding and no overlapping good words. Silent, repeated
  or failed retries do not restore the loop. The recording stays intact.
  See `asr_metadata.rapid_word_loops_removed` and `asr_metadata.gap_recovery`
  for removal and retry counts. Existing transcripts and verified prefixes
  are not rescanned. No extra download, new model or history migration is needed.
- A managed CUDA install retains its checksum-verified download cache and
  partial environment after cancellation; an exclusive lock prevents two app
  processes from mutating it, and only a verified profile is atomically
  promoted for selection.

An application or machine interruption may leave a partial/checkpoint, but it
must not overwrite the last known-good final artifact.

Refreshing the Local Library removes only host-token/PID-owned work artifacts
whose originating local worker no longer exists: a combined-output partial, an
incomplete speaker-preparation partial, or a raw speaker waveform. A worker on
another host sharing the same NAS path is never judged by a local PID.
Ownership-free partials from older releases remain visible as temporary storage
because a read-oriented refresh cannot prove them abandoned. Active or
unqueryable worker scratch files and reusable completed preparations are kept.
The Library also stops showing a transcript as current when the combined
recording has a newer modification identity. This pipeline state does not revoke
the committed database transcript: chat and transcript search keep using it with
an update warning until the new transcript is imported. A transcript import
atomically replaces that day's indexed passages and derived analysis; Q&A audit
records retain their cited text and transcript revision. Playback/export remains
blocked when audio no longer matches those citations.

## Moving and backing up a library

Back up the complete archive root and SQLite database together. Stop active
processing or copy from a filesystem snapshot so the pair is consistent.
Evidence paths are rebased against the configured archive root when a library
moves between Windows, Linux, and TrueNAS; paths outside that root are not
served by the Web UI.

Do not delete raw archive blocks after combination unless you intentionally give
up exact cache reconstruction and LAN sharing. The normal application preserves
them.
