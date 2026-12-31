# Shared master jobs

The NAS **Master jobs** page and Windows Library **Jobs** button read the same
Windows-owned queue. Each row includes its stable ID, feed and dates, requested
work, state, saved-stage counts, current worker step, and last report. Saved
schedules are separate from actual running or queued jobs. A current-step
counter describes that stage; it is not an estimate for the whole workflow.

The persistent Library status and NAS workflow view show a separate full
catch-up estimate across retained work. Job rows may also show an estimate for
that job's requested scope; queued jobs include known work ahead of them. Both
use a finish-time range based on recent successful local stage measurements
for the active machine and profile. New profiles show a learning state until
there is enough local timing data, and estimates based on provisional input
sizes are labeled. Source publication and quota availability cannot be
predicted, so those waits are shown without a confident finish time. Pause,
failure, data older than two minutes, or master disconnection also suppress
finish times. These estimates are advisory and do not change completion checks.

The visible web page requests a queue summary every 30 seconds, not the
full list of recordings, profiles and schedules. Its counts and the ETA
share display-only checks for unchanged, finished days. Recent and unfinished
days are always checked. Opening the Library, inspecting a day and deciding
what to download or resume are separate from these estimates. With an older
Windows host, the same request can still return a full library. A failed
refresh reports missing status instead of treating local copies as complete.

## Submit and control work

Windows starts one worker per signed-in account. Closing the window releases
playback and foreground operations but leaves the worker, its schedule and
the shared queue running. Reopen to see Jobs. **Settings → Setup → Pause
schedules** suspends recurring dispatch (including across restarts), not
explicit jobs. Use the job controls to pause individual workflows. **Quit app
and worker** stops both until the next launch. With sharing off, the queue is
loopback-only. The maintenance script requests a clean exit even without a
visible window. It refuses an upgrade if the worker cannot be stopped.

On a matching follower release, the Master jobs form can queue a dated
catch-up while Windows is offline. Only the feed, dates, mode and delivery
identity are persisted for that destination. Delivery uses the saved Windows
profile. Retries use the same ID, including after an acknowledgment is lost.
Withdrawing a local retry cannot cancel work already accepted on Windows.
The follower never starts its own scheduler. Interactive questions still
require a live connection.

Choose the followed feed, today or an explicit date range, and full workflow or
downloads only. Submission uses that feed's saved Windows processing profile.
The NAS can select several feeds; each receives its own job ID. New work queues
behind active model work, and closing the browser does not interrupt it.

- **Pause** checkpoints/stops the selected job and preserves completed files.
  Automatic guarded acquisition may continue while model jobs are paused.
- **Resume unfinished work** reuses the same identity and saved checkpoints.
  It also retries failed or canceled work.
- **Cancel** stops that job and its owned worker descendants. It does not delete
  retained evidence or disable an independent recurring schedule.
- **Run next** moves a queued job ahead of the other queued jobs. It does not
  interrupt the active job.

Acquisition remains sequential under the existing global lease and persistent
rolling account limits. Cached and LAN sources are tried even when provider
allowance is exhausted. Automatic account policy permits sequential handoff;
an explicit account policy remains explicit across recovery. Third-and-later
accounts retain the configured allowance for recent days.

## Completion and recovery

Windows and the web scheduler share one completion policy for quota waits,
deferred processing and finished ranges. A speaker-only pickup always hands
coverage back to the schedule. A queue entry or successful probe is not a
storage receipt.

For new reports the analyzer checks the spoken place (including numbers
and cross streets) against contiguous cited text and withholds unsupported
locations and outcomes. Clearly different cited dispatches cannot supply
each other's time or address. This is a conservative text check, not proof
of an event. Keep the recording as the reference. Existing reports and
checkpoints are not invalidated.

An app-owned local model learns generation speed separately per host and
profile. With enough fast samples, a stalled incident or daily-summary
request can reload the model once and retry only the unfinished request.
A valid slow response is kept; any reload waits for the next request.
Diagnostics report output rate and available NVIDIA memory where known,
not prompts. External servers are never restarted.

The master owns acquisition, local processing, analysis and indexing. It checks
the saved artifacts for the stages requested by the job before claiming
completion; a worker's successful exit alone is insufficient. Downloads-only
completion does not mean the audio has been analyzed.

Source freshness is evaluated for the submitted scope. A source check made
since submission satisfies that job even if model work lasts beyond the
periodic refresh interval. Later source publication belongs to another catch-up
or the recurring schedule. Confirmed unavailable days and recently empty days
awaiting publication are shown separately and are not counted as analyzed.
Quota waits retain the job and resume when eligible allowance or newly retained
source proof resolves the missing work. Newly available local processing does
not wait for provider allowance. Older native quota-wait records reconcile
against saved completion from later runs without launching another worker.
Native account handoffs and quota retries of the same saved request reuse its
original identity rather than accumulating duplicate unfinished jobs.

The existing pipeline journal stores job requests and records without embedded
credentials. Master restart resumes queued/interrupted work from retained
checkpoints. Interrupted manual native jobs transfer to the master queue;
interrupted recurring attempts return only to their original schedule. Explicit
pauses survive restart. Recent completed/failed/canceled history is bounded in
the list. Initial native registration must succeed before model work starts,
so an unavailable companion cannot silently create competing unobserved work.

## Review from a follower

NAS day details, cited incidents, transcript search and audio playback read
saved master results through the authenticated LAN channel. Completed Windows
analysis therefore appears complete on NAS before its local copy finishes.
The Library list and day detail show NAS storage separately from Windows
progress. A day with no published audio has no transcript to copy. New
blocks can leave an earlier transcript searchable on the NAS while Windows
waits to update it. Neither state indicates an active transfer. The storage
figures count local files only, even when playing saved results from Windows.
Use the storage check for verification of the exact revision.
Opening or refreshing review does not launch analysis. If Windows is offline,
the UI reports the lost connection and treats displayed job data as stale.

## Verification

The paired-server offline workflow exercises submission, shared identities,
reconnect, pause/resume, saved profiles, missing-index continuation and matching
finished evidence from an empty follower, including byte-range playback and
path containment. A separate durable-workflow check covers exhausted quota,
source proof supplied by another acquisition, and explicit pause across
restart. Owned-process shutdown is checked with a real child/grandchild and a
retained checkpoint. These checks use temporary data and no provider requests
or live models. Native build/UI and installed two-machine verification remain
release gates; offline success does not establish real-world processing speed.

### Installed queue refresh check (0.4.128)

On a retained 490-row library, the previous Windows endpoint returned
432,439 bytes in 3.42 s for a status request. The new endpoint returned
1,201 bytes (99.7% smaller). The first scan after restart still took
3.48 s. Two subsequent reads took 0.34 and 0.33 s. All workflow fields
except the observation time matched the full response. These are local
HTTP measurements, not timings for opening the Library or processing audio.

An isolated follower from the installed package, with an empty library
and no scheduler, returned the same counts in 0.41 and 0.44 s. It reported
unavailable status on disconnect and recovered the Windows counts on
reconnect. A separate check of the page's refresh functions reproduced
the old count reverting on a Jobs update and verified that a late poll
could no longer overwrite a newer Library view. An older 0.4.124 follower
still returned matching 30-day reports through the new master, but needs
an update to request the smaller responses.

After upgrading the paired web and speaker services together, the live
web client served the released polling script. Two workflow responses
were 1,153 bytes each and took 0.45 and 0.42 s through the follower.
Only the observation time differed from Windows. Both 30-day activity
queries matched the master, including times and citations. Two older
unavailable rows and two current refreshes were distinct from missing
replicas. The follower remained primary storage, not a second scheduler.
