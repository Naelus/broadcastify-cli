# Retained-corpus validation

This page summarizes representative real-radio validations. Exact implementation
history remains available through Git commits, while actionable follow-up is
tracked in [GitHub Issues](https://github.com/Naelus/broadcastify-cli/issues).

## reference feed workflow

Feed `90001` has been exercised through authenticated website acquisition,
continuous combination, transcription, speaker labeling, embeddings, incident
analysis, daily/weekly review, questions, and regional story leads.

Representative retained results include:

- complete July 11–12 acquisition with 97 blocks;
- continuous day audio and timestamped transcript persistence;
- a real July 12 Community-1 full-day run in roughly 25 minutes on RTX 3090;
- exact evidence clips and cross-day Q&A grounded in retained transcript IDs;
- July 15–20 full-day processing and review;
- versioned reanalysis from retained transcripts without another download,
  transcription, or diarization pass; and
- 12 current analyzed days rebuilt under the cited-name policy, producing 389
  incidents, two weekly briefs, and three regional digests with 90 ranked leads.

These counts are validation evidence, not a fixed product fixture or an estimate
of future feed activity.

## Example County dense-traffic recovery

Feed `90002` July 20 retained 1,829 transcript segments. Its original two-hour
analysis window tokenized to 66,558 tokens and was rejected by the 32,768-token
llama.cpp context. Payload-bounded windowing covered the same corpus in four
requests whose largest measured prompt was 24,113 tokens. Recovery reused the
existing audio, transcript, and Community-1 diarization, completed in 117.5
seconds, retained 13 supported incidents, and indexed 41 new passages without a
new Broadcastify request.

## CUDA reference

The Windows RTX 3090 profile runs faster-whisper and Community-1 on CUDA plus
quantized llama.cpp analysis. The joined profile verifier has completed all
three generated-input stages, and retained full-day processing has been
exercised separately.

## AMD Vulkan and TrueNAS

The exact application path has completed whisper.cpp Vulkan ASR, sherpa-onnx CPU
speaker preview, and llama.cpp Vulkan analysis on Radeon 890M hardware. A joined
preview profile completed in about nine seconds on the retained short fixture.

The portable speaker preview processed a 23.9-hour feed day in 1,951.971 seconds
(44.05× real time), returned 3,893 turns, covered 91.05% of Community-1 reference
speech and 93.23% of timestamped word midpoints, and duplicated no boundary
ownership. Community-1 is model output rather than human ground truth, so those
figures are not DER.

The same Web workflow and Vulkan/CPU/Vulkan stages run as a persistent TrueNAS
App on the trusted LAN with host-path persistence and the AMD render device.

## CPU, OpenVINO, and Windows ML

- A bounded all-CPU Linux Web job completed the full retained workflow in
  21.282 seconds for a 30-second fixture. Full-day all-CPU ASR/LLM timing remains
  open.
- OpenVINO completed real decodes and a protected Web workflow while recording
  honest CPU fallback when an exposed accelerator rejected the model.
- Windows ML completes real CPU Whisper decode through the packaged helper.
  Multilingual Base captured the retained low-SNR core dispatch where Tiny did
  not. Current DML/TensorRT acceleration remains gated.

## Qwen and unified-model evaluation

Qwen3-ASR preserved the core event across the retained clip set near 0.08 RTF
and processed five minutes in 7.128 seconds on AMD/Linux, but critical-word drift
and missing token timing keep it opt-in.

The [full-day speech study](speech-placement.md) covers sparse, mixed and
busy recordings, evidence retention, critical-phrase disagreements and
noise controls on the two packaged runtimes. It separates speech timing
from incident-model quality and human speaker scoring.

VibeVoice-ASR directly emitted speaker/timestamp/content records and preserved
several retained events, but used roughly 16 GiB GPU memory and also changed an
address, omitted a disposition, merged speakers, and hallucinated short noise.
It remains a research candidate.

## Storage recovery drill (0.4.124)

The installed Windows runtime restored one older timeline (v2) and one
content-based timeline (v3) from primary NAS storage into isolated scratch.
Only the original timeline and a temporary index row with the saved hashes
and redirected local paths were provided. The combined MP3, transcript JSON
and rendered text for both days matched the intact live files byte-for-byte
by SHA-256 (six files, 199,065,311 bytes). A second request refused to
replace the recovered files; their file IDs and write times were unchanged.

In a separate drill, one source block was omitted from each temporary set
of 7 and 48 originals. Recovery exported only the missing blocks into the
review area. Both hashes matched the live originals. Repeating the request
reused the exact exports and left the holes in the test folders untouched.
No provider request, deletion from the working library or index rebuild
was needed. This verifies selected-file recovery with a surviving index
and timeline, **not** restoration after a total loss of both. See the
[recovery rules](../reference/storage-and-resume.md#archive-care).

### Rebuilding an empty index (0.4.125)

The installed Windows runtime fetched the combined audio, manifest, JSON
and text from NAS storage for two archived days, one per timeline version
(eight files, 199,082,050 bytes). All file hashes matched the Windows
originals. The portable analysis records came from a read-only export on
Windows. Their SHA-256 digests matched the NAS acknowledgments for the
latest published revisions. This **did not** read the NAS copy of the
analysis records directly or simulate loss of both machines.

In a blank, isolated database the import recovered both briefs, 38 reports
with their citations, 139 passages, 14 analysis checkpoints and 139
embeddings. Search returned matching text on each day. Passage text and
times, report content and notable incident references matched the originals
after local ID changes. Replaying the saved records did not duplicate
days or reports. An intentionally mismatched recording digest was rejected
and both earlier revisions still verified. SQLite integrity and foreign-key
checks passed. No model inference or provider request was needed.

### Portable analysis exports

At a separate consistency checkpoint, fresh read-only exports on the
Windows master matched **428/428** digests acknowledged by the paired
primary store. Those revisions included 19,219 reports, 5,366 window
checkpoints and 80,921 passage vectors. Sixty older days predated
publication receipts. They passed a separate verification of the files,
briefs and citations on primary storage; they are not counted as receipts.
All four result files also matched for each of six recent days after
both schedules ran. Receipts prove what the primary accepted at the
time, not that an offline backup will survive later damage.

### Direct primary-storage check (0.4.128)

The paired indexes matched by content across 488 indexed days: 1,160,515
timed transcript segments with speaker labels, 89,004 passages and as many
embedding vectors, 21,209 incident records, 488 daily summaries and 6,290
current analysis checkpoints. The comparison used incident fingerprints
for summary references, not machine-specific SQLite IDs. It excludes
local settings, superseded checkpoints and question history.

Each host then hashed its own files in read-only batches. All 25,035
files (158.49 GiB per host) matched by archive key, name, size and SHA-256:
23,083 original blocks and 488 each of combined MP3s, timeline manifests,
transcript JSON and rendered text. Recording and JSON digests also matched
the local indexes. The scope was the 488 indexed days, not unrelated files
or obsolete revisions. Current originals may precede the next scheduled
analysis, and unavailable source dates aren't indexed days.

With primary storage mounted read-only and networking disabled, the NAS
image rebuilt a blank index from two retained recordings, manifests,
transcripts and **NAS-resident** analysis records. Together the v2 and v3
cases recovered 30 incidents, 147 passages, 147 embeddings and 14 checkpoints.
Replaying the imports preserved the results. SQLite integrity and
foreign-key checks passed. This exercises the local restore path, not
disaster recovery after loss of the storage pool.

### Day export cost

The prior export joined all passage embeddings to find one day's vectors.
Starting from that day's passages keeps the lookup local. On a 161-vector
day the Windows query went from 74.18 to 0.66 ms and the NAS query from
61.13 to 0.57 ms. Both went from roughly 624,500 to 4,800 SQLite operations
(sampled every 100 operations). These are read-only query measurements,
not whole-sync timings.

Keeping the prior embedding key order preserved every acknowledged digest.
Re-exporting the 428 published revisions and checking their hashes took
2.05 s on Windows. A separate comparison of **all 488** fresh exports
against the actual, hash-verified NAS records found an exact version for
each day, including the 60 without receipts. Multiple versions can refer
to the same audio and transcript; older records were preserved.

## Windows local report server (0.4.126)

The Windows x64 package pins the [upstream Vulkan build](https://github.com/ggml-org/llama.cpp/releases/tag/b9982).
The 32,938,852-byte source ZIP is optional. Only 23 native files
(88,681,824 bytes) are selected; their hashes also matched the reference
installation. Explicit paths and discovered servers are preferred.
The fallback was tested separately, with system discovery isolated to
a temporary profile, a new loopback port and the existing local Gemma
weights. No private transcript or archive allowance was used.

The installed worker's provider check found the isolated binary. Its model
test produced a valid structured response in 6.3 seconds. Separate local runs
answered a one-word classification prompt correctly on both Vulkan (5.61 s)
and four CPU threads (6.62 s) with fresh server startup and cached weights.
The discrete GPU memory reading rose by 7,606 MiB in the Vulkan run. These
single startup observations are not estimates of full-day throughput,
power savings or report quality.

In a separate installed-package test, two synthetic transcripts and their
timelines were imported into a blank, in-memory database. Local Gemma
produced two cited incidents. Opening both days again required **zero**
additional generation calls. A range question returned the two distinct
events, with a citation for each and both times matching the source
timelines to the second. Startup through the answer took 20.11 seconds.
This covers the single-machine analysis and lexical retrieval paths with
short inputs, not transcription, remote delivery or semantic retrieval.

## UI and service validation

The native Windows shell has been exercised at its 1240×900 reference size.
The full browser experience has passed desktop and 390×844 mobile navigation,
media, accessibility, and no-overflow checks on Linux. The per-user Linux service
and TrueNAS App have passed start, health, restart, graceful-stop, and
data-preserving update/uninstall boundaries.

Real macOS/Metal workflow validation has not been performed and is not a current
priority.
