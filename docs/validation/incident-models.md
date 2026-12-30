# Incident extraction: Gemma 4 vs Qwen4

## 0.4.118 decision: retain Gemma; use local counts for totals

The faster alternatives found more mentions but also linked unrelated
activity. A small comparison on an RTX 3090 used the same seven short
excerpts, 224 transcript segments, app schema, validation, critical-phrase
fallback and deduplication. Models ran locally, one at a time. No live
requests, archive writes or model changes were needed.

| Runtime and model | Extraction s | GPU Wh | Reports | Single-activity anchors / 30 | Cross-anchor reports |
|---|---:|---:|---:|---:|---:|
| llama.cpp Vulkan, Gemma 4 12B | 51.92 | 4.87 | 14 | 13 | 0 |
| Strata, Qwen4 35B A3B | 22.84 | 2.15 | 19 | 17 | 2 |
| Strata, Qwen4 SC117 | 18.46 | 1.75 | 21 | 18 | 2 |
| Strata, Qwen4 Unbound | 23.61 | 2.25 | 26 | 22 | 2 |
| Strata, NemoChonk Nano Compact | 31.93 | 2.46 | 10 | 9 | 1 |

An anchor is a marked line or group of lines for one activity. Count it
once if a report cites it without also citing another marked activity.
Cross-anchor citations flag possible conflation, not necessarily errors.
This is **not** report accuracy: a single-anchor summary can still invent a
detail. Audio spot checks and review of the text found unsupported identity
inferences even with the incumbent. New reports check explicit name claims
against their cited context.

On a separate scripted set the three Qwen variants returned 12/12 calls,
the other two models 11/12; all left two chatter controls empty. In a
month-range Ask check, Gemma, stock Qwen and Nano all supplied the correct
total and dated examples. All three also had answers withheld by the citation
gate. The servers fit different numbers of examples, so these are not matched
Ask timings. Use **Report counts** to compare all extracted categories directly.

These are single passes, not a new full-day evaluation. Timings exclude model
startup and speech processing. GPU readings include other board activity, not
wall power. Strata 0.2.45 ran with reasoning disabled and a reserved memory
margin; its lower-bit Qwen build is not the CUDA configuration below. Nano
left roughly 6 GiB of available system memory in the extraction run. The
earlier larger, strictly graded comparison remains relevant to saved reports.

### Follow-up: full-size windows and actual client recovery

Ten more two-hour windows from distinct retained days covered 1,306
segments (17–393 per window). These were selected for a range of sizes
and activity, not to estimate a population error rate. Marked 47 activity
anchors before looking at the new reports. One reviewer pooled and shuffled
the output, hid model names and checked the visible claims against their
cited lines. Personal details were masked, some text was shortened and
unclear cases were kept separate. This screens for errors like turning a
vehicle description into a police stop; it does **not** verify identities,
locations, every word or incident truth. It is not the strict scoring below.

| Model | Supported / unsupported / unclear | Anchors with a supported single-activity report | Seconds | GPU Wh |
|---|---:|---:|---:|---:|
| Gemma 4 12B | 35 / 4 / 2 | 21 | 339.49 | 33.09 |
| Qwen4 stock | 55 / 19 / 9 | 27 | 84.39 | 7.99 |
| Qwen4 SC117 | 54 / 17 / 20 | 24 | 87.88 | 8.36 |
| Qwen4 Unbound | 49 / 27 / 22 | 24 | 96.32 | 9.19 |
| NemoChonk Nano Compact | 34 / 8 / 10 | 23 | 192.16 | 15.78 |

These are diagnostic extraction totals, **not** final release speedups.
Six of 40 compatible-client cases originally failed with HTTP 502. A
targeted replay confirmed the local server wrapped an output-length failure
as a gateway error. The table combines the successful first attempts with
the six completed replacement runs after adjusting local output limits and
recovery. It excludes the failed runs and startup, includes retries inside
completed runs, and precedes the additional stop and robbery checks. Even
before considering dense windows, Gemma had 2 clear errors in 28 reports
on the eight common first-pass windows, versus 8 in 56 for SC117.

Qwen found more leads, but also introduced more unsupported claims.
Prefer the lower error burden for saved reports. No blanket reanalysis:
changing the language model cannot recover speech missing from the input.

### Follow-up: citation scope and dated briefs

Some model outputs cited almost an entire window for one activity. In a
read-only check, all 243 reports with more than 50 citations already had
that many in the model checkpoint, before deduplication. Of those, 233
spanned at least 30 minutes. Shorter citations are not proof of accuracy:
the new 12-line limit bounds the amount of unrelated traffic a model can
attach to a new report. It is not a reason to discard older reports.

On four deliberately busy windows (393–508 lines), three original Gemma
requests hit the length limit, one twice. Replaying the same inputs with
early subdivision and the new checks gave the following results:

| Local extraction | Seconds | GPU Wh | Supported / unsupported / unclear |
|---|---:|---:|---:|
| Gemma, previous window policy including retries | 490.58 | 48.17 | 13 / 6 / 4 |
| Gemma, early quarters | 250.79 | 24.25 | 23 / 7 / 2 |
| Qwen4 stock via Strata, early halves | 126.92 | 12.01 | 21 / 31 / 24 |

All 16 Gemma quarters and eight Qwen halves completed without truncation.
One original window was faster unsplit (25 vs 64 seconds) but produced
only one report. Splitting also made two smaller controls of 282 and 363
lines slower (24–26 vs 40–59 seconds); the default keeps those intact.
The threshold was chosen after inspection. One busy case overlaps the
ten-window sample above. The same reviewer screened masked claims and
reused judgments for identical reports. These diagnostics precede the
last checks for attempted stops, responder actions and injury severity.
They are not independent recall estimates or whole-pipeline timings.

On three daily briefs and one weekly brief, shortening the requested prose
and attaching examples from the stored timeline cut total generation from
32.00 s to 20.51 s (3.11 to 1.98 GPU Wh). All four results fit 250 words
without fallback; all 12 example titles and times matched their saved
reports. This checks recording times, not when an event actually began.

### What can stay on a storage node?

A separate read-only trial ran the same hash-verified Gemma Q4_0 on an
integrated Radeon 890M using the existing container and on the Windows
RTX 3090. The three retained excerpts were checked for identical prompt
hashes on both hosts. No inference listener was exposed on the network.

| Evidence | Windows extraction | Storage node extraction | Matching output |
|---|---:|---:|---|
| Three scripted cases and two chatter controls | 31.22 s | 175.82 s | Same 11/12 activities and two empty controls |
| Three retained excerpts | 25.50 s | 148.07 s | Same seven categories and cited segment sets |

This did not prove identical prose, sustained throughput, or wall energy.
The integrated sensor and the discrete board counter cover different
components. The result supports exploring queued background inference,
not blocking interactive work or moving the live model onto the NAS.
The storage and speaker workers did not need a model-provider change.

An isolated candidate run reused the cached model with the database open
read-only. The model process opened the render device and GPU utilization
averaged 92.7% over 250 samples. The local category totals matched a
separate enumeration of 931 reports, and all 931 displayed times matched
the recording timeline. No database changes were made.

The existing compatible client also completed extraction and both kinds
of briefs against loopback Strata. The native compatible request settings
differ from the controlled comparison: on the seven excerpts stock Qwen
returned 21 reports in 24.58 s with four cross-anchor reports. The daily
trial exposed a validator bug: the singular phrase “a 911 call” was
being read as a total. With that fixed, all three daily Qwen briefs passed,
as did the Gemma and Nano runs. On the weekly trial, Gemma stayed below
250 words; Qwen and Nano exceeded that budget. The new weekly check falls
back to counts and timed examples instead of publishing unsupported or
overlong prose. This trial did not justify a new default.

### Short decoder loops

A staged merge of 19 selected loop clips and nine silent controls used
original timed words and isolated audio copies. Turbo with speech detection
removed all 19 loops, returned words on 16 clips, recovered 25 of 38
listening cues and emitted no words on the silent controls. Reopening reused
the output. A cue hit is not an accurate word count or independent validation
of a report. This targets new speech only, not a history rewrite.

## Earlier full-window comparison

**Decision for 0.4.114: keep Gemma 4 12B as the reporting default.** Qwen4
found more of the activity in the recordings, particularly in busy windows,
but it also merged unrelated calls and introduced more unsupported details.
It is worth considering for finding clips to review, not for replacing saved
reports. Neither model's summary should substitute for the recording.

## What the app returned

| Measure | Gemma installed | Gemma CUDA | Qwen4 CUDA |
|---|---:|---:|---:|
| Reports after app validation and deduplication | 61 | 57 | 142 |
| Graded (ambiguous excluded) | 59 | 55 | 138 |
| Distinct activities matched / 295 | 57 | 53 | 125 |
| Matched / graded; matched / references | 96.6%; 19.3% | 96.4%; 18.0% | 90.6%; 42.4% |
| No match / extra duplicate reports | 2 / 0 | 2 / 0 | 11 / 2 |
| Higher-risk matched / missed (22 total) | 3 / 19 | 4 / 18 | 12 / 10 |
| Time within 60 s of a reference anchor | 53 | 51 | 117 |
| Relevant citations without mixing or weak links | 48 | 44 | 89 |
| Both time and citation checks passed | 48 | 44 | 88 |
| Supported locations / locations graded | 27 / 45 | 30 / 44 | 68 / 107 |
| Mixed unrelated calls | 9 | 7 | 28 |
| Unsupported detail, wrong location or mixed calls | 24 | 24 | 95 |
| **Strict reports (higher-risk subset)** | **35 (1)** | **31 (2)** | **34 (3)** |
| Strict precision / recall | 59.3% / 11.9% | 56.4% / 10.5% | 24.6% / 11.5% |

A **match** credits the core activity once, even if other details were wrong.
A **strict** report also needs a clean citation to a reference line, a start
within 60 seconds of a marked mention (not necessarily incident onset), and no
material unsupported assertion, bad location, or merged call. Error categories
overlap. Strict precision divides by graded reports; recall uses the full
reference set. No model emitted a report on five separate acknowledgment-only
controls. This small sample is not an estimate of false alarms in service.

## Why the distinction matters

The broad references include routine operational activity, not just notable
incidents. The high-risk subset is small and judgment-based. In the four
dense windows Qwen4 passed 16 strict checks versus 4 for installed Gemma;
in the remaining twelve the counts were 18 versus 31. Only 10 strict matches
were shared between those two runs. Combining all reports would also combine
their mistakes; these numbers do not demonstrate a working ensemble.

In a separate diagnostic replay of three windows, the validator rejected
3 of 13 installed Gemma candidates, 4 of 13 CUDA Gemma candidates and
7 of 45 Qwen4 candidates before fallback and deduplication. Some missed
activities were never cited; other candidates failed the evidence-word or
ten-minute gap checks. The validator checks important terms, not the truth
of every detail. Do not solve missed events by disabling it. Replaying the
same inputs changed the final outputs in eight of nine runs; these
diagnostics do not reconstruct the original rejections.

## Cost on an RTX 3090

| Measurement, 16 windows | Gemma installed | Gemma CUDA | Qwen4 CUDA |
|---|---:|---:|---:|
| Total seconds / median window seconds | 493.94 / 12.53 | 332.88 / 11.72 | 411.53 / 14.78 |
| Completions / output-limit retries | 22 / 3 | 18 / 1 | 21 / 1 |
| GPU Wh | 47.85 | 32.58 | 38.19 |
| Seconds / GPU Wh per strict report | 14.11 / 1.37 | 10.74 / 1.05 | 12.10 / 1.12 |
| Server startup seconds, separate | 5.50 | 4.45–4.48 | 17.53 |

Qwen4 took 23.6% more time and 17.2% more GPU energy than Gemma on the
same CUDA runtime. The installed run spent more time on retries. Restricting
to the 13 windows where **none** hit the output limit gave 161.15 / 147.83 /
188.72 seconds and 19 / 20 / 21 strict reports, respectively. A single pass
does not establish a stable speedup or rank a one-report difference.

Timing covers incident extraction, splits, retries, fallback and deduplication.
Energy is the NVIDIA board counter delta, including other board activity but
not CPU, RAM or wall power. Qwen4 used host offload. These are not whole-day
pipeline costs: no downloads, transcription, diarization, indexing, summaries,
model startup or review time are charged to the extraction totals.

## Review method and limits

- Used the 0.4.114 extraction path at `f79b1d5` with a frozen set of 2,080
  transcript lines. From 472 eligible source-days, selected 16 windows from
  distinct source-days across two sources: four each quiet, ordinary, dense
  and screened for high-risk terms. No prompt tuning on the comparison.
- One assistant reviewer labeled reference activities before inspecting model
  reports. Review used audio and transcript context, with targeted audio checks
  instead of complete listening for parts of two windows. Reports from the
  three runs were pooled, shuffled and graded without model names. A few
  ambiguous matches and segment boundaries were adjudicated before unblinding.
  This is not independent human ground truth. Sampling, ASR errors and which
  activity merits a report all matter. No private evidence is included here.
- Gemma 4 12B IT Q4_0 ran on the installed llama.cpp b9982 Vulkan setup and
  b13435 CUDA 12.4. Qwen4-35B-A3B Q4_K_M used b13435 CUDA with
  `--fit on --fit-target 3200 --threads 6`. The installed-to-CUDA comparison
  changes both backend and build. Both models used the app's schema, 32,768
  context, 4,096 output cap, seed and temperature zero. Dense Qwen4 inputs
  split above 256 lines as in the app.

## Separate finding: some speech never reached either model

A 90-second excerpt can transcribe differently from a full day. On eight
clips with a steady offset, removing the mean before speech detection improved
listening-cue recovery from 7/24 to 17/24 on CUDA; a 60 Hz high-pass did the
same. The saved full-day results already contained 16/24. An offset fix alone
cannot address gaps on recordings without that bias.

On 12 other dates, selected one 5–9 second diarized turn per date with no
saved words even with 0.75 seconds of padding on both sides. All contained
audible speech. Marked three cues per clip before inspecting the new text.

- Replaying the centered clips with faster-whisper Turbo FP16 on CUDA and the
  app's normal speech detection recovered **31/36 cues** in 3.15 seconds
  of warm inference. Nine low-energy or silent controls yielded no words.
- Bypassing speech detection recovered 30/36 and emitted words on all nine
  controls, including digital silence. Do not bypass speech detection.
- These are cue checks, not a word-error rate or a guarantee of accurate
  identities, locations, or timing. The probe alone did not test an automatic merge.

For 0.4.115 the Windows staged merge was then exercised with isolated audio
copies, saved speech checkpoints and supplied speaker turns. The exported
words retained 31/36 cues, with no words from nine quiet controls. A separate
growing-recording check covered a nonzero offset and an unchanged second run.
See [storage and resume](../reference/storage-and-resume.md) for the limits.
