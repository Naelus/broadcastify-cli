# Retained speech checks

**Decision:** keep faster-whisper Turbo with word timestamps and Community-1
for the evidence pipeline. The scheduler stays on Windows. Keep optional
previews clearly labelled and don't rewrite past transcripts on upgrade.
These are speech tests, not a comparison of report writers.

## Qwen3-ASR over full days

A read-only Linux worker transcribed three complete, previously downloaded
recordings. Each recording and saved transcript matched its indexed SHA-256
digest and the same content-based timeline. The reference is the saved Turbo
transcript and its Community-1 labels, **not** a human transcript. No text,
audio, speaker identities, filenames or source dates are included here.

The benchmark used the pre-filter Qwen3-ASR 0.6B INT8 adapter, sherpa-onnx
1.13.8 and three CPU threads on the NAS. It reused the recorded speaker
bounds, including false positives. Elapsed time covers decoding the recording
and recognizing all eligible regions. It excludes model loading, speaker
inference, scoring and incident generation. Memory is the process high-water
mark in a single run. Other work continued on the host. RTF is elapsed time
divided by recording duration, **including silence**. A fast result here
doesn't imply a similar speedup for the entire pipeline.

| Traffic | Audio h | Turns | Wall min | RTF | Peak MiB | Evidence ≥50% | Cues found |
|---|---:|---:|---:|---:|---:|---:|---:|
| sparse | 23.89 | 2391 | 18.15 | 0.0127 | 1935 | 16/26 | 2/3 |
| mixed | 24.27 | 3535 | 27.57 | 0.0189 | 2174 | 47/51 | 7/10 |
| dense | 24.52 | 5652 | 42.69 | 0.0290 | 2484 | 62/75 | 13/24 |

Total: 72.7 h of recordings in 88.4 min (49.3× real time). Matching uses
case-folded words, digit normalization, common road abbreviations and local
time windows. It measures agreement with saved evidence, not WER or recall
against the actual radio traffic.

- **Saved evidence:** 152 of 154 incidents had at least three non-filler
  tokens supported by the saved transcript. 125/152 (82.2%) retained at least half
  of those tokens in Qwen within 1.5 seconds of the citations. 26/152 (17.1%)
  retained at least 80%. This does not test whether a new report would be
  extracted correctly.
- **High-consequence phrases:** 22/37 (59.5%) reference cues also appeared
  within five seconds in Qwen. 21 of 45 Qwen cues had no matching phrase
  in that reference window. Local negation checks flagged 0 differences
  among matches. The screen includes weapon, injury, medical, fire and
  outcome terms. A disagreement is a reason to listen, not a finding that
  either transcript is true.
- **Speech coverage:** 5,120 of 45,641 timed reference words had no nonempty
  Qwen region at their midpoint. 3,015/5,972 (50.5%) reference segments and
  1,417/3,658 (38.7%) segments no longer than two seconds retained at least
  half their non-filler tokens within one second.
- **Details within two seconds:** 1,527/5,132 (29.8%) two-to-six-digit sequences,
  150/242 (62.0%) street-name anchors and 3,731/6,287 (59.3%) mid-segment
  capitalized tokens matched. The last two are lexical proxies; they do
  not establish an address, identity or code meaning.

Qwen reports source intervals only. A matching word somewhere in a
speaker turn does not establish its position or validate a quote.

### Silent and steady signals

The old decoder emitted words on 23/24 non-speech controls when handed
speaker turns. A second speech detector discarded 37 saved word midpoints
across the three days, so we rejected that approach. The narrower energy
variation check in 0.4.123 excluded 33 turns (32.2 s) out of 11,578. None
overlapped a saved word, and none contained the midpoint of a cited segment
or a screened critical phrase. Replaying those 33 through the old adapter
produced 33 nonempty results. Absence of a reference word isn't proof of
silence.

On Windows (sherpa 1.13.4) and NAS (1.13.8) release 0.4.124, the same
36 synthetic controls produced **zero words** with both supplied turn
boundaries and Silero detection, in WAV and MP3. Six lengths covered
silence, radio-band noise, two degrees of low-pass filtering, quiet noise
and a tone. These are regression controls, not an independent false-positive
rate. Changing noise can still be decoded, and unusually steady speech
can be rejected. Never promote a preview to a verified quotation.

## Windows Turbo baseline for NAS placement

We replayed retained MP3s with the production Turbo weights, batch size 8, English,
beam 5, VAD and word timestamps in faster-whisper 1.2.1 /
CTranslate2 4.8.1. We reused saved speaker boundaries and ran the app's missed-turn
replay. No fresh speaker inference, network acquisition, incident generation
or reindexing is included. The measurements are not end-to-end throughput.

The first run centered 28 short windows (2,254 seconds) around the screened
phrases, with a five-second scoring margin. Windows CUDA FP16 reproduced
only 24/37 cues in that context despite using the same weights. A cut-down
window is not equivalent to a full scheduled pass. The second trial uses
the **actual last two incremental jobs** from the mixed and dense recordings,
with their original resume points and 30 s of context each. The jobs cover
1,908.68 and 3,699.82 seconds including that context. Neither contains a
screened critical phrase. They test sustained speed and ordinary detail,
not recovery of the 37 cues.

When the original clips were replayed on the 3090, the 28 short windows
took 13.99 seconds of warm recognition and replay after decoding. The two
full refreshes took 5.95 and 13.27 seconds, **including** decoding (19.22 s
total), plus a one-time 1.48 s model load. The board counter advanced by
1.18 Wh for those two jobs. This includes other GPU activity, excludes
the rest of the PC and cannot establish savings against a NAS without
comparable wall measurements.

The stored busier job predates the loop guard. Five exact rapid cycles
account for 147 of its 1,646 saved words. Current Windows replays agreed
with 1,515/1,645 tokenizable reference words by the raw midpoint metric.
Excluding those five saved loops only for a **separate** diagnostic,
1,497/1,498 remaining words matched within one second; 1,486/1,499
including punctuation matched the exact text and both endpoints to 10 ms.
The original recording and transcript were not changed. A replayed word
not found in the original remains unverified.

### Matched NAS Turbo replay

We ran the same Turbo weights, recognizer versions and settings inside the
0.4.128 Linux image with four CPU threads, an 8 GiB limit, no network and
read-only inputs. The added speech runtime and model were temporary. Both
hosts verified the saved audio and transcript hashes. The decoded PCM
digests matched across hosts for all three sets of short clips and both
resume intervals. No live transcripts or model settings were changed.

The NAS runtime reported `int8_float32` for the quantized run and
`float32` for the second. Model initialization took 0.98 s and 0.87 s.
The NAS was serving the archive, and a low-priority file verification ran
during part of the FP32 trial. These are observed timings, not peak capacity.
The short windows exclude decoding. The two sustained jobs include it.

| Runtime | 28 clips | Cues | Two refreshes | Busy refresh: words within 1 s |
|---|---:|---:|---:|---:|
| Windows CUDA FP16 | 13.99 s | 24/37 | 19.22 s | 1,497/1,498 |
| NAS CPU INT8 | 132.71 s | 19/37 | 177.53 s | 1,167/1,498 |
| NAS CPU FP32 | 287.08 s | 24/37 | 337.13 s | 1,387/1,498 |

The cue check counts phrases present within five seconds of the stored
segment. Equal counts need not be the same phrases. The separate busy-job
word comparison excludes the 147 repeated reference words described above.
It checks for the same normalized word with a midpoint within one second,
not a word-error rate or a human assessment. Neither the original Windows
output nor a new CPU transcript constitutes ground truth.

For the mixed refresh, INT8 reproduced 693/774 timed words and 60/63
numeric strings from the saved reference. FP32 reproduced 769/774
timed words and 63/63 numeric strings. This number check looks for the
same digit sequence within two seconds of a segment, not the same
interpretation or context.

On the busy job, the NAS reproduced 104/136 numeric strings with INT8
and 135/136 with FP32. Both runs returned no words on six synthetic
noise and silence groups (six lengths per group). The two refreshes
covered 5,608.5 seconds including context and silence, about 31.6×
real time at INT8 and 16.6× at FP32. Windows finished them 9.2×
and 17.5× faster respectively. These rates do not include the rest
of the pipeline, and there is no comparable NAS energy measurement.

**Placement:** the NAS kept up with these samples even in FP32, but did
not reproduce the Windows reference equally well on both recordings.
Keep Turbo recognition on Windows and use the NAS for primary storage
and scheduled speaker work. Do not reprocess historical transcripts on
the strength of this comparison.

### New questions over older results

The historical check is read-only. In a retained sample of 21,181 reports,
297 cited at least one exact rapid cycle. Among those, 196 met the current
claim-support check before removing the repeated lines; 194 still did
afterwards. **Two** lost support specifically in this comparison; the other
101 had already fallen short. This is not a determination of truth. The
0.4.125 question path checks reports that cite loops, not a retroactive
audit of every historical claim. It uses the remaining citations' times.
Only one affected report had no remaining quote. The saved reports
themselves and the local report-count command are unchanged.

In a deliberately repetition-heavy sample of 200 retrieved passages, 118
required filtering. Of these, 113 retained other lines; only
five had no text left. The read-time pass took about 16 ms on Windows,
excluding search, generation and display. This is not a prevalence estimate.
See [daily review behavior](../features/library-and-review.md#suspected-transcription-loops).

## Speaker preview on Windows

We took one speech-rich five-minute excerpt from each of two recordings
at opposite ends of a six-recording sample by word count. We verified the
source hashes and prepared 16 kHz mono PCM once. The comparator is the
overlapping part of each saved Community-1 result, not a fresh five-minute
run; it has different context. No one has labeled these clips by hand.

The installed preview (0.4.124, sherpa-onnx 1.13.4) and the
[upstream Windows CUDA build](https://github.com/k2-fsa/sherpa-onnx/releases/tag/v1.13.8)
used the same checked pyannote segmentation 3.0 INT8 and NeMo TitaNet Small
files, three CPU threads, clustering threshold 0.95 and minimum on/off
durations 0.3/0.5 s. The comparison of providers uses **the same** 1.13.8
executable in fresh processes. The installed-preview times below are load
plus processing and include its audio adapter; compare providers using
the CLI rows only. CLI wall times include startup and teardown. Memory
is sampled process peak working set, not video memory. Wh is the total
NVIDIA board counter change during each run, including background load.
It excludes CPU and the rest of the machine. These single observations
are not whole-system energy estimates.

| Excerpt | Preview | Time s | MiB | Board Wh | Clusters saved/test | Words covered | Miss / extra / confused s | Onset p50/p90 s |
|---|---|---:|---:|---:|---:|---:|---|---|
| sparse | installed CPU | 8.01 | – | – | 3/3 | 68/75 | 5.52 / 1.71 / 27.12 | 0.027/2.873 |
| sparse | CLI CPU | 8.70 | 225 | 0.131 | 3/2 | 68/75 | 5.51 / 1.52 / 18.00 | 0.025/2.873 |
| sparse | CLI CUDA | 16.02 | 857 | 0.542 | 3/2 | 68/75 | 5.34 / 1.56 / 29.64 | 0.027/1.759 |
| dense | installed CPU | 9.23 | – | – | 6/5 | 118/125 | 4.92 / 8.79 / 34.81 | 0.765/4.221 |
| dense | CLI CPU | 9.94 | 311 | 0.149 | 6/4 | 118/125 | 4.93 / 8.80 / 40.92 | 0.764/4.220 |
| dense | CLI CUDA | 12.74 | 867 | 0.426 | 6/4 | 118/125 | 4.77 / 7.96 / 47.52 | 0.747/4.231 |

The speech columns compare 10 ms frames, without a collar. Miss and
extra count differences in the number of active labels. Confusion is
the remaining unmatched speaker time after an optimal one-to-one mapping
by overlap for each clip. Word coverage means **any** predicted speech at
a saved word's midpoint. Onset errors use the nearest predicted start
to each saved start, not a one-to-one boundary assignment. Neither saved
excerpt had overlapping labels. No result here establishes overlap quality
or persistent identity.

**Decision: don't add a CUDA dependency for this preview.** For the
same two clips, CLI CPU took 18.64 s in total versus 28.76 s with CUDA
(54% longer) on an RTX 3090. In a separate 35 s profile, ONNX Runtime
recorded both GPU and CPU work: segmentation dispatched 1,378 CUDA and
520 CPU non-copy operations plus 702 copies. Embedding dispatched 6,562
CUDA and 646 CPU operations. These counts confirm execution, not time
shares or a cause for the slowdown. No claim about warm full-day GPU
performance or the separate Community-1 engine follows from this.

The CPU and CUDA runs covered the same number of reference words but
disagreed on 26.19 and 40.13 speaker-seconds even after optimal mapping
**to each other**. Both also disagreed with the saved labels. Treat
preview clusters as chunk-local navigation aids, not a basis for assigning
quotes or identifying people. Keep the production speaker pass on
Community-1, including when delegated to a storage host.

### Same audio in both engines (0.4.126)

A fresh Windows comparison removes the context mismatch in the earlier
five-minute test. We selected four non-random five-minute windows from
different full days based on the saved transcripts and turns: high word
count, frequent short turns, sparse speech and a gap with no saved speech.
Both engines received the same 16 kHz mono PCM, verified by SHA-256 before
and after each run. The application used fresh, separate caches. No
recording, transcript, speaker label or account allowance was changed.

| Window | Seconds, Community / preview | Turns | Clusters | Saved word midpoints covered | Miss / extra / confused s | Onset p50 / p90 s |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 2.47 / 8.63 | 62 / 30 | 3 / 3 | 301 / 294 of 311 | 11.86 / 4.51 / 33.18 | 0.152 / 5.699 |
| Brief exchanges | 1.66 / 8.97 | 80 / 30 | 4 / 4 | 227 / 188 of 247 | 21.60 / 5.06 / 38.69 | 1.687 / 6.602 |
| Sparse | 1.03 / 6.39 | 14 / 15 | 3 / 2 | 23 / 23 of 25 | 0.66 / 0.61 / 7.41 | 0.017 / 0.034 |
| Gap | 0.45 / 5.49 | 0 / 0 | 0 / 0 | No words | No detections | — |

Pairs list Community-1 first. The preview's speech and speaker differences
are relative to **fresh Community-1, not a person**. The full five minutes
of each speech clip were scored with pyannote.metrics 4.1, optimal anonymous
mapping within each clip, zero collar and no overlap exclusion. Onsets use
the nearest preview start to each reference start. Pooled DER-style
disagreement was 61.49% and JER-style disagreement was 75.40%. Neither
engine returned overlapping labels here; the app uses Community-1's
exclusive output. The separate gap does not enter either percentage.

Community-1 (pyannote.audio 4.0.7, RTX 3090 CUDA) took **5.61 s** in total
versus **29.47 s** for the preview (sherpa-onnx 1.13.4, three CPU threads).
Times include reading PCM and saving the turn cache, not the shared audio
preparation. Setup took another 4.47 / 0.31 s. Peak process working sets
were 1,652 / 374 MiB. PyTorch peak allocated GPU memory was 438 MiB, not
a measure of total board memory. Each engine loaded once in a separate
process. This is not a NAS comparison or a whole-day speed estimate.

Equal speaker counts concealed substantial differences during short calls.
The preview covered 188 of 247 saved word midpoints there versus 227 for
Community-1. Keep the preview optional. Neither model provides independent
truth, and the saved words were produced with the production pipeline.

### NAS worker and Windows overflow on the same refreshes

We examined the last saved speaker pass per day in 38 recent, finished
day records. Of these, 28 used the NAS CPU and ten used Windows CUDA.
Fifteen NAS records included the complete timing chain and a verified
incremental resume point. We compared **all 15** against Community-1 on
Windows 0.4.127. This is an observational comparison of job windows, not
38 full-day reruns or a simultaneous benchmark.

For each Windows replay we verified the indexed MP3 and transcript hashes,
recreated the original 16 kHz mono FLAC from the recorded offset and
checked the duration against the saved job (within half a second).
We did not have the original spool file for an independent byte comparison.
Both paths use the same Community-1 profile, speaker range 2–8, batch
size 8, and a 30-second prefix for context. Scoring excluded that prefix
and used the same midpoint ownership rule. No archived results changed.

| Speaker stage | Total for 11.94 h input | Audio seconds per wall second |
|---|---:|---:|
| NAS CPU, worker time | 34 min 56 s | 20.5 |
| NAS, offer through collection | 38 min 36 s | 18.6 |
| Windows RTX 3090, warm worker | 2 min 34 s | 278.8 |

Worker times include input verification, decoding, labeling and saving
the turn cache. Windows was **13.6× faster** at that stage. Recreating
and hashing the FLACs took an additional 17.61 s on Windows. Loading the
Windows model once took 4.11 s. GPU board energy was 12.72 Wh during
the measured worker intervals, plus 0.65 Wh for staging and 0.06 Wh for
loading. The counter includes unrelated board activity and excludes CPU
and other power. We did not measure NAS or whole-machine energy. Windows
was also packaging a release during part of the replay.

From offer to collection the extra 220 s across the NAS jobs included
transfer, queueing and pickup. The median waits before and after the worker
were 1.72 s and 5.24 s respectively, using wall clocks on different hosts.
All 15 transcripts reused a timed-word checkpoint. The saved Windows
recognition intervals were inside the corresponding offer/collection
intervals; 13 intersected the recorded speaker inference interval itself.
These are sums of job times, not elapsed time for the whole pipeline.

The saved NAS labels and fresh Windows labels had the same number of
clusters in every window. Each covered 9,829 of 10,496 saved word
midpoints. After optimal label mapping within each window, pyannote.metrics
found 0.017 s missing, 0.000 s extra and 0.017 s confused against 5,569.97
NAS speaker-seconds. This is close agreement on these exclusive turns,
not human accuracy, bit-for-bit identity or evidence about overlapping
voices. Keep Community-1 on the NAS when it has capacity and use CUDA
for overflow. This does not justify moving transcription or reports.

### What is still needed for a human score

Human labels are a separate gate, not a relabeling of either model's output.
Before listening, select held-out intervals spanning quiet traffic, short
acknowledgements, overlapping talkers, interference and long gaps. Include
intervals with no predicted speech. Keep clips and timing files local; a
voice recording is not anonymous just because a filename is.

Have a reviewer mark speech starts and ends in seconds from each clip's
start without seeing predictions. Use anonymous, clip-local labels, mark
simultaneous talkers on separate tracks, and adjudicate uncertain passages
before scoring. Reserve a final group that wasn't used for tuning. Run both
engines on the same PCM. Keep the scored interval explicit so extra speech
in silent gaps is counted. Report missed, extra and confused speaker time
separately, speaker counts and onset errors, plus DER and JER with zero
collar and overlap included. The reference environment already has
`pyannote.metrics.diarization` (DiarizationErrorRate and JaccardErrorRate).
Keep fully silent controls in a separate false-speech total; dividing by
zero reference speech is not an accuracy measurement. Never map an anonymous
cluster to a real identity or match across processing chunks.
