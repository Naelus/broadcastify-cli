# Audio combination, transcription, and diarization

## Pipeline order

For each feed-day the application performs:

```text
source archive blocks → continuous combined audio → speech and speaker analysis → timed transcript
```

Combination must occur before ASR and speaker labeling. Diarizing each
30-minute block separately restarts timestamps and acoustic cluster identities
at every boundary.

## Continuous combination

The v3 timeline records how each block was joined. Minute-resolution filenames
can indicate a gap, but cannot prove how much audio the next block repeats.
For the supported 22.05 kHz mono MP3 stream, the combiner finds a unique
non-repetitive anchor, compares the entire overlapping suffix and prefix, and
checks the frame boundary. If all joins are proven, it copies the original
encoded stream and reads back every source at its offset before publishing.
This avoids another lossy encode. Within each verified run, playback and
citations advance from the first block's reported start by counted samples;
that initial wall-clock time is still only as precise as the source clock.

Otherwise FFmpeg normalizes a continuous recording. Only proven overlaps
are shortened. A silent, ambiguous, unsupported or missing boundary retains
the whole block, even at the cost of possible repetition. A gap does not
insert synthetic silence. The next independent run uses its own clock.

When a normalized recording grows, the combiner can reuse a verified prefix
and encode only the changed tail. It reads each MP3's ID3 length independently
because FFmpeg versions write different tags. If source hashes, the join, or
the resulting audio packets cannot be verified, it rebuilds from the retained
blocks. An upgrade alone does not trigger a rebuild.

Refreshing a growing day writes and validates a sibling partial MP3, releases
native playback handles, atomically replaces the destination, and only then
updates the manifest. A persistent external file lock preserves the older
recording and reports a recoverable error. The Library treats a combined file as
current only when its manifest exactly matches the retained source set.

## Transcription profiles

Whisper remains the evidence default because it has mature CUDA/CPU,
whisper.cpp Vulkan/Metal, OpenVINO, and ONNX/Windows ML deployment paths.
Sparse scanner audio is decoded in bounded speech-aware regions, with cache
quality gates that reject collapsed repeated output.

For local CUDA Community-1 and batched CUDA Whisper, recordings or refresh
tails with a verified source timeline of up to three hours can prepare Whisper's
audio, speech regions and features on the CPU during speaker labeling.
Whisper's GPU decoder starts only after the speaker workspace is released.
Longer or unbounded inputs keep the sequential path. A verified NAS result
skips local speaker inference altogether.

The optional Qwen3-ASR 0.6B INT8 profile is fast on CPU but has no token-level
timestamps in the tested sherpa export. It inherits usable speaker turns or,
when none survive duration checks, records Silero speech-region bounds instead.
It never fabricates word timing. For new previews the decoder skips silence
and steady carriers by measuring relative changes in energy, not by imposing
a loudness cutoff on quiet speech. The skipped count is in the ASR metadata.
This is not a general speech detector: changing noise can still produce words,
and unusually steady speech can be skipped. Check the recording for important
details. Existing transcripts and the default Whisper path are unchanged.

See [the model decision](../decisions/model-stack.md) and
[hardware backends](../hardware-backends.md).

## Speaker labeling

Community-1 is the accuracy default. It accepts a memory-mapped waveform decoded
by FFmpeg, avoiding the optional TorchCodec file-loader compatibility path.
Existing transcripts can gain or improve labels without repeating ASR.

On the tested Community-1 runtime, Windows and the NAS reuse the frame
features of identical adjacent audio crops. Empty masks retain the model's
empty result; each active speaker keeps its own mask and pooling step.
CUDA limits the frame pass to seven distinct crops at once to avoid a
large convolution workspace. Other model architectures and unverified
runtime versions use the upstream embedding implementation.

While the NAS labels a clip, Windows can check that clip for readiness
about every four seconds between ordinary schedule checks. This reads
no audio and does not refresh source listings. Readiness is a hint, not
approval to publish: the normal worker still checks the recording, profile,
digest and turn bounds. Pause, cancellation and schedule ownership still
apply. A local pickup cannot complete a larger catch-up range. On an older
or unreachable peer the normal retry and local overflow paths remain.

A free NAS gets first choice. With at least a minute of estimated queue
delay, a new clip can instead use local CUDA below 35% GPU use and with
at least 8 GiB free. This is an admission decision only: accepted clips
stay with the worker. The last measured NAS rate is provisional. Estimates
use the offered tail, count parallel recognition and labeling only once,
and show staged words separately from published evidence. The two-hour
growing-day batch interval and provider cooldowns are unchanged. A fresh
transcript timestamp up to two seconds ahead of the local clock still
counts as completed; larger future timestamps cannot block processing.

The portable sherpa-onnx preview uses checksum-pinned public segmentation and
embedding graphs. Long recordings are processed in 15-minute chunks with
five-second overlap; midpoint ownership prevents duplicate boundary turns.
Labels such as `SPEAKER_C003_01` are anonymous, chunk-scoped acoustic clusters,
not identified people or radio units.

## Growing-day reuse

For eligible scheduled Community-1 clips, the Windows faster-whisper pass
runs while the NAS labels the same audio. Unpublished timed words live only
in the transcript cache. They bind the audio hash, timeline, seam and model
settings. A verified response can be merged after restart without reloading
Whisper. Windows can reuse the same words with locally computed labels on
overflow. Only the final quality-checked revision is indexed or served.

Transcription and diarization caches bind the exact combined-source signature.
When new blocks append to an unchanged prefix, only safely reusable completed
regions/chunks are retained. Changed blocks, uncertain overlap, model changes,
or corrupt metadata invalidate only the affected stage.

Portable diarization checkpoints every completed chunk atomically and keeps the
checkpoint until the final cache is committed. Model-window incident analysis
uses the same durable principle at a later stage.

Windows ML transcription also checkpoints every completed bounded audio chunk
under the transcript cache. The checkpoint binds the combined-audio identity,
model, provider, helper, and chunk policy. A canceled or interrupted run reuses
the verified prefix and removes the checkpoint only after the final ASR cache
is committed; incompatible or corrupt checkpoints are discarded without
replacing the last known-good transcript.

## What execution tests prove

The profile verifier runs transcription, speaker labeling, and analysis on
generated local fixtures without archive quota. A green result proves the
selected runtime/model/backend executed; it does not establish radio-word
accuracy or human-scored diarization quality.
