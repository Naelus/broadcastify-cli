# Hardware backends and portable runtimes

The application chooses a backend independently for transcription, diarization, and analysis. A GPU-capable ASR engine does not imply that pyannote supports the same API, and a generic `llama-server` executable does not prove that its Vulkan or SYCL backend loaded. **Settings → Refresh check** reports cheap stage diagnostics; **Verify profile** then executes all three stages sequentially with generated input.

Readiness uses three deliberately different terms:

- **Detected** means a runtime, device, model cache, or provider catalog entry exists.
- **Configured** means the selected stages have enough local configuration to attempt execution.
- **Verified** means ASR, diarization, and analysis each completed a real selected-runtime self-test with the current settings in the current UI session.

Refreshing hardware does not download a model or execution provider and never promotes detection to verification. Diagnostics expose the first concrete recovery action rather than one generic setup sentence: configure a runtime/helper/dependency, prepare a managed model, configure speaker labels or analysis, or run a focused execution diagnostic. Model preparation is not offered while its selected runtime is absent. **Verify profile** may download a missing managed model after the user starts it, releases each model before loading the next stage, stops at the first actionable failure with the same structured recovery action, and never consumes Broadcastify archive quota.

## Local speech processing checks (0.4.111)

An RTX 3090 replay compared the 0.4.110 code with the same Turbo FP16
model, beam 5, word timing, and Community-1 in 0.4.111. Each trial used a
fresh copy of the same retained half-hour input. The interval starts at
combine and ends at saved transcript; it excludes download, model loading,
network handoff, and incident analysis.

| Input | 0.4.110 | Reuse speaker frames only | With overlapping Whisper preparation | GPU energy, before → after |
|---|---:|---:|---:|---:|
| Busy | 31.44 s | 17.50 s | 15.25 s | 2.64 → 1.26 Wh |
| Quiet | 26.08 s | 7.37 s | 4.92 s | 2.31 → 0.39 Wh |

The stored words (1,395 and 51), word times, speaker assignments, turns
(546 and 74), grouped segments, and quality results matched exactly.
This establishes parity on the samples, not an accuracy score. Energy is
the device counter delta, not whole-machine consumption. With unbounded
variable batches the speaker convolution could instead reserve over 8 GiB
of workspace and run slower than the baseline. Recheck peak memory as well
as output and elapsed time before increasing the CUDA frame batch.

### Local incident extraction

Seven retained transcript windows were replayed on the same RTX 3090
through the application's schema, evidence checks and retry logic. Times
exclude server startup and a separate synthetic exercise. The comparison
used llama.cpp b13435, a 32,768-token context, no reasoning, and the same
4,096-token output cap. The Qwen4 tests used automatic placement with
a 3,200 MiB fit target and six CPU threads. The installed b9982 Gemma
runtime took 86.41 s and 8.25 GPU Wh on those windows.

| Model / strategy | Elapsed | GPU energy | Incidents passing evidence checks |
|---|---:|---:|---:|
| Gemma 4 12B Q4_0 | 77.98 s | 7.45 Wh | 14 |
| Qwen4 35B A3B Q4_K_M, retry on truncation | 181.55 s | 17.21 Wh | 54 |
| Same Qwen4, split dense input before generation | 130.05 s | 12.31 Wh | 54 |
| Same split, plus Q4_0 MTP draft (up to 3 tokens) | 132.62 s | 11.83 Wh | 53 |

Qwen4 decoded faster but wrote much more JSON. One 492-segment input
used the full output budget without finishing. Starting with the same
two 246-segment recovery windows avoided the discarded attempt. A direct
replay of the recovery halves produced the same 26 accepted records,
including all 82 category/source-line pairs.

Drafting raised decode speed from about 97 to 151 tokens/s on the dense
case. But another window grew from 2,185 to 6,211 generated tokens,
including a discarded full-budget attempt. Across all seven windows only
123 of 174 original category/source-line pairs were retained. Shorter
instructions and lower-precision KV cache settings also did not reliably
preserve results or prevent truncation. The counts measure
accepted records, **not** incident accuracy or completeness. On a separate
eight-event synthetic example both models matched six event categories
with their correct source lines. Keep Gemma as the default.

## Incremental processing checks (0.4.107)

- Two retained 30-minute recordings, one quiet and one busy, were replayed
  on the same four-thread CPU worker. Community-1 completed in 70 and 226
  seconds versus 155 and 277 seconds. All 417 turn boundaries and labels
  matched. The optimization shares frame computation only for identical
  waveform crops, preserving separate speaker masks, FP32 and the existing
  Windows overflow path. Other models and devices do not use that shortcut.
- On Windows, a sorted interval index replaced the full speaker scan per
  word. It preserved all 29,123 assignments in a busy-day replay. The direct
  Whisper tail decode matched the previous FLAC path sample for sample.
  Larger batches and quantized alternatives changed recognized numbers,
  so the production recognition profile is unchanged.
- On a 24 GB GPU, seven identical incident windows took 92 seconds with
  Gemma 4 12B and 123 seconds with Qwen4-35B-A3B Q4_K_M, excluding cold
  starts and recovery. Qwen reported additional candidates but exhausted
  the 4,096-token budget on the densest sample. These are end-to-end
  extraction comparisons of the tested runtimes, not ground-truth accuracy
  scores or a general model ranking. The alternative is not a dependency.
- Managed llama.cpp servers leave GPU layer placement automatic. On servers
  with memory fitting, the default target is 2,048 MiB free per device
  (`LLAMA_ARG_FIT_TARGET` overrides it). This is a planning margin, not a
  hard memory limit. Explicit CPU and layer selections still take precedence.

## Current validation boundary

| Profile | Transcription | Diarization | Analysis | Evidence |
|---|---|---|---|---|
| Windows CUDA | faster-whisper CUDA | pyannote CUDA | llama.cpp auto-offload | Full retained-day reference workflow; the clean packaged manager installed and verified its isolated CUDA runtime, then passed generated ASR and speaker proofs in 3.2/6.1 seconds on RTX 3090 |
| CPU | faster-whisper INT8 or whisper.cpp CPU | pyannote CPU or sherpa-onnx preview | llama.cpp CPU | Protected 30-second all-CPU Web job validated; portable speaker preview measured over 23.9 hours; general full-day CPU ASR/LLM benchmarking is not currently prioritized |
| AMD Vulkan/Linux | whisper.cpp Vulkan | sherpa-onnx CPU preview; Community-1 upgrade | llama.cpp Vulkan | A retained validation revision completed the current preview profile in 9.199 seconds on Radeon 890M; its 23.9-hour speaker run completed at 0.0227 RTF with 91.05% Community-relative speech coverage, and a retained validation revision passed a real chunk-resume proof |
| OpenVINO | OpenVINO GenAI AUTO/CPU | sherpa-onnx CPU preview; Community-1 upgrade | llama.cpp SYCL/auto/CPU | Earlier Community-1 joined verification completed in 13.8 seconds; a retained validation revision protected 60-second job completed all stages in 31 seconds; the current preview is locally execution-tested |
| Windows ML | ONNX Runtime GenAI CPU | sherpa-onnx CPU preview; Community-1 upgrade | llama.cpp auto/CPU | Earlier Community-1 joined verification completed in 13.3 seconds; a retained validation revision protected 60-second job completed in 32 seconds and resumed idempotently; GPU providers remain gated |
| Fast CPU/Qwen | Qwen3-ASR 0.6B INT8 through sherpa-onnx CPU | sherpa-onnx CPU preview; Community-1 upgrade | llama.cpp auto/CPU | Managed ASR and speaker assets have distinct identities; region provenance is retained without fabricated word times; critical-word and short-turn misses keep both previews opt-in |
| macOS | whisper.cpp Metal or CPU | sherpa-onnx CPU preview; Community-1 upgrade | llama.cpp Metal or CPU | Explicit profile and detection exist; a real Mac install and model run remain required |

The official [whisper.cpp project](https://github.com/ggml-org/whisper.cpp) documents Windows, Linux, macOS, Docker, quantized models, Metal, OpenVINO, and `GGML_VULKAN=1`. The official [llama.cpp project](https://github.com/ggml-org/llama.cpp) documents native packages/releases, Vulkan and SYCL backends, quantized GGUF models, and its OpenAI-compatible server.

## Packaged Windows CUDA runtime

The installed WinUI app exposes **Settings → Processing → Packaged CUDA runtime**.
This is an explicit add-on, not a hidden install and not a dependency on the
source checkout. The base package carries uv 0.12.1, the current application
wheel, their licenses, and `windows-managed-cuda-lock.txt`. SHA-256 metadata in
the packaged manifest is checked before execution. The lock contains hashes for
all 105 resolved Windows CPython 3.12 wheels and direct official CUDA 12.8 URLs
for Torch 2.11.0 and Torchaudio 2.11.0. TorchCodec 0.14.0 is deliberately pinned
to its Windows PyPI wheel; applying uv's blanket CUDA-backend selection would
incorrectly request a Linux-only TorchCodec artifact.

The add-on creates an isolated Python under the app's retained per-user data
root and never alters system Python. Its partial environment, wheel cache, and
exclusive install lock survive app cancellation or restart; only a verified
environment is atomically promoted. A clean staged-package proof occupied
5,050,001,971 bytes, reported CUDA 12.8 available, imported faster-whisper 1.2.1
and pyannote.audio 4.0.7, decoded generated silence with faster-whisper `turbo`
on CUDA in 3.2 seconds, and completed Community-1 on generated audio in 6.1
seconds. These are execution proofs, not radio-accuracy measurements.

Importing pyannote can warn that TorchCodec cannot find shared FFmpeg DLLs in
the base static FFmpeg distribution. The production path intentionally does not
give filenames to that optional loader: bundled FFmpeg decodes to temporary
float32 PCM, PyTorch memory-maps it, and pyannote receives a `waveform` and
`sample_rate` dictionary. The packaged Community-1 execution proof exercises
that exact path.

## Current model and runtime decision

Whisper remains the default ASR family, not because it is the newest model name but because it currently gives this app the strongest portable deployment matrix: faster-whisper for the measured CUDA/CPU reference, whisper.cpp for Vulkan/Metal/ROCm and quantized CPU use, OpenVINO GenAI for Intel-oriented CPU/GPU/NPU execution, and ONNX Runtime for the Windows ML boundary. Radio accuracy still has to be measured on the retained corpus; backend availability is not a quality claim.

[Qwen3-ASR 0.6B](https://github.com/QwenLM/Qwen3-ASR) INT8 through sherpa-onnx is an implemented, separately selectable fast-CPU ASR preview. With English forced per stream, it preserved the core meaning of 13 retained evidence clips at about 0.08 real-time factor and completed a five-minute segmented ASR pass in 6.027 seconds. The current Qwen preset also selects the separate sherpa speaker preview; Qwen decodes whichever selected speaker turns are available—Community-1 or sherpa—and otherwise uses Silero VAD speech regions. ASR and diarization retain independent engine/model/quality identities.

The Qwen model manager pins the official 878,702,423-byte sherpa archive and 643,854-byte Silero graph, verifies their recorded SHA-256 values, rejects unsafe archive members, extracts into a staging directory, and atomically installs only a complete model. Managed discovery requires a matching engine/model/source/runtime/provider/precision/hash manifest. The current ONNX export still has no token timestamps, so the transcript truthfully contains region-level segments and zero fabricated word-timestamp records. Metadata identifies whether timing came from Community-1, sherpa preview turns, or Silero. Sub-0.75-second speaker fragments are omitted because retained testing showed weak noise bursts producing plausible filler. The earlier Community-1 joined proof completed Qwen CPU in 2.140 seconds, speaker labeling in 4.078 seconds, and local Gemma in 7.703 seconds—15.265 seconds total.

A retained validation source build subsequently passed all 191 tests in a hardened AMD/Linux container, ran the same production preparation path against hash-verified local assets, and loaded sherpa-onnx 1.13.4 from an isolated executable runtime. On the Ryzen AI 9 HX PRO 370, a retained 25.44-second event-bound fixture took 1.236 seconds at four threads and 1.172 seconds at twelve, with about 1.42 GiB peak RSS. A five-minute Silero-segmented slice took 7.128 seconds at four threads and 6.587 seconds at eight, with about 1.58 GiB peak RSS. The event-bound clip preserved `15 to 20 shots fired, nothing seen` but generated surrounding words; the five-minute run changed the critical phrase to `shops fired` / `nothing seems`. It therefore remains opt-in because throughput is excellent while quote-level fidelity, names/locations/codes, and longer-corpus false-claim gates remain open.

The official Qwen stack itself supports timestamp output only when its separate [Qwen3-ForcedAligner 0.6B](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) is loaded. The tested revision occupies 1,840,072,459 bytes before runtime overhead. It loaded from the NAS in 8.483 seconds on the RTX 3090, aligned a 95-word five-minute transcript in **2.199 seconds** with 4.837 GiB peak allocation, and completed the same window on CPU in **19.693 seconds** with 3.287 GiB final RSS. It placed the event at 174.88–180.16 seconds inside the known 174.19–180.23 speech region.

That timing accuracy is not textual corroboration. The aligner assigned normal timestamps to deliberately wrong `shops` / `seems` input, forced a partial transcript across an entire crop, and exposes no mismatch confidence. The newer official [Transformers-native checkpoint](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B-hf) is similarly sized and can accept another ASR's text, but currently requires Transformers source because neither stable 4.57.6 nor 5.3 includes the architecture. The current decision is to keep the small sherpa deployment's honest region bounds and exact evidence clips, then revisit the native model after a stable release only as an explicitly non-evidentiary word-seek option.

[NVIDIA Parakeet TDT 0.6B v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) remains a credible high-throughput model on clean speech. The tested official INT8 ONNX export decoded a 3.845-second clean fixture in 0.107 seconds with token timestamps, but returned blank output for unsegmented sparse-radio clips. After sherpa speech segmentation it processed five minutes in 1.657 seconds of ASR time but rendered the key phrase as `drop fire`. It does not perform diarization and is not the current radio default.

[Microsoft VibeVoice-ASR-HF](https://huggingface.co/microsoft/VibeVoice-ASR-HF) is the strongest current answer to “can one open local model produce who, when, and what?” Its MIT-licensed 8B BF16 checkpoint uses Transformers 5.3, accepts up to 60 minutes, and directly emits speaker/timestamp/content records. The exact 15.53 GiB snapshot was retained on the NAS and tested locally on the RTX 3090 without changing the app environment. It preserved `15 to 20 shots fired, nothing seen` in both unprompted and radio-context runs; 25.44 seconds took 8.751/9.017 seconds (0.344/0.354 RTF), allocated 15.971 GiB at peak, and cold-loaded over the NAS in 79.158 seconds.

Two more retained fixtures exposed the boundary. A 26.56-second fire exchange took 8.676 seconds (0.327 RTF), identified two speakers, and kept the fire report, but changed `447 Fallen Oak` to `3447 Solano` and omitted the later disregard. A sparse 120-second stolen-squad-car context clip took 8.755 seconds (0.073 RTF) and preserved the central report, but invented an introductory name/title and merged two Community-1 speaker clusters into one. Peak allocation rose to 16.58 GiB. VibeVoice is therefore the leading high-end unified research candidate, but it is slower/larger than Qwen on short audio, CUDA-oriented in this measured setup, and not safer evidence by construction. It needs a broader long-window false-claim/diarization score plus an isolated sidecar because Transformers 5.x conflicts with the validated Windows ML 4.x environment.

[pyannote Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) remains the validated open local diarizer. Its current model card documents better speaker assignment/counting than 3.1, exclusive diarization for easier ASR reconciliation, offline use, CPU by default, and CUDA through PyTorch. It does not document Vulkan, OpenVINO, Windows ML, or Metal inference.

[sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) **1.13.4** is now the implemented lighter portable speaker-preview runtime. The app pins the official pyannote segmentation 3.0 INT8 and NeMo TitaNet-S graphs, verifies their actual bytes and SHA-256 values whenever the managed copy is discovered, safely stages extraction, and records the correct MIT/Apache-2.0 source licenses. The production adapter processed the retained five-minute slice in 5.812 seconds versus 68.508 seconds for fresh Community-1, but found 19 rather than 24 turns and needed a 0.95 clustering threshold to avoid severe over-splitting. Earlier scoring found 89.2% coverage of Community-1 speech, 99.5% of sherpa speech inside Community-1 regions, and one extra cluster. Its documented providers are CPU, CUDA, and Core ML rather than Vulkan/DirectML; this app intentionally starts with CPU only and keeps Community-1 as the accuracy default.

NVIDIA's current [streaming Sortformer v2.1](https://huggingface.co/nvidia/diar_streaming_sortformer_4spk-v2.1) and [Multitalker Parakeet](https://huggingface.co/nvidia/multitalker-parakeet-streaming-0.6b-v1) materially improve the NVIDIA-specific answer. Sortformer provides online speaker activity for up to four active speakers; Multitalker Parakeet consumes those external speaker tracks and runs a target-speaker recognizer per speaker, which helps overlapping speech. It is still a coupled NeMo/CUDA pipeline whose cost scales with speakers and whose four-speaker streaming assumption does not match anonymous identities accumulated across a full scanner day. Its own model card warns that noisy/out-of-domain audio can degrade results. This path deserves a bounded NVIDIA benchmark, not a cross-vendor default claim. WhisperX also continues to wrap a separate pyannote diarization stage.

Mistral's current Voxtral line splits the answer differently. [Voxtral Mini 4B Realtime](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) is open-weight and designed for very low-latency local/vLLM streaming on a 16 GiB-class GPU, while the documented Voxtral Mini Transcribe V2 service adds diarization and word timestamps. The downloadable realtime model is not evidence that the local checkpoint supplies the complete offline diarization contract, so this app does not label it a unified local replacement.

## Managed Qwen3-ASR CPU preview

See [measured speech placement](validation/speech-placement.md) for the
complete-day study, the noise regression and the limits of comparisons
against saved transcripts. This profile still has no token-level timing.

Install the optional runtime without changing the default profile:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[qwen]"
```

Choose **Fast CPU preview (Qwen3-ASR)** in native or Web Settings, then select **Download & test model**. The explicit action downloads the pinned public assets, verifies and installs them under the per-user model root, stores the exact selected path, and executes the decoder on generated silence. The generated-silence result proves runtime execution only. Use retained radio and the Library's evidence clips to judge quality.

Advanced installations can set `QWEN3_ASR_MODEL_PATH` and `QWEN3_ASR_VAD_PATH` to complete local assets. `QWEN3_ASR_THREADS` overrides the conservative four-thread default. On the Windows reference Ryzen, 4 and 8 threads decoded the retained clip in 1.284 and 1.200 seconds after model load, while 16 regressed to 1.859 seconds. On the 12-core AMD/Linux appliance, 1/2/4/8/12/16/24 threads took 2.169/1.422/1.236/1.203/1.172/1.338/1.377 seconds. Twelve minimized one-clip latency but improved only about 5% over four; four remains the portable sustained-work default. The managed public path needs no Hugging Face token.

## Diarization decoding and proof

Both UIs expose **Test speakers** separately from hardware detection. With Community-1 selected, it loads `pyannote/speaker-diarization-community-1`, selects the requested CUDA or CPU device, and executes generated local audio. The action is explicit because its first run may download the gated model; a complete local snapshot is enough to run offline without retaining a Hugging Face token.

With **Fast portable preview — CPU** selected, the same explicit action installs and runs fixed public assets:

- pyannote segmentation 3.0 INT8 archive: 6,958,444 bytes, SHA-256 `24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488`, MIT source license
- extracted INT8 graph: 1,540,506 bytes, SHA-256 `d582f4b4c6b48205de7e0643c57df0df5615a3c176189be3fc461e9d18827b5d`
- NVIDIA NeMo TitaNet-S graph: 40,257,283 bytes, SHA-256 `ad4a1802485d8b34c722d2a9d04249662f2ece5d28a7a039063ca22f515a789e`, Apache-2.0 source license

Install its small optional runtime once:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[portable-diarization]"
```

The release URL intentionally contains upstream's historical `speaker-recongition-models` spelling. The app does not substitute the similarly named large Hugging Face checkpoint. It excludes the official Reverb diarization model because sherpa's model page marks that model non-commercial. Neither self-test uses Broadcastify audio or quota, and no profile becomes Verified until the selected engine actually executes.

The app does not give archive filenames to pyannote's optional TorchCodec loader. FFmpeg decodes the already-prepared 16 kHz mono input to a temporary float32 PCM file, PyTorch memory-maps it, and pyannote receives `waveform` plus `sample_rate`. This avoids TorchCodec/PyTorch/FFmpeg-DLL compatibility failures and prevents a day-long waveform from being copied onto the Python heap. The raw scratch file is removed after inference; the compact lossless preparation remains reusable after an interruption.

On the Windows CUDA reference machine, the original Community-1 generated-audio proof completed in 6.5 seconds and the current retained validation proof completed in 5.3 seconds. A separate 250-second slice from retained combined feed 90001 audio completed in 11.75 seconds and returned 52 turns across three anonymous acoustic clusters. On the AMD host, the tokenless cached CPU proof completed in 4.221 seconds.

The portable production self-test processed four seconds of generated audio through sherpa-onnx 1.13.4 with eight CPU threads, returning one turn in 0.281 seconds total (0.047 seconds inside the diarizer). The retained five-minute input returned 19 turns in 5.812 seconds. Forcing 60-second chunks plus five-second overlap exercised five chunks and returned the same 19 turns in 6.218 seconds. The default long-input boundary is 15 minutes; overlap ownership uses each turn's midpoint, and multi-chunk IDs are prefixed with their chunk. Those IDs describe local acoustic clusters, not officer identities or one stable person across a day. Only an exact equal minimum/maximum speaker count maps to sherpa's clustering API; a wider range uses the persisted 0.95 threshold and emits an explicit progress note.

Preview and Community caches are separate. A Community transcript satisfies a later preview request and is never downgraded; a preview transcript does not satisfy Community. Local Library labels that state and exposes **Improve speakers**, which reruns only Community-1 and dependent analysis while reusing the existing ASR transcript.

A retained validation source build repeated the production path on the AMD/Linux appliance without network access. The hardened container passed all 212 tests in 5.33 seconds, safely installed the supplied hash-verified public graphs through the real model manager, and completed the worker self-test in 0.490 seconds. The five-minute input returned 19 turns in 6.634 seconds; the forced five-chunk replay retained 19 turns in 7.015 seconds. The joined current profile completed whisper.cpp Vulkan, sherpa CPU preview, and llama.cpp Vulkan in 2.547/0.321/5.626 seconds—9.199 seconds total. Source, runtimes, models, and caches were read-only during inference, the llama log identifies the Radeon 890M on `Vulkan0`, stderr was empty, and no validation container remained.

The same production engine then processed retained feed 90001 on July 16: 85,984.992 seconds (23.9 hours) in **1,951.971 seconds**, a **0.022701 RTF / 44.05× real-time** result, with 3,893 turns across 96 15-minute chunks. Compared with the retained 5,215-turn Community-1 model output, sherpa covered 91.05% of Community speech, placed 97.62% of its own speech inside Community regions, covered 5,300/5,685 timestamped word midpoints and 765/854 segment midpoints, and produced no duplicate ownership at any of the 95 boundaries. The one zero-turn chunk also had zero Community turns, words, and segments. Best per-chunk label mapping reached 81.17% temporal agreement, but that is neither DER nor human truth; 433 chunk-scoped clusters remain deliberately non-identifying.

A retained validation revision adds an atomic checkpoint after every completed preview chunk. Compatibility requires the exact schema, engine/model/provider/quality/runtime, audio path/size/mtime/duration, chunk geometry, threshold/speaker bounds, and model-file path/size/mtime; corrupt or mismatched state is ignored. The application asks the engine to retain a completed checkpoint, writes the final diarization cache atomically, and removes the checkpoint only after that cache succeeds. A real hardened proof killed the five-minute process after chunk 1/5; its next run printed the reuse of chunk 1, completed the remaining four chunks and 19 turns in 5.7 seconds of new engine work, committed the final cache, and left no checkpoint. The exact source archive was 1,935,360 bytes with SHA-256 `292d43e98bc2ea75313fdbd1a29faaaac038d336999db68c700d0b2e0e0a6a78`; its pure-Python wheel was 241,311 bytes with SHA-256 `8adf20100ad9ea103716a3c289b62fbbd5ee87e240a9a3d8a0e61b31dedfbeae`. All **219 tests passed in 5.77 seconds** with no network, a read-only root/source/runtime, dropped capabilities, `no-new-privileges`, numeric user 950, and bounded PID/memory/tmpfs resources.

## Native whisper.cpp

Build a native Vulkan binary with the upstream flags:

```bash
git clone https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build -DGGML_VULKAN=1
cmake --build build -j --config Release
```

Set `WHISPER_CPP_PATH` to `build/bin/whisper-cli` and `WHISPER_CPP_MODEL_PATH` to the selected GGML model, or put the binary/model in one of the paths listed by `.env-example`. Linux and macOS binaries without an `.exe` suffix are discovered from `PATH`, `tools/whisper.cpp`, and a local `whisper.cpp/build/bin` tree.

Combined archive audio is normally MP3. Before invoking whisper.cpp, the adapter atomically prepares a 16 kHz mono PCM WAV with FFmpeg, reuses a complete interrupted preparation, and deletes it after a successful transcript. This avoids assuming that a particular upstream build includes optional FFmpeg decoding.

## Immutable Linux / containerized whisper.cpp

The container path is opt-in. It is useful for an appliance or immutable host that has a working Vulkan driver and Docker/Podman but should not receive compilers or host libraries. Pull the official image yourself and record what was received:

```bash
docker pull ghcr.io/ggml-org/whisper.cpp:main-vulkan
docker image inspect --format '{{json .RepoDigests}} {{.Id}}' \
  ghcr.io/ggml-org/whisper.cpp:main-vulkan
```

Then configure a local model and the already-present tag:

```dotenv
WHISPER_CPP_CONTAINER_IMAGE="ghcr.io/ggml-org/whisper.cpp:main-vulkan"
WHISPER_CPP_MODEL_PATH="/absolute/path/to/ggml-large-v3-turbo-q5_0.bin"
BROADCASTIFY_CONTAINER_RUNTIME="docker"
WHISPER_CPP_CONTAINER_DEVICE="/dev/dri"
```

The app checks `docker image inspect`; it never pulls an image in the background. A transcription run uses `--network none`, a read-only root filesystem, `no-new-privileges`, no Linux capabilities, a bounded temporary filesystem, the calling UID/GID, the detected render-device group, and exactly three bind mounts: prepared audio read-only, model read-only, and the temporary JSON output directory read/write. Docker/Podman access and `/dev/dri` permissions must already be granted to the account running the app. The app never stores or supplies a sudo password. `WHISPER_CPP_CONTAINER_GROUP_ID` can override render-group detection on a carefully administered host.

The adapter retains sanitized initialization lines such as the selected Vulkan adapter and loaded backend in transcript metadata. Progress is clamped to 0–100 because upstream can report a value above 100 on very short inputs.

## llama.cpp analysis

On Windows x64, leave the local endpoint blank to launch a local server.
A valid `LLAMA_SERVER_PATH`, then `PATH`, then a discovered WinGet install
take precedence over the [optional Vulkan/CPU add-on](guides/windows-setup.md).
An explicit missing path blocks fallback to the add-on. Clear or correct it
first. **Check provider** checks discovery; **Test model** runs the selected
model separately. The [installed-package check](validation/retained-corpus.md#windows-local-report-server-04126)
covers reports and Ask, not whisper.cpp transcription or speaker labels.

The managed local provider discovers `llama-server` from `LLAMA_SERVER_PATH` or `PATH` on every platform. On Linux/macOS it creates a private writable fallback `HOME`, `LLAMA_CACHE`, and `HF_HOME` only when the inherited home is absent or unwritable, which matters for numeric-user containers. `BROADCASTIFY_RUNTIME_DIR` can select that fallback root.

Official release archives often place `llama-server` beside backend and GGML shared libraries. The launcher prepends that sibling directory to `LD_LIBRARY_PATH` on Linux or `DYLD_LIBRARY_PATH` on macOS **only for the llama-server child**. Do not export a llama release directory globally: exact joined AMD testing showed that whisper.cpp can otherwise load llama.cpp's incompatible GGML library first. Windows resolves the release DLLs through the executable directory and receives no Unix loader override.

An existing llama.cpp/Ollama/LM Studio-style loopback server can be used instead: choose the local provider and enter its `/v1` endpoint. This is the recommended container boundary for analysis because the UI can health-check the server and the model process can be supervised independently. The upstream [llama-server documentation](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) describes native and container launches. Expose it only on loopback for this app; do not publish an unauthenticated model endpoint to the LAN.

## Intel/OpenVINO

Use **Settings → Processing → Set up OpenVINO Whisper** on packaged Windows x64
Python 3.12, or `pip install -e ".[openvino]"` in a source environment.
The Windows add-on lives outside the selected interpreter. Its dependency
lock, staging and receipt are distinct from CUDA; a failed install cannot
be selected. The app sets [OpenVINO's process-local opt-out](https://github.com/openvinotoolkit/telemetry)
before loading the runtime. Choose OpenVINO plus AUTO/GPU/NPU and select
**Verify profile** or **Test engine**. That explicit action may download the
selected official OpenVINO Whisper model and then decodes one second of
generated silence through the archive adapter. It proves execution, not radio
accuracy. The general hardware check remains download-free.

The adapter uses INT8 model mappings for Tiny through Large V3 Turbo, including `OpenVINO/distil-whisper-large-v3-int8-ov`. English-suffixed Web UI choices such as `tiny.en` normalize to the same managed model. The current [OpenVINO GenAI documentation](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai.html) lists WhisperPipeline on CPU, GPU, and NPU, and the [2026 release notes](https://docs.openvino.ai/nightly/about-openvino/release-notes-openvino.html) add word-level Whisper timestamps across those devices. OpenVINO 2026.2.1's [NPU Whisper guidance](https://docs.openvino.ai/2026/openvino-workflow-generative/inference-with-genai/inference-with-genai-on-npu.html) says the ordinary Whisper GenAI pipeline works on NPU without NPU-specific pipeline flags, so the app no longer injects the obsolete static-pipeline override.

If the requested accelerator rejects model compilation, initialization retries on CPU. If it compiles but rejects generation, that first chunk retries on CPU and subsequent chunks stay there. The transcript and self-test result record the actual backend, requested device, fallback stage, and bounded first-line reason. The Windows reference machine exposes an AMD CPU and NVIDIA GPU through OpenVINO rather than Intel hardware: AUTO decoded the retained 22.7-second clip in 1.093 seconds; explicit GPU failed at generation and the CPU fallback returned the identical 23 words/3 segments in 1.828 seconds. This validates the contract and fallback, not Intel GPU/NPU performance.

A retained clean-source build also completed a fresh protected loopback Web job from only a retained 60-second MP3, with Hugging Face/Transformers offline flags. CPU pyannote produced 21 turns across two anonymous clusters; OpenVINO CPU produced 14 segments/278 word records; local Gemma retained zero unsupported incidents; one passage, embedding, and daily summary persisted; and the library reached 100% `Ready to review` in 31 seconds. One ASR segment did not overlap a diarization turn, so portable diarization is functional rather than perfect.

A later retained selected-engine test loaded current Tiny English on OpenVINO CPU, completed the real synthetic decode in 1.188 seconds, and reported no fallback.

## Windows ML and ONNX Runtime GenAI

The validated Windows ML functional path is a CPU FP32 Whisper model. The helper uses `Config`, passes a one-item prompt batch to the multimodal processor, keeps one model process alive across archive chunks, and reports the provider parsed from `genai_config.json`. A scalar prompt call is not equivalent for Whisper and caused the formerly misleading `DivideByZeroException`.

Verified Windows publish folders carry the helper and its complete runtime under `windowsml/`. The desktop sets `WINDOWS_ML_HELPER_PATH` for Python children only when the user has not explicitly configured another helper. Managed preparation exports to a staging directory, atomically installs only a complete graph, writes `broadcastify-model.json`, and revalidates selected model/source/provider/precision before execution. An explicit missing selected path does not fall back to an unrelated cache or environment path.

The official ONNX Runtime GenAI fixture transcribed correctly through the persistent helper, proving the decoder contract. The retained low-SNR evidence clip then separated execution from quality: Tiny FP32 returned `[inaudible]`, Tiny INT4 repeated it, multilingual Base captured the core dispatch in **0.212 seconds**, and Small took **0.915 seconds** without materially improving the phrase. Base is the Windows ML starter. **Test engine** uses generated silence and proves only that the selected graph executed; retained radio remains the quality gate.

Both native projects use the current stable Windows App SDK **2.3.1** and BuildTools **10.0.28000.2270**. Current stable NuGet indexes publish—and project restore resolves—`Microsoft.Windows.AI.MachineLearning` and `Microsoft.WindowsAppSDK.ML` **2.1.74**, while the inference helper retains its explicitly tested ONNX Runtime GenAI 0.14.1 contract; see [windows-publish.md](windows-publish.md). Microsoft's current [Windows ML ONNX-version guidance](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/onnx-versions) now confirms **2.1.74**, released July 13, as the supported stable line and maps it to ONNX Runtime **1.24.6**. The **2.4.66-preview** line contains ORT 1.27.1 but is not substituted into the stable validated app. Actual runtime identity plus a selected-model decode remains the readiness gate; package availability alone is not execution proof.

Provider management is explicit and follows Microsoft's [Windows ML execution-provider catalog](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/initialize-execution-providers). As of July 18, 2026, the current [supported-provider table](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers) lists dynamically delivered AMD MIGraphX/VitisAI, Intel OpenVINO, Qualcomm QNN, and NVIDIA TensorRT RTX routes for compatible Windows 11 24H2+ devices, alongside included CPU and legacy DirectML. For the 2.x line it currently records MIGraphX 1.8.57.0, TensorRT RTX 0.0.40.0, OpenVINO 1.8.80.0, QNN 2.2450.47.0, and VitisAI 1.8.63.0 packages. Microsoft explicitly says the current MIGraphX provider is not supported for GenAI scenarios. Catalog status is only detection, provider versions update independently, and each selected provider/model pair still needs a real timed decode. The newer [Windows ML Model Catalog](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/model-catalog/overview) is a good future distribution surface for a published provider-compatible graph, but it does not convert an arbitrary Hugging Face model. These commands respectively inspect, activate only an already-installed provider, or allow Windows to download and register compatible certified providers:

```powershell
$helper = ".\BroadcastifyCli.WindowsML\bin\Release\net10.0-windows10.0.26100.0\win-x64\BroadcastifyCli.WindowsML.exe"
& $helper --providers
& $helper --register-winml --providers
& $helper --ensure-winml --providers
```

`--ensure-winml` is never invoked by ordinary transcription. It can take minutes and changes system-wide provider package state, so it belongs behind an explicit setup/test action. Registration uses ONNX Runtime GenAI's native provider environment; registering only the general C# `OrtEnv` does not make a provider visible to GenAI.

GPU acceleration remains gated. ONNX Runtime GenAI 0.13.1 and 0.14.1 DML Whisper Tiny exports fail at graph capture or a fused DML node. The certified Windows ML TensorRT RTX 1.8.24.0 provider registered and decoded, but rejected 36 attention nodes and took 15.895 seconds for the retained 22.7-second clip while the CPU model took 0.622 seconds after warm caches. A successful decode with provider partitioning is therefore not reported as a validated speed path.

During a retained validation review, read-only provider inspection returned `NvTensorRTRTXExecutionProvider:NotReady`. After the Windows App SDK 2.3.1 migration, current read-only inspection returned uncertified `WebGpuExecutionProvider:NotPresent` and certified installed `NvTensorRTRTXExecutionProvider:NotReady`. No acquisition or system registration was performed in either review.

A retained clean-source build completed the matching fresh protected 60-second Web job after the headless harness received the documented `WINDOWS_ML_HELPER_PATH`. CPU pyannote produced 21 turns/two clusters with zero unlabeled ASR segments; the persistent helper decoded three 28-second-bounded chunks into three segments; local Gemma, one passage/embedding, and a daily summary persisted; and the library reached 100% `Ready to review` in 32 seconds. An immediate resume reported `operation=reused`, repeated no audio/model stage, indexed zero new passages, and completed in about one second of job time.

## macOS and Apple Metal

Metal is a native profile, not a container profile. Build current upstream whisper.cpp and llama.cpp on the Mac that will run them:

```bash
xcode-select --install
git clone https://github.com/ggml-org/whisper.cpp.git
cmake -S whisper.cpp -B whisper.cpp/build -DGGML_METAL=ON
cmake --build whisper.cpp/build --config Release -j

git clone https://github.com/ggml-org/llama.cpp.git
cmake -S llama.cpp -B llama.cpp/build -DGGML_METAL=ON
cmake --build llama.cpp/build --config Release -j --target llama-server
```

Set `WHISPER_CPP_PATH`, `WHISPER_CPP_MODEL_PATH`, and `LLAMA_SERVER_PATH`, choose **Apple Metal**, then run **Verify profile** or **Test engine**. The app accepts Metal only when the native whisper.cpp directory/linkage exposes ggml-metal, and the hardware comparison requires llama.cpp to list a `Metal` device as well. Metal is never offered as a container recovery path because Docker and Podman cannot expose Apple Metal through this adapter. The upstream [whisper.cpp repository](https://github.com/ggml-org/whisper.cpp) also documents optional Core ML encoder acceleration on Apple Silicon; its compiled encoder directory must accompany the matching GGML model. The upstream [llama.cpp repository](https://github.com/ggml-org/llama.cpp) describes Apple Silicon as a first-class Metal target.

If either native backend is absent, Automatic stays on the portable CPU route. pyannote remains a CPU stage because it does not expose a supported Metal backend through this app. No macOS performance claim is made until the exact self-test and a retained radio clip run on real Apple hardware.

## Measured AMD/Vulkan reference

The isolated Linux validation used an AMD Radeon 890M (RADV GFX1150), the official `main-vulkan` whisper.cpp image, and the 77,704,715-byte Tiny English model. The exact app adapter transcribed a 22.7-second retained radio clip in 1.022 seconds, returned one 159-character segment, reported the AMD adapter, and loaded its model on `Vulkan0`.

The separate llama.cpp b9637 Vulkan run used public `ggml-org/gemma-3-1b-it-GGUF:Q4_K_M`: all 27 layers offloaded, the Q4_K model occupied about 762 MiB of Vulkan memory, prompt evaluation reached about 320 tokens/second, and generation reached about 105 tokens/second. These are compatibility measurements, not promises for a 12B production model or other hardware.

No packages, services, or storage configuration were changed on the appliance
host. Image/model hashes and retained limitations are recorded in this document
and the [retained-corpus validation](validation/retained-corpus.md); actionable
follow-up belongs in [GitHub Issues](https://github.com/Naelus/broadcastify-cli/issues).

### AMD ROCm decision

ROCm is now a credible optional path on this APU, but it is not the NAS default. AMD's [ROCm 7.2 Ryzen Linux matrix](https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-7.2/docs/compatibility/compatibilityryz/native_linux/native_linux_compatibility.html) officially includes gfx1150 / Ryzen AI 9 HX 370 and 375, but lists only Ubuntu 24.04.3—with preliminary installer support—and officially validates PyTorch FP16. This appliance is TrueNAS on Debian 12/kernel 6.12.15, so its host OS is outside that matrix even though `/dev/kfd` and the render device are present.

The official [llama.cpp ROCm container](https://github.com/ggml-org/llama.cpp/blob/master/docs/docker.md) was tested without installing a host runtime. Digest `sha256:8297aeed915daed3679a5c2e658f2ff94427f6b7f2b0b71f60c156183324e9ea` expanded to **25,064,652,994 bytes** and detected `ROCm0: AMD Radeon 890M Graphics`, gfx1150, with shared-memory capacity. On the retained 806,058,240-byte Gemma 3 1B `Q4_K_M` model, current ROCm build 10066 measured **1,744.65 prompt tokens/s** and **69.65 generated tokens/s**. The already-validated Vulkan build 9637 measured the same prompt/generation shapes at **2,933.79** and **79.48 tokens/s**. The builds are not identical, so these numbers are a machine-specific decision measurement rather than a universal backend ranking; on this NAS Vulkan was about 68% faster for prompt processing and 14% faster for generation while using a much smaller deployment surface.

The recommendation is therefore Vulkan for whisper.cpp and llama.cpp on this NAS, sherpa or Community-1 on CPU for diarization, and ROCm only as an expert alternative on an AMD-supported OS or when a particular model/backend benchmark wins. ROCm detection does not imply that diarization uses ROCm, and the app never installs a host ROCm stack in the background. The 25.1 GB test image was removed and no validation container remains.

A retained validation source build was later archived at SHA-256 `d6d770a150a322bdd9435b67aff3e61412660456ceb4233c424570a10c7d676e` and independently extracted in a fresh user-owned path. Its cheap diagnostics saw the Vulkan runtime, cached Community-1 model, and llama.cpp Vulkan device but correctly left the profile configured/unverified. The three explicit proofs then completed whisper.cpp Vulkan ASR in 4.413 seconds, CPU Community-1 diarization in 4.221 seconds, and Gemma 3 1B `Q4_K_M` Vulkan generation in 5.622 seconds. A protected loopback analysis job completed in 1.413 seconds, and the retained source passed all 163 tests in 3.82 seconds inside the immutable runtime boundary.

A retained validation source build was then hash-verified and extracted in another fresh path. Its one-action profile verifier completed whisper.cpp Vulkan in **4.578 seconds**, tokenless cached Community-1 CPU in **10.595 seconds**, and Gemma 3 1B `Q4_K_M` llama.cpp Vulkan in **10.645 seconds**, **27.886 seconds total**. The llama log identifies `Vulkan0 : AMD Radeon 890M Graphics (RADV GFX1150)`. The exact source passed all **171 tests in 5.90 seconds** with networking disabled, read-only source/root, dropped capabilities, `no-new-privileges`, numeric user 950, and only the existing render device/group. No validation container remained.

A retained validation source build was archived at SHA-256 `56b1ad6f1d92ed3b79cce24a623cecb38c1caf683b242a9872f4f2a108a0b976`, matched after transfer, and extracted into a fresh path. The hardened container passed all **172 tests in 5.04 seconds**. Its warm-cache joined rerun completed whisper.cpp Vulkan in **3.677 seconds**, Community-1 CPU in **2.783 seconds**, and Gemma 3 1B `Q4_K_M` llama.cpp Vulkan in **2.559 seconds**, **9.960 seconds total**. The source/root stayed read-only, networking was disabled, the llama log again identifies `Vulkan0 : AMD Radeon 890M Graphics (RADV GFX1150)`, and no container remained. These generated-input timings prove execution and integration; they are not day-long throughput measurements.

A retained validation source build was archived at SHA-256 `675336ce85ea8bfc5f6cc9b577876a2cacda9e9b65dfd370ea1238252769ccd8`, matched after transfer, and extracted into a fresh path. All **194 tests passed in 5.02 seconds** in the hardened container. Current model identity rejected the older full-precision Tiny file instead of treating it as the selected Q5_1 asset. The official 32,166,155-byte Q5_1 file from `ggerganov/whisper.cpp` revision `5359861` matched published LFS SHA-256 `c77c5766f1cef09b6b7d47f21b546cbddd4157886b3b5d6d4f709e91e66c7c2b`; the subsequent network-disabled joined proof completed whisper.cpp Vulkan in **2.314 seconds**, Community-1 CPU in **3.031 seconds**, and Gemma 3 1B `Q4_K_M` llama.cpp Vulkan in **5.548 seconds**, **11.817 seconds total**. The root/source and runtime/model/cache mounts stayed read-only, only a dedicated work/log directory was writable, the container received only the Radeon render node/group, the llama log records `Vulkan0`, and no container remained. These generated-input timings prove execution and integration; they are not day-long throughput measurements.

### Joined current-worker measurement

The retained current source was placed in a fresh isolated clone. Because the TrueNAS home and `/tmp` mounts are deliberately `noexec`, Python 3.12 CPU wheels were built inside the already-recorded Vulkan image and stored in user-writable executable `/var/tmp`; no host package or mount setting changed. The resulting image/runtime combination passed 113 tests with networking disabled.

The headless Web harness established the real loopback cookie/action-token session and posted a fresh `continue-local` job for 30 seconds of retained radio with `--network none`. No Hugging Face token was supplied: the complete cached Community-1 model loaded, CPU pyannote completed five turns, whisper.cpp retained `cpu` plus `vulkan` availability and explicit `using Vulkan0 backend` evidence for AMD Radeon 890M, and the 1B Q4 Gemma server detected the same Vulkan device. One passage, one embedding, and one daily summary persisted; the final state was Ready to review with zero invented incidents. Container time was 15.139 seconds. The root filesystem was read-only, all capabilities were dropped, `no-new-privileges` and PID limit 1024 were set, and the completed container was removed.

### Bounded all-CPU measurement

A retained validation revision passed 119 tests in the immutable image, then ran the same protected Web job with no `/dev/dri` device and no supplemental render groups. whisper.cpp was explicitly selected as CPU and retained `ggml_vulkan: No devices found`; pyannote ran on CPU; llama.cpp listed only the Ryzen CPU, loaded the cached 1B Q4 model in about 0.645 seconds, and generated around 56-72 tokens/second.

The fresh 30-second workflow completed in 21.282 seconds, persisted one segment, five speaker turns, one evidence-backed incident, one passage/embedding, and one daily summary, and ended Ready to review. The local model's two unsupported daily briefs were rejected by the incident-ID/count grounding gate; the stored deterministic brief contains only the cited report. The container used a read-only root, network `none`, numeric user 950, dropped all capabilities, `no-new-privileges`, PID limit 1024, no token, and an empty device list. Full-day CPU throughput remains unmeasured and is not scheduled as general benchmark work.
