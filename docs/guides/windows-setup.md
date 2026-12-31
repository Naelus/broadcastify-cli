# Windows setup and first run

The reference Windows experience is a native x64 WinUI 3 application on .NET
10 and Windows App SDK 2.3.1. The main shell keeps its Windows 10 version 1809
(10.0.17763) minimum for the desktop surface. The optional Windows ML helper
targets Windows 11 24H2 (10.0.26100), so selecting Windows ML requires that
newer Windows platform while the rest of the shell retains the older minimum.

## Install a release

Download `BroadcastifyDesktop-<version>-win-x64-setup.exe` from
[GitHub Releases](https://github.com/Naelus/broadcastify-cli/releases) and run
it. The installer is per-user by default and creates a Start-menu shortcut; a
desktop shortcut is optional.

The package includes:

- the self-contained WinUI application and Windows ML helper;
- embedded Python 3.12 and the application worker;
- FFmpeg and FFprobe;
- Windows ML model-build dependencies;
- portable Qwen3-ASR and Sherpa ONNX speaker runtimes; and
- a verified bootstrap, application wheel, and fully hashed dependency lock for
  an optional managed NVIDIA CUDA audio runtime.

It deliberately does not put multi-gigabyte models, llama.cpp, PyTorch, or CUDA
wheels into the base installer. Their acquisition remains explicit. The
portable CPU profile works without a system Python installation. The packaged
NVIDIA path can install its own isolated Python, CUDA PyTorch, faster-whisper,
and Community-1 dependencies without a source checkout or separate virtual
environment. Local reports and transcription have separate runtimes.

For a clean machine without a local report server, choose the local provider
under **Settings → Analysis & AI**, leave the endpoint empty, and click
**Set up local reports**. The optional [llama.cpp b9982 Windows x64 release](https://github.com/ggml-org/llama.cpp/releases/tag/b9982)
downloads 31.4 MiB and installs about 85 MiB in managed storage, plus the
resumable download cache. Setup verifies the ZIP and only installs the
server and its pinned CPU/Vulkan libraries. It checks the build without
starting a listener. Cancel and retry to resume. If files are damaged or
unexpected libraries are present, the app refuses that copy instead of
executing it or replacing it. Existing server paths and system installations
take precedence. Skip setup if you already have a working server.

Use **Check provider** to confirm the server path and **Test model** to
run a synthetic prompt. The first explicit model test may fetch large
weights. Setup does not select an engine,
model, driver, provider or Python environment. A server that starts is not
proof of GPU offload or model accuracy. This package is for reports and Ask;
Vulkan speech recognition still requires a separately configured whisper.cpp
build. See [hardware backends](../hardware-backends.md).

For OpenVINO, use **Settings → Processing → Set up OpenVINO Whisper**. This
optional add-on for the bundled or managed Windows x64 Python 3.12 installs
four hash-pinned wheels (about 94 MB to download and 280 MB installed,
plus the resumable cache). It does not replace Python, CUDA or the selected
archive engine. Cancel and retry to resume. The app opts out of OpenVINO
telemetry for setup and use. The add-on is retained across updates and
uninstall, separate from the application binaries.

Select OpenVINO and use **Test engine** to check a device. This separate
step may download the selected model. An add-on installation verifies the
Whisper runtime, not GPU compatibility or recognition accuracy. If the device
rejects a model at startup or generation the app reports CPU fallback.
External Python installations should use their own compatible packages.

For CUDA faster-whisper or Community-1, choose **Settings → Processing → Packaged
CUDA runtime → Install runtime**. The confirmation discloses the persistent
storage path, approximately 5.9 GB of installed storage, package sources, and
licenses. The app verifies its bundled bootstrap, application wheel, and locked
requirements before use; uv then accepts only binary wheels whose hashes match
the lock. Cancellation kills the worker tree but retains the partial environment
and download cache, so **Resume install** continues safely. After installation,
the app selects the managed `python.exe`; restart and run **Verify profile**.

Advanced users can still select another compatible `python.exe` under
**Settings → Processing → Optional Python runtime**. The saved path is validated
on the next app start; an invalid environment falls back to the bundled portable
runtime with a visible warning. `BROADCASTIFY_PYTHON` remains the headless
equivalent. Archive jobs load the selected local audio stack before contacting
Broadcastify, so a missing dependency or model cannot spend archive requests
before failing.

The current installer is unsigned. Windows can show an unknown-publisher or
SmartScreen warning until code signing is configured. Starting trusted-LAN
sharing from a newly installed path can also cause a one-time Windows Firewall
prompt for the bundled Python executable.

## Windows startup and schedule recovery

An interactive install shows a dedicated **Start Broadcastify Desktop when I
sign in** choice before files are copied. It is visibly enabled by default, not
silently added. The same per-user choice is available later under **Settings →
Setup**. A login launch checks setup and schedules, then minimizes the window
when unattended processing is ready. If the Broadcastify login or selected
Community-1 model access is not configured, the window stays visible and
prompts the user to open Credentials; scheduled jobs wait until that setup is
ready.

When enabled, Windows Task Scheduler owns the desktop process independently of
the installer or coding terminal. Its small headless host waits for the desktop
process and explicitly retries a failure up to three times, one minute apart,
while this user is signed in. We observed that Task Scheduler's failure policy
alone did not restart a process that exited nonzero after starting successfully,
so the host handles that boundary directly. There is no task time limit or
stored Windows password. The existing login preference migrates automatically;
the old Run entry is removed to avoid duplicate launches. Normal window close
leaves the per-user background worker available. Use its explicit pause or
quit control to stop processing. This is an interactive desktop task, so it
does not process before sign-in or after sign-out.

In **System activity → Operational alerts**, enable Windows notifications to
receive generic local notices about new reports, requested jobs, failures,
45 minutes without job progress or two consecutive failed connection checks.
Quiet hours (10 PM–7 AM local time) are on by default. Enabling alerts starts
with a fresh baseline and does not replay history. System notification delivery
also depends on Windows settings. The web app's separate **Alerts** choice
applies only to that browser while the page is open. It uses the Windows job
history, not an independent schedule. Neither channel forwards clips, names,
model output, paths or raw error text.

After pairing a storage host, open **System activity → Archive care → Check
library**. **Verify NAS backups** checks finished results; **Verify originals
outside window** separately reads and compares the raw blocks outside the
selected local window. Both machines must support the latter check. Neither
action removes working copies. See [recovery rules](../reference/storage-and-resume.md#archive-care).

`lifecycle.log` in the working data directory records starts, normal closes and
managed exceptions independently of the activity log. A start without a prior
close indicates an abrupt stop; it does not identify the terminating process.

Silent installation is deliberately opt-in: without custom flags it neither
adds startup on a fresh install nor launches the app, and an upgrade preserves
an existing startup preference. The recommended unattended install is:

```powershell
.\BroadcastifyDesktop-<version>-win-x64-setup.exe `
  /VERYSILENT /SUPPRESSMSGBOXES /NORESTART `
  /ENABLESTARTUP /LAUNCHAFTERINSTALL
```

`/ENABLESTARTUP` registers the current-user login launch.
`/DISABLESTARTUP` explicitly removes it. `/LAUNCHAFTERINSTALL` launches the app
after silent setup with the account-readiness prompt enabled.

At every app start, a schedule left running by an interrupted process is
released from its stale lease, deferred for one minute so an orphaned worker
cannot collide, and then reclaimed. The same recent date range is submitted,
but retained archive blocks, atomic combined audio, transcripts, diarization
chunks, and analysis windows are reused instead of repeated. An explicit user
cancel remains a cancel rather than an automatic restart.

## Credentials

Choose **Credentials** in the bottom-left navigation:

- Broadcastify username/password are stored in Windows Credential Locker for
  the current Windows account.
- A Hugging Face read token is stored in its own Credential Locker entry.
- Saved secrets are never pre-filled. The UI shows only the username and a
  short password/token prefix so the user can identify the selected credential.
- Saved values are supplied to foreground and scheduled worker processes
  without being written to ordinary settings or job JSON.

The app performs the same login-page preflight and same-site redirect sequence
as the website. Broadcastify uses HTTP 302 redirects for both successful and
rejected form submissions, so the app verifies the premium session cookie
instead of treating the status code itself as the result.

Use a Hugging Face **read** token. The page links directly to the
[token settings](https://huggingface.co/settings/tokens),
[token documentation](https://huggingface.co/docs/hub/en/security-tokens), and
[Community-1 terms](https://huggingface.co/pyannote/speaker-diarization-community-1).
A token is needed only for the first gated Community-1 download; a complete
model cache can later run offline.

## First-run workflow

1. Open **Credentials** and sign in through the Broadcastify website session.
2. Open **Settings → Setup**. The overview distinguishes detected,
   configured, and execution-verified stages.
3. Choose the hardware profile. The packaged portable paths are available on
   a clean machine. For NVIDIA CUDA, use the adjacent packaged-runtime card to
   install or resume the optional accelerator dependencies.
4. Use **Verify profile**. It runs generated-input transcription, speaker
   labeling, and analysis without consuming Broadcastify archive quota.
5. Open **New archive**, find a feed, select an inclusive date range, and keep
   combination enabled for transcription or speaker labels.
6. Use **Local library** to continue interrupted or partially processed days.
   **Improve speakers** can replace preview labels without repeating ASR.
7. Use **Review & Ask** for evidence clips, daily/weekly briefs, and range
   questions. Use **Area watch** for radius discovery and regional leads.

Desktop schedules run while the desktop application is open; the default
current-user startup option keeps it available after Windows sign-in. Use the
managed Web/TrueNAS service when a continuously supervised, headless schedule
is required.

## Data, upgrades, and uninstall

The installed application uses:

- program files: `%LOCALAPPDATA%\Programs\Broadcastify Desktop`
- settings, quota ledger, logs, and managed models:
  `%LOCALAPPDATA%\Broadcastify Desktop`
- managed accelerator environments and their resumable wheel cache:
  `%LOCALAPPDATA%\Broadcastify Desktop\managed-runtimes`
- default installed library:
  `%LOCALAPPDATA%\Broadcastify Desktop\archives`

Upgrades use a stable installer identity. Uninstall removes the application
runtime but intentionally never removes the data directory. A source build now
persists its library as an absolute path. When upgrading an older source build
whose setting was the relative value `archives`, the installed app can
reconnect to a valid previous library recorded in its own activity history and
then persists that absolute location.

See [storage and resume](../reference/storage-and-resume.md) before moving a
library.

## Build from source

Source development still uses Python 3.12, FFmpeg, the .NET 10 SDK, and the
desired optional inference backends. The tested NVIDIA environment is:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.11.0+cu128 torchaudio==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -e ".[transcription,analysis,dev]"
dotnet build .\BroadcastifyCli.WinUI\BroadcastifyCli.WinUI.csproj -c Release
& ".\BroadcastifyCli.WinUI\bin\Release\net10.0-windows10.0.26100.0\win-x64\Broadcastify Desktop.exe"
```

Optional dependency groups include `qwen`, `portable-diarization`, `openvino`,
and `windowsml`.

## Build an installer

Install the pinned Inno Setup compiler once, then build:

```powershell
.\scripts\install_inno_setup.ps1
.\scripts\build_windows_installer.ps1
```

The public artifact is written to
`dist\windows\BroadcastifyDesktop-<version>-win-x64-setup.exe`. Verified Python
and FFmpeg archives plus an exact Python dependency constraints file make the
portable runtime repeatable. The optional CUDA environment additionally uses
`installer/windows-managed-cuda-lock.txt`, whose direct Windows CUDA Torch
wheels and every transitive dependency carry SHA-256 hashes. Tagged `v*` pushes
run the Windows release workflow and attach this asset to the existing GitHub
release.

For a private local build only:

```powershell
.\scripts\build_windows_installer.ps1 -BundleLocalEnv
```

This copies the ignored `.env` as plaintext into that private application
runtime under `dist\windows-private`. Never distribute a private installer.
Public builds reject an unexpected `broadcastify-desktop.env`, and a public
upgrade deletes a stale copy left by an earlier private installation.
