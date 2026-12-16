# TrueNAS Apps deployment

## Release image

The `TrueNAS container release` GitHub Actions workflow runs for every `v*`
release tag and can also package a selected committed source ref manually for
`linux/amd64`. It runs the full offline Python regression suite with FFmpeg,
scans application files for private data, and embeds the exact 40-character source
commit in the OCI metadata and runtime environment. Before publishing, it boots
the actual image without network access, as an unprivileged user with a read-only
root filesystem and a temporary data mount. The check exercises protected HTTP
actions, a real diagnostics worker, native runtime loading, SIGTERM shutdown,
and retained SQLite/audio integrity. It publishes both an
immutable `VERSION-SHORTCOMMIT` tag and the corresponding version tag to:

```text
ghcr.io/naelus/radio-archive-intelligence
```

Use the immutable tag in the managed TrueNAS custom app. Update the existing
app's image only; retain its compose settings and the `/data` host mount so
archives, transcripts, account sessions, quotas, schedules, and checkpoints
survive the deployment.

Publishing a repository release makes the image available; it does not change
the image selected by an existing TrueNAS App. Select the new immutable tag in
that App and verify its healthy state and About/source commit after redeploying.
Published version tags cannot be replaced by rerunning the workflow.

Keep `pull_policy: missing` with that immutable tag. TrueNAS will fetch the
newly selected release when it is not already local, then reuse the exact local
image on ordinary restarts. `pull_policy: never` is appropriate only when an
operator has already loaded a locally built image; it otherwise leaves the App
stopped when a new registry tag is selected. Do not use a moving tag with this
policy.

Use the supported **Apps → Discover Apps → Install via YAML** path for a
permanent NAS-hosted browser UI. TrueNAS 25.04 uses a Docker-backed Apps
service; this is separate from its experimental LXC **Containers** feature.

The app has two deliberately separate layers:

- a replaceable, commit-labeled application image;
- one host-path dataset containing archives, transcripts, SQLite evidence,
  model caches, runtime state, and the ignored private `.env`.

Replacing or rolling back the image therefore does not delete the library.
TrueNAS recommends host-path datasets instead of ixVolumes for production data
that needs ordinary backup and snapshot handling.

## Optional primary archive and speaker slot

Set the private URL of the paired storage app under **Processing → Primary
NAS archive** on Windows. Pair the NAS to the Windows processing host before
enabling [the compose overlay](primary.example.yaml). Keep provider credentials
and all automatic acquisition on the processing host. Do not publish the
desktop or the speaker spool through any tunnel.

Stage a **separate local dataset directory** and database; verify source,
combined audio, manifest, text and transcript hashes as the application user
before switching the web service's output and database paths. Preserve the
original dataset and desktop working copy. Start journal replay at a verified
baseline or leave it unset to replay all completed changes. Check System
Activity and test playback and a new result before considering any cleanup.

For optional speaker inference mount a matching CPU-only Python runtime
(pyannote.audio 4.0.7, Torch 2.11 CPU) and the approved cached Community-1
model snapshots read-only. The spool must be a separate private directory
writable by the app UID. The worker has no network access. The web process
accepts bounded work solely from the processing host on the direct LAN.
Without this worker, leave the speaker toggle off. Primary storage works
independently of speaker inference.

## 1. Create persistent storage

Create a dataset such as `ssd_pool/radio-archive`, then grant the selected app
UID/GID modify access. Its intended layout is:

```text
/mnt/ssd_pool/radio-archive/
  .env                         # optional, mode 0600; never put in the image
  archive-quota.sqlite3        # installation-local rolling request ledger
  archives/
  models/
    llama/
    speaker-diarization/
    whisper/
  runtime/
```

The Web app creates missing subdirectories but never deletes retained archives
when it starts. Snapshot or replicate this dataset like other important data.
The request ledger remains with this App across image replacement and mints one
stable installation identity; do not share or copy it to another installation.

## 2. Build or publish the immutable image

Build from a clean Git commit so ignored credentials and local archives are not
part of the context:

```bash
git archive --format=tar --prefix=radio-archive/ COMMIT > source.tar
mkdir build && tar -xf source.tar -C build --strip-components=1
docker build \
  --file build/deploy/truenas/Dockerfile \
  --build-arg SOURCE_COMMIT=COMMIT \
  --tag radio-archive-intelligence:COMMIT \
  build
```

The image combines the official Vulkan builds of whisper.cpp and llama.cpp
with the Python Web/worker package and the portable sherpa-onnx CPU speaker
preview. Community-1 and faster-whisper are intentionally not baked into this
NAS image; their much larger Python/Torch stack remains an optional future
variant. The Dockerfile pins both official base-image digests; changing those
pins requires the same packaged-runtime checks as an application change.

The Compose definition advertises the exact installed pipeline as the Web
app's Automatic preset: Base English Q5_1 through whisper.cpp/Vulkan with the
pinned Silero VAD speech detector, portable sherpa-onnx speakers on CPU, and
the configured local llama.cpp model. VAD bounds sparse radio traffic to
detected speech regions of at most 25 seconds and previous-text conditioning is
disabled, preventing quiet hours from collapsing into repeated Whisper output.
This is both a browser default and a server-side compatibility boundary, so a
tab that was opened before an App upgrade cannot accidentally request the
absent PyTorch/Community-1 stack. Selecting an explicit named or custom profile
still wins. The sidebar reports **Trusted LAN** from the live bootstrap scope
rather than displaying a static loopback label.

A registry-hosted image works too. A local image is sufficient when the image
is built on the TrueNAS host before installing the Custom App.

## 3. Install through TrueNAS Apps

Copy `compose.example.yaml`, replace every uppercase placeholder, and submit it
through **Apps → Discover Apps → more menu → Install via YAML**. Use:

- the exact commit tag from the image build;
- the numeric app UID/GID that owns the host-path dataset;
- the host `render` group ID and `/dev/dri/renderD128` for AMD Vulkan;
- one private IP assigned to the TrueNAS host;
- an unused host port;
- the master's IANA timezone (`America/Chicago` for this deployment) in
  `APP_TIMEZONE`, so date boundaries and schedules agree across nodes;
- the absolute dataset mount path.

The example uses TrueNAS-supported host networking so one-hop UDP
broadcast/multicast discovery reaches the App. Docker port mapping cannot
reliably deliver those packets into a private App network. The HTTP server
still binds only the selected private TrueNAS address; discovery alone listens
on UDP `48765`. The container runs without added Linux capabilities, with
`no-new-privileges`, a read-only root filesystem, and only `/data` writable.

The example also makes this App a read-only archive seed. It listens for
one-hop discovery on UDP `48765`, advertises the reachable
`http://TRUENAS_LAN_IP:8765` address, and serves only original source blocks
from the persistent dataset. Other app instances ask this node before using a
Broadcastify archive request. It also coordinates one renewable upstream
producer per quota-scope/feed/day; followers can copy blocks from any peer as
they appear and verify the completed producer manifest. Queue state is
transient and cannot upload archives or start remote jobs. Explicitly
configuring the NAS URL in each client remains the reliable fallback across
firewalls, VLANs, or Wi-Fi client isolation.

To limit archive reuse to clients with the same private value, add
`BROADCASTIFY_LAN_SYNC_KEY` to the dataset `.env` and every participating
client. This is an optional LAN access check, not encrypted transport. Do not
expose the service publicly. The complete protocol and data boundary are in
[Trusted-LAN archive reuse](../../docs/lan-archive-sync.md).

## Trusted-LAN boundary

LAN mode is an explicit opt-in. Anyone who can reach the published address can
open the page and receive a fresh session cookie/token, then read retained
transcripts and audio and start supported jobs. Same-origin checks, the random
action token, path containment, CSP, and quota controls still apply, but this
is not user authentication.

Use it only on a trusted LAN. Do not port-forward the port, attach it to a
public reverse proxy, or expose it through a public tunnel without adding a
real authentication/TLS layer.

Relevant TrueNAS guidance:

- [Installing Custom Apps](https://apps.truenas.com/managing-apps/installing-custom-apps/)
- [App storage](https://apps.truenas.com/getting-started/app-storage/)

## Validated reference deployment

On July 18, 2026, a retained validation revision was built from pinned official
whisper.cpp/llama.cpp Vulkan image digests and installed through the TrueNAS
25.04 Apps API as `radio-archive-intelligence`. The App runs as numeric user
950 with only render group 107/device `renderD128`, publishes
`10.200.1.227:8765`, and mounts `ssd_pool/radio-archive` at `/data`.

A separate Windows client reached the LAN root, trusted-LAN health, protected
bootstrap, diagnostics, and job API without an SSH tunnel. Diagnostics found
the Radeon 890M as `Vulkan0`; the installed Automatic profile is Base English
Q5_1 plus Silero VAD on whisper.cpp/Vulkan, sherpa-onnx speakers on CPU, and
Gemma through llama.cpp/Vulkan. The final image ID is
`sha256:d45d4fd56e072648923c29ca61918fd4262bd4d6e7140654b260df9c5aee7a3e`
and its OCI revision matches the source commit.

Its 2,088,960-byte source archive matched SHA-256
`3b2ba6b681b8df744407dcc33d98e20f97464e9e75e6a5be7af5e85d984d62e8`
after transfer. The final TrueNAS-managed update retained all 462 existing
feed-90001 files and the exact 10,989,568-byte SQLite store at SHA-256
`bfe6fdf7b64b9e24c4ed2614336e9c2687de94ded1b4b1a1e7ea4da375a285a6`.
Feed 90001 retained 2,440,783,509 bytes across the deployment. The explicitly
requested post-update I864 export then added one 101,312-byte evidence clip;
the database remained byte-for-byte unchanged and passed its integrity check.

Database reads rebase stale absolute Windows/Linux audio, transcript, and
manifest paths to the conventional library layout beside the database. A
same-hash reimport persists the new paths without rebuilding derived evidence.
The live I864 browser action played retained audio and downloaded
`90001_2026-07-16_I864_64701450-64726650.mp3`; both copies match SHA-256
`c7ae78be5c68972508fae8eb1f033ed34a54270b27b89c7176654269fb7c4ad9`.
The Windows originals were copied, not moved or removed.

On July 20, 2026, a retained validation revision added the read-only trusted-LAN
archive node to this managed App. TrueNAS host networking carries one-hop UDP
discovery while the Web listener and health probe remain bound to the selected
private address. The healthy image ID is
`sha256:33f6cc9c5efd94adafb6dbad7ad344e84c7f3007a4fe48cd8cf2f343b3f206c6`;
its OCI revision matches the source commit.

A Windows client with no configured peer URL discovered the App and copied all
48 July 16 feed-90001 source blocks, 178,944,000 bytes, with size and SHA-256
verification, zero conflicts/failures, and no website request. Its repeat run
reused all 48 local blocks and copied zero bytes. The managed update preserved
all 463 feed-90001 files and 2,440,884,821 bytes. The 10,989,568-byte SQLite
store retained SHA-256
`bfe6fdf7b64b9e24c4ed2614336e9c2687de94ded1b4b1a1e7ea4da375a285a6`
and passed `PRAGMA integrity_check`.

A retained validation revision then made current-day manifests rolling and prioritized
the newest completed plus immediately previous archive tracks. The managed App
runs image ID
`sha256:f171e853c84ef5c755cc6088519a0564a21857f84b1b3c214b7d736f87b9082a`
with matching OCI revision, zero restarts, no OOM kill, and the explicit
300-second rolling-result setting. A media-free live proof published the two
retained July 20 blocks under an isolated quota scope; a fresh Windows follower
copied and SHA-256-verified both blocks / 7,456,000 bytes, reported
`rolling=true`, and made zero website requests.

The rollout retained all 465 feed-90001 files / 2,448,340,821 bytes. The
10,989,568-byte SQLite store remained byte-for-byte identical at SHA-256
`bfe6fdf7b64b9e24c4ed2614336e9c2687de94ded1b4b1a1e7ea4da375a285a6`
and still reports `PRAGMA integrity_check = ok`.
