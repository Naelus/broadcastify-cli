# UI and platform decisions

## Why WinUI 3 on Windows

WinUI 3 is the native Windows reference because this was a new application, not
an existing WinForms codebase. It provides current Fluent controls, DPI behavior,
Windows App SDK lifecycle, media integration, and modern navigation while
remaining a native desktop application rather than a hosted browser shell.

WinForms remains a supported and productive framework, but it would optimize for
implementation simplicity over the contemporary native layout/navigation model
this application needs. WPF would also be viable, but WinUI is Microsoft's
current direction for new native Windows applications.

The desktop remains an unpackaged x64 executable rather than MSIX, but its
per-user Inno Setup release is now a complete portable application runtime:
self-contained WinUI, embedded Python worker, FFmpeg, Windows ML helper, and
portable inference dependencies. Models and optional heavyweight accelerator
stacks remain explicit. See [Windows publish](../windows-publish.md).

## Why a separate browser companion

The Python backend already owns acquisition, processing, persistence, and
analysis. A responsive browser client provides the same Library, New Archive,
Review, Area Watch, and Settings contract on Linux, macOS, TrueNAS, and Windows
without pretending WinUI is portable.

This keeps platform roles clear:

- WinUI is the polished Windows shell.
- The browser UI is the cross-platform and headless/NAS surface.
- The CLI is the automation and diagnostic surface.

The browser does not replace the native app on Windows, and WinUI does not force
other platforms into a Windows abstraction.

## Navigation model

Both UIs are task-oriented rather than one long scrolling form:

- **Local Library** for retained state and continuation
- **New Archive** for discovery and acquisition
- **Review & Ask** for incidents, clips, summaries, and questions
- **Area Watch** for profiles, queues, and regional leads
- **Credentials** for encrypted Broadcastify and Hugging Face access
- **Settings** for Setup, Processing, and Analysis & AI

Master/detail layouts keep a bounded list and one selected evidence package
visible. Generated prose is secondary to coverage and citations.

## Desktop edge docking and responsive layout

The Windows title bar exposes an explicit **Pin** menu with left and right
choices. Pinning registers the window as a Windows AppBar instead of merely
moving it: the shell reserves that monitor edge so editors and terminals do not
cover a continuing archive/catch-up status surface. A pinned window is full
height, starts at 600 logical pixels, has a dedicated inner resize edge, and
uses one-click **Unpin**. Right-clicking the pinned control changes sides.

The user's side, logical width, and target monitor are persisted in ordinary
desktop settings. Floating bounds and the prior maximized state are retained
separately, normalized into an available monitor work area, and restored only
after the AppBar is removed. An upgrade never treats a pinned rectangle as the
next floating rectangle.

Pinned mode intentionally has one visual frame: Windows title-bar, minimize,
maximize, resize, rounded-corner, and outer-border treatments are disabled;
the application draws a one-pixel theme-aware border only on the inner desktop
edge. The inner edge provides a ten-pixel horizontal-resize pointer target.
Pointer capture keeps the drag continuous outside the visual grip. The AppBar
reservation is released during the drag, then atomically reclaimed at the
bounded logical width when capture ends or is lost. Active and inactive states
remain visually distinct in both light and dark themes.

Closing or crashing the process removes the live AppBar reservation; the next
launch safely registers it again. Explorer/taskbar restarts, DPI changes,
display changes, and work-area changes also re-negotiate the reservation. A
saved monitor that is no longer present falls back to the nearest available
monitor rather than placing the window off-screen.

At narrow or pinned widths, navigation becomes minimal and the main two-column
surfaces stack vertically. Library master/detail, archive setup, review/chat,
Area Watch, credentials, About, and the persistent job status remain reachable
without horizontal page scrolling. Lists, transcript/activity text, long
dialogs, and flyouts retain reachable vertical scrolling at the minimum pinned
width and short-window boundary. Docking does not pause the worker or change
archive, transcript, database, schedule, quota, or credential storage.

## Local and LAN hosting

The browser binds to loopback by default. Explicit private/link-local binding or
`0.0.0.0` enables trusted-LAN access. Anyone who can reach that listener can
receive a session and read retained transcripts/audio or start supported jobs;
the cookie/action-token and same-origin checks are CSRF/session controls, not
user authentication.

LAN mode is therefore appropriate only for a trusted network. It must not be
port-forwarded or publicly proxied without real authentication and TLS. See
[Web UI](../web-ui.md).

## Current portability boundary

Real Windows, Linux, and TrueNAS paths are validated. Apple Metal support is
implemented but a real Mac workflow and cross-platform keychain integration are
not current priorities. The standalone Windows installer and explicit managed
CUDA runtime are validated. OpenVINO is a separate opt-in add-on, so installing
it cannot select a new interpreter for existing jobs. Windows can also
install a verified llama.cpp Vulkan/CPU fallback for local analysis without
replacing an existing server. The separate Vulkan speech runtime and release
signing remain open.
