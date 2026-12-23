import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from xml.etree import ElementTree

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _scratch_job(project: Path, action: str) -> None:
    scripts = project / "scripts"
    scripts.mkdir()
    shutil.copy(ROOT / "scripts" / "with_scratch.ps1", scripts)
    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference = 'Stop'\n" + action + "\nWrite-Output 'completed'",
        ],
        cwd=project,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(os.name != "nt", reason="Windows packaging")
def test_only_current_scratch_is_released_on_success_and_failure(tmp_path: Path) -> None:
    protected = [
        tmp_path / name
        for name in (
            "archives/day.mp3", ".tmp/backup.sqlite3", ".tmp/perf107/model.gguf",
            ".tmp/windows-installer/1.2.3/app/existing.exe", ".tmp/installer-cache/tool.zip",
        )
    ]
    for path in protected:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"keep")
    _scratch_job(tmp_path, r"""
        & .\scripts\with_scratch.ps1 installer {
            param($work)
            $app = New-Item -ItemType Directory -Path (Join-Path $work "app")
            $file = New-Item -ItemType File -Path (Join-Path $app.FullName "payload")
            Copy-Item -LiteralPath $file.FullName -Destination .\setup.exe
        }
        $release = [Threading.CancellationTokenSource]::new()
        try {
            & .\scripts\with_scratch.ps1 benchmark {
                param($work)
                New-Item -ItemType File -Path (Join-Path $work "model.gguf")
                # The GPU process can release its DLL just after the probe exits.
                $dll = New-Item -ItemType File -Path (Join-Path $work "cuda.dll")
                $handle = [IO.File]::Open($dll.FullName, "Open", "Read", "None")
                $close = [Delegate]::CreateDelegate([Action], $handle, "Dispose")
                $registration = $release.Token.Register($close)
                $release.CancelAfter(100)
                throw "interrupted probe"
            }
            throw "lost the original error"
        } catch {
            if ($_.Exception.Message -ne "interrupted probe") { throw }
        } finally {
            $release.Cancel()
            $release.Dispose()
        }
    """)
    assert (tmp_path / "setup.exe").is_file()
    assert not list((tmp_path / ".tmp").glob("scratch-*"))
    assert all(path.read_bytes() == b"keep" for path in protected)


@pytest.mark.skipif(os.name != "nt", reason="NTFS junction safety")
def test_scratch_with_junction_is_preserved_and_blocks_another_run(tmp_path: Path) -> None:
    library = tmp_path / "archives"
    library.mkdir()
    recording = library / "day.mp3"
    recording.write_bytes(b"original")
    _scratch_job(tmp_path, r"""
        try {
            & .\scripts\with_scratch.ps1 installer {
                param($work)
                New-Item -ItemType File -Path (Join-Path $work "review")
                New-Item -ItemType Junction -Path (Join-Path $work "linked") -Target (Resolve-Path .\archives)
            }
            throw "packaging reported success with an abandoned stage"
        } catch {
            if ($_.Exception.Message -notlike "*Scratch cleanup incomplete*scratch-installer-*") { throw }
        }
        try {
            & .\scripts\with_scratch.ps1 installer { throw "unexpected retry" }
            throw "retry was not blocked"
        } catch {
            if ($_.Exception.Message -notlike "*Review this path*") { throw }
        }
    """)
    assert recording.read_bytes() == b"original"
    assert len(list((tmp_path / ".tmp").glob("scratch-*/review"))) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
@pytest.mark.parametrize("protected", ["pre-migration.sqlite3", "open-model.gguf"])
def test_benchmark_leaves_whole_run_for_recovery(tmp_path: Path, protected: str) -> None:
    _scratch_job(tmp_path, rf"""
        $handles = [Collections.Generic.List[IO.FileStream]]::new()
        try {{
            & .\scripts\with_scratch.ps1 benchmark {{
                param($work)
                New-Item -ItemType File -Path (Join-Path $work "context.txt")
                $file = New-Item -ItemType File -Path (Join-Path $work "{protected}")
                if ($file.Extension -eq ".gguf") {{
                    $handles.Add([IO.File]::Open($file.FullName, "Open", "Read", "None"))
                }}
            }}
        }} finally {{
            foreach ($handle in $handles) {{ $handle.Dispose() }}
        }}
    """)
    [run] = (tmp_path / ".tmp").glob("scratch-*")
    assert (run / protected).is_file()
    assert (run / "context.txt").is_file()


def _scan_release(
    stage: Path,
    *arguments: str,
    environment: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "scan_public_release.py"),
            "--root",
            str(stage),
            *arguments,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=environment,
    )


def test_release_version_is_consistent_across_shipped_artifacts() -> None:
    with (ROOT / "pyproject.toml").open("rb") as stream:
        version = tomllib.load(stream)["project"]["version"]
    parts = version.split(".")
    assert len(parts) in (3, 4) and all(part.isdigit() for part in parts)
    numeric_version = version if len(parts) == 4 else f"{version}.0"

    for project_path in (
        ROOT / "BroadcastifyCli.WinUI" / "BroadcastifyCli.WinUI.csproj",
        ROOT / "BroadcastifyCli.WindowsML" / "BroadcastifyCli.WindowsML.csproj",
    ):
        project = ElementTree.parse(project_path).getroot()
        values = {
            element.tag: element.text
            for element in project.iter()
            if element.tag in {"Version", "FileVersion"}
        }
        assert values == {"Version": version, "FileVersion": numeric_version}

    from broadcastify_cli import __version__

    assert __version__ == version
    installer = (ROOT / "installer" / "BroadcastifyDesktop.iss").read_text(
        encoding="utf-8"
    )
    definitions = dict(
        re.findall(
            r'^\s*#define\s+(\w+)\s+"([^"]+)"', installer, re.MULTILINE
        )
    )
    assert definitions["MyAppVersion"] == version
    assert definitions["MyAppVersionNumeric"] == numeric_version


def test_public_release_scanner_rejects_machine_paths_and_forbidden_files(
    tmp_path: Path,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "application.dll").write_bytes(
        b"prefix C:\\private\\source\\application.pdb suffix"
    )
    (stage / "settings.json").write_text("{}", encoding="utf-8")

    result = _scan_release(stage, "--forbid-path", r"C:\private\source")

    assert result.returncode == 1
    assert "application.dll: contains build path 1" in result.stderr
    assert "settings.json: forbidden release file" in result.stderr


def test_public_release_scanner_accepts_a_clean_stage(tmp_path: Path) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "application.dll").write_bytes(b"portable release content")
    (stage / "build-manifest.json").write_text(
        '{"source_commit":"abc"}',
        encoding="utf-8",
    )

    result = _scan_release(stage, "--forbid-path", r"C:\private\source")

    assert result.returncode == 0
    assert "Public release scan passed: 2 files checked." in result.stdout


def test_public_release_scanner_ignores_generic_github_runner_profile(
    tmp_path: Path,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "uv.exe").write_bytes(
        b"third-party build metadata C:\\Users\\runneradmin\\work"
    )
    environment = os.environ.copy()
    environment.update(
        {
            "GITHUB_ACTIONS": "true",
            "RUNNER_ENVIRONMENT": "github-hosted",
        }
    )

    result = _scan_release(
        stage,
        "--forbid-path",
        r"D:\a\broadcastify-cli\broadcastify-cli",
        "--forbid-user-profile",
        r"C:\Users\runneradmin",
        environment=environment,
    )

    assert result.returncode == 0
    assert "Public release scan passed: 1 files checked." in result.stdout


def test_public_release_scanner_keeps_self_hosted_profile_protection(
    tmp_path: Path,
) -> None:
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "application.dll").write_bytes(
        b"source C:\\Users\\runneradmin\\private\\application.pdb"
    )
    environment = os.environ.copy()
    environment.update(
        {
            "GITHUB_ACTIONS": "true",
            "RUNNER_ENVIRONMENT": "self-hosted",
        }
    )

    result = _scan_release(
        stage,
        "--forbid-user-profile",
        r"C:\Users\runneradmin",
        environment=environment,
    )

    assert result.returncode == 1
    assert "application.dll: contains build path 1" in result.stderr


def test_native_build_gate_runs_behavioral_suite_and_ui_e2e() -> None:
    project = ElementTree.parse(ROOT / "Directory.Build.targets").getroot()
    targets = {
        element.attrib["Name"]: element
        for element in project
        if element.tag == "Target"
    }

    regression = targets["RunProductRegressionGate"]
    assert regression.attrib["BeforeTargets"] == "PrepareForBuild"
    assert "run_product_regression_gate.ps1" in regression.find("Exec").attrib[
        "Command"
    ]

    ui_e2e = targets["RunNativeUiEndToEndGate"]
    assert ui_e2e.attrib["AfterTargets"] == "Build"
    assert "run_windows_ui_e2e.ps1" in ui_e2e.find("Exec").attrib["Command"]
