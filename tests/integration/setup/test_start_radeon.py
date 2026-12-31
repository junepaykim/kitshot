"""Exercise GPU setup precedence through Start.bat with an offline stand-in for uv."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.platform.procs import popen_quiet
from kitshot.platform.windows_jobs import kill_on_close_job

DETECTOR = Path("src/kitshot/setup/detect-radeon.ps1")
FAKE_DETECTOR = """
param([string]$DataDir)
[IO.File]::WriteAllText([IO.Path]::Combine($DataDir, 'probe.txt'), 'queried')
if ($env:KITSHOT_TEST_RADEON_START -eq 'save-error') { exit 3 }
if ($env:KITSHOT_TEST_RADEON_START -eq 'accepted') {
    $choice = [IO.Path]::Combine($DataDir, 'gpu-backend.txt')
    [IO.File]::WriteAllText($choice, "amd-gfx1201" + [Environment]::NewLine)
}
"""
FAKE_UV = r"""
@echo off
for %%a in (%*) do if "%%~a"=="group" goto group
echo uv %*
exit /b 0
:group
type "data\gpu-backend.txt"
exit /b
""".lstrip()

pytestmark = pytest.mark.skipif(os.name != "nt", reason="native Windows batch startup")


def _start(
    root: Path, flags: tuple[str, ...], env: dict[str, str], queried: bool
) -> tuple[int, str]:
    # Wait for cmd itself, not EOF on output pipes inherited by its descendants.
    # Gate the batch on stdin until our kill-on-close job owns the whole tree.
    log = root / "data/logs/start.log"
    probe = root / "data/probe.txt"
    output = root / "console.txt"
    try:
        with (
            output.open("wb") as console,
            popen_quiet(
                ["cmd.exe", "/d", "/c", "set", "/p", "GO=", "&&", "Start.bat", *flags],
                cwd=root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=console,
                stderr=subprocess.STDOUT,
            ) as child,
            kill_on_close_job(child.pid),
        ):
            assert child.stdin is not None
            with child.stdin:
                child.stdin.write(b"go\r\n")
            # Measure cold Windows PowerShell startup separately. The fake detector's
            # first action signals readiness. Keep the normal batch budget after that.
            if queried:
                deadline = time.monotonic() + 30
                while not probe.exists() and child.poll() is None:
                    if time.monotonic() >= deadline:
                        raise subprocess.TimeoutExpired(child.args, 30)
                    time.sleep(0.05)
            child.wait(timeout=15)
    except subprocess.TimeoutExpired as exc:
        stage = log.read_bytes()[-512:] if log.is_file() else b"no start.log"
        pytest.fail(
            f"Start.bat timed out after {exc.timeout}s in this stage: {stage!r}, "
            f"probe={probe.exists()}, output={output.read_bytes()[-512:]!r}"
        )
    return child.returncode, output.read_text(encoding="ascii", errors="replace")


@pytest.mark.parametrize(
    "case,flags,queried,expected",
    [
        ("fresh", (), True, "uv sync --locked --inexact --no-group native --no-group dev"),
        ("accepted", (), True, "--no-group gpu --group amd-gfx1201"),
        ("save-error", (), True, "The log is in"),
        ("saved", (), False, "--no-group gpu --group amd-gfx1101"),
        ("saved", ("--amd",), False, "choose amd"),
        ("saved", ("--nvidia",), False, "choose nvidia"),
        ("fresh", ("--amd",), False, "choose amd"),
        ("fresh", ("--nvidia",), False, "choose nvidia"),
        ("installed", (), False, "uv sync --locked --inexact --no-group native --no-group dev"),
    ],
)
def test_start_bat_only_checks_radeon_during_unconfigured_first_setup(
    tmp_path: Path, case: str, flags: tuple[str, ...], queried: bool, expected: str
) -> None:
    root = tmp_path / "Kitshot with spaces"
    detector = root / DETECTOR
    detector.parent.mkdir(parents=True)
    detector.write_text(FAKE_DETECTOR, encoding="ascii")
    shutil.copyfile(ROOT / "Start.bat", root / "Start.bat")
    # A setup subprocess is a batch stub here, so bypass the installation lock subroutine.
    (root / ".git").mkdir()

    data = root / "data"
    if case == "saved":
        data.mkdir()
        (data / "gpu-backend.txt").write_text("amd-gfx1101\n", encoding="ascii")
    system32 = Path(os.environ["SystemRoot"]) / "System32"
    if case == "installed":
        # The stub returns a nonzero status from --open-running, so startup reaches uv.
        python = root / ".venv/Scripts/python.exe"
        python.parent.mkdir(parents=True)
        shutil.copyfile(system32 / "where.exe", python)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv.cmd").write_text(FAKE_UV, encoding="ascii", newline="\r\n")
    # Fail offline if the launcher attempts its uv bootstrap.
    (bin_dir / "powershell.cmd").write_bytes(b"@exit /b 99\r\n")
    env = {
        **os.environ,
        "PATH": os.pathsep.join(map(str, [bin_dir, system32, system32 / "WindowsPowerShell/v1.0"])),
        "KITSHOT_TEST_RADEON_START": case,
    }
    code, output = _start(root, flags, env, queried)
    assert (data / "probe.txt").exists() is queried
    assert expected in output
    if case == "save-error":
        assert code == 1 and "uv sync" not in output, output
        assert b"Radeon detector: exit 3" in (data / "logs/start.log").read_bytes()
        return
    assert code == 0, output
    if case in {"fresh", "installed"} and not flags:
        assert "--group amd-" not in output
