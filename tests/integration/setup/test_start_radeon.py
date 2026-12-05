"""Exercise GPU setup precedence through Start.bat with an offline stand-in for uv."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.platform.procs import run_quiet

DETECTOR = Path("src/kitshot/setup/detect-radeon.ps1")
FAKE_DETECTOR = """
param([string]$DataDir)
[IO.File]::WriteAllText((Join-Path $DataDir 'probe.txt'), 'queried')
if ($env:KITSHOT_TEST_RADEON_START -eq 'accepted') {
    [IO.File]::WriteAllText((Join-Path $DataDir 'gpu-backend.txt'), "amd-gfx1201" + [Environment]::NewLine)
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


@pytest.mark.parametrize(
    "case,flags,queried,expected",
    [
        ("fresh", (), True, "uv sync --locked --inexact --no-group native --no-group dev"),
        ("accepted", (), True, "--no-group gpu --group amd-gfx1201"),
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
    result = run_quiet(
        ["cmd.exe", "/d", "/c", "Start.bat", *flags],
        cwd=root,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert (data / "probe.txt").exists() is queried
    assert expected in result.stdout
    if case in {"fresh", "installed"} and not flags:
        assert "--group amd-" not in result.stdout
