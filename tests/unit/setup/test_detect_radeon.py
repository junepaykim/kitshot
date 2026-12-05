"""Test first-run Radeon detection using mocked Windows video controller records."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import pytest
from support.paths import ROOT

from kitshot.platform.procs import run_quiet
from kitshot.setup.gpu_backend import read_group

POWERSHELL = shutil.which("powershell.exe" if os.name == "nt" else "pwsh")
DETECTOR = ROOT / "src/kitshot/setup/detect-radeon.ps1"
pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="Radeon detector needs PowerShell")

RUN_FIRST_SETUP = """
function Get-VideoControllers {
    [Console]::WriteLine('queried video controllers')
    if ($env:KITSHOT_TEST_RADEON_FAILURE -eq 'true') {
        throw 'Mocked CIM failure'
    }
    $controllers = ConvertFrom-Json $env:KITSHOT_TEST_RADEON_CONTROLLERS
    $controllers
}
function Test-RadeonConsole {
    return $true
}
function Read-RadeonConfirmation {
    param($Name)
    [Console]::WriteLine("confirmed series for $Name")
    return $env:KITSHOT_TEST_RADEON_ACCEPT -eq 'true'
}
exit (Invoke-RadeonFirstRun -DataDir $env:KITSHOT_TEST_RADEON_DATA)
"""


def adapter(name: str, vendor: str = "1002") -> dict[str, str]:
    return {"Name": name, "PNPDeviceID": rf"PCI\VEN_{vendor}&DEV_1234"}


def run_detector(
    tmp_path: Path, commands: str, *, reply: str | None = None, **inputs: object
) -> str:
    assert POWERSHELL is not None
    script = tmp_path / "probe.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n. $env:KITSHOT_TEST_RADEON_SCRIPT\n" + commands,
        encoding="ascii",
    )
    env = {
        **os.environ,
        "KITSHOT_TEST_RADEON_SCRIPT": str(DETECTOR),
        "KITSHOT_TEST_RADEON_DATA": str(tmp_path / "install data"),
        **{
            f"KITSHOT_TEST_RADEON_{key.upper()}": json.dumps(value) for key, value in inputs.items()
        },
    }
    result = run_quiet(
        [
            POWERSHELL,
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
        ],
        env=env,
        input=reply,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0 and result.stderr == "", (result.stdout, result.stderr)
    return result.stdout


def test_classifies_cim_adapters_and_prioritizes_nvidia(tmp_path: Path) -> None:
    nvidia = adapter("NVIDIA GeForce RTX 4080", "10de")
    igpu = adapter("AMD Radeon(TM) Graphics")
    supported = {
        "AMD Radeon RX 9070": "amd-gfx1201",
        "AMD Radeon RX 9070 XT": "amd-gfx1201",
        "AMD Radeon RX 9060": "amd-gfx1200",
        "AMD Radeon RX 9060 XT": "amd-gfx1200",
        "AMD Radeon RX 7900 XTX": "amd-gfx1100",
        "AMD Radeon RX 7900 XT": "amd-gfx1100",
        "AMD Radeon RX 7900 GRE": "amd-gfx1100",
        "AMD Radeon RX 7800 XT": "amd-gfx1101",
        "AMD Radeon RX 7700 XT": "amd-gfx1101",
        "AMD Radeon RX 7600": "amd-gfx1102",
        "AMD Radeon RX 7600 XT": "amd-gfx1102",
    }
    cases = [
        ([nvidia, igpu], "nvidia", None, None),
        ([adapter("AMD Radeon RX 9070 XT"), nvidia, igpu], "nvidia", None, None),
        *[([igpu, adapter(name)], "amd", group, name) for name, group in supported.items()],
        ([igpu, adapter("AMD Radeon 780M"), adapter("AMD Radeon 680M")], "unsupported", None, None),
        (
            [adapter("AMD Radeon RX 6800 XT"), adapter("AMD Radeon RX 6600")],
            "unsupported",
            None,
            None,
        ),
        ([adapter("Microsoft Basic Display Adapter")], "missing-driver", None, None),
        ([adapter("Microsoft Basic Display Adapter", "10DE")], "nvidia", None, None),
        ([adapter("AMD Radeon RX 9070 XT", "8086")], "default", None, None),
        (["garbage", {"Name": "AMD Radeon RX 9070 XT"}], "default", None, None),
        ([], "default", None, None),
    ]
    output = run_detector(
        tmp_path,
        """
$results = foreach ($case in (ConvertFrom-Json $env:KITSHOT_TEST_RADEON_CASES)) {
    Get-RadeonDetection -Adapters @($case.Adapters)
}
ConvertTo-Json -InputObject @($results) -Depth 3 -Compress
""",
        cases=[{"Adapters": adapters} for adapters, _, _, _ in cases],
    )
    matches = json.loads(output)
    assert len(matches) == len(cases)
    for (adapters, state, group, name), match in zip(cases, matches, strict=True):
        assert (match["State"], match["Group"], match["Name"]) == (state, group, name), adapters


@pytest.mark.parametrize("accept", [True, False])
def test_confirmation_uses_detected_card_and_saves_only_if_accepted(
    tmp_path: Path, accept: bool
) -> None:
    name = "AMD Radeon RX 9070 XT"
    output = run_detector(tmp_path, RUN_FIRST_SETUP, controllers=[adapter(name)], accept=accept)
    assert output.count(f"confirmed series for {name}") == 1
    path = tmp_path / "install data/gpu-backend.txt"
    assert path.exists() is accept
    assert read_group(path) == ("amd-gfx1201" if accept else "nvidia")


def test_missing_driver_prints_hint_without_offering_setup(tmp_path: Path) -> None:
    output = run_detector(
        tmp_path, RUN_FIRST_SETUP, controllers=[adapter("Microsoft Basic Display Adapter")]
    )
    assert "graphics driver" in output.lower()
    assert "confirmed series" not in output
    assert not (tmp_path / "install data/gpu-backend.txt").exists()


@pytest.mark.parametrize("controllers,failure", [([], False), (["garbage"], False), ([], True)])
def test_bad_or_missing_probe_silently_falls_back(
    tmp_path: Path, controllers: list[str], failure: bool
) -> None:
    output = run_detector(tmp_path, RUN_FIRST_SETUP, controllers=controllers, failure=failure)
    assert output.splitlines() == ["queried video controllers"]
    assert not (tmp_path / "install data/gpu-backend.txt").exists()


def test_saved_setup_skips_query_and_preserves_selection(tmp_path: Path) -> None:
    path = tmp_path / "install data/gpu-backend.txt"
    path.parent.mkdir()
    saved = b" amd-gfx1101 \r\n"
    path.write_bytes(saved)
    assert run_detector(tmp_path, RUN_FIRST_SETUP) == ""
    assert path.read_bytes() == saved


@pytest.mark.parametrize(
    "reply,accepted", [("\n", "true"), ("y\n", "true"), ("n\n", "false"), ("", "false")]
)
def test_prompt_accepts_enter_and_declines_n_or_eof(
    tmp_path: Path, reply: str, accepted: str
) -> None:
    output = run_detector(
        tmp_path,
        """
$accepted = Read-RadeonConfirmation -Name 'AMD Radeon RX 9070 XT'
[Console]::WriteLine((ConvertTo-Json -InputObject $accepted -Compress))
""",
        reply=reply,
    )
    prompt = (
        "Detected AMD Radeon RX 9070 XT. Set up experimental AMD GPU support (~1.7 GB download)? "
        "[Y/n] "
    )
    assert output.splitlines() == [prompt + accepted]
