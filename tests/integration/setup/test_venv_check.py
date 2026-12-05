"""Packages left half-installed by an interrupted `uv sync` (venv_check.py, Start.bat)."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pytest

from kitshot.persistence.settings import PROJECT_ROOT
from kitshot.platform import procs
from kitshot.setup import gpu_backend, venv_check


def dist(site: Path, folder: str, *files: str) -> None:
    info = site / folder
    info.mkdir(parents=True)
    for name in files:
        (info / name).write_text("x", encoding="utf-8")


def test_a_dist_info_without_metadata_or_record_is_half_installed(tmp_path: Path) -> None:
    dist(tmp_path, "six-1.17.0.dist-info", "METADATA", "RECORD", "WHEEL")
    # What the console closing during the first uv sync left of torch (2026-11-16).
    dist(tmp_path, "torch-2.15.0+cu132.dist-info", "entry_points.txt")
    dist(tmp_path, "kitshot_native-0.1.0.dist-info", "METADATA")  # RECORD not written yet
    (tmp_path / "stray.dist-info").write_text("not a folder", encoding="utf-8")
    assert venv_check.broken([tmp_path, tmp_path]) == ["kitshot_native", "torch"]
    assert venv_check.reinstall_options(["torch"]) == "--reinstall-package torch"
    assert venv_check.broken([tmp_path / "missing"]) == []


def test_main_prints_the_uv_options_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    dist(tmp_path, "torch-2.15.0+cu132.dist-info", "entry_points.txt")
    monkeypatch.setattr(venv_check, "site_dirs", lambda: [tmp_path])
    assert venv_check.main() == venv_check.BROKEN
    out = capsys.readouterr()
    assert out.out == "--reinstall-package torch\n" and "half-installed: torch" in out.err
    monkeypatch.setattr(venv_check, "site_dirs", lambda: [tmp_path / "empty"])
    assert venv_check.main() == 0 and capsys.readouterr().out == ""


def test_this_environment_is_whole() -> None:
    assert venv_check.broken(venv_check.site_dirs()) == []


def test_start_bat_runs_the_check_after_uv_sync() -> None:
    text = (PROJECT_ROOT / "Start.bat").read_bytes().decode("ascii")
    assert text.count("\r\n") == text.count("\n")  # CRLF throughout
    sync = text.index(
        '"%UV%" sync --locked --inexact --no-group native --no-group dev %GPU_ARGS%\r\n'
    )
    check = text.index("""('call "%PY%" -m kitshot.venv_check')""")
    repair = text.index(
        '"%UV%" sync --locked --inexact --no-group native --no-group dev %REPAIR% %GPU_ARGS%\r\n'
    )
    launch = text.index('"%PY%" -m kitshot.cli launch --log')
    assert sync < check < repair < launch


def test_start_bat_checks_saved_choice_before_both_syncs() -> None:
    text = (PROJECT_ROOT / "Start.bat").read_text(encoding="ascii")
    for backend in ("amd", "nvidia"):
        assert f'if /i "%~1"=="--{backend}" set "GPU_SWITCH={backend}"' in text
    for code in (0, 4):
        assert text.index(
            f'if defined GPU_SWITCH if "%CODE%"=="{code}" goto quit_to_switch'
        ) < text.index('if "%CODE%"=="0" goto done')
    command = r'"%UV%" run --no-project --python 3.12 -- python -I -B "%ROOT%src\kitshot\setup\gpu_backend.py" --data "%ROOT%data"'
    choose = text.index(command + " choose %GPU_SWITCH%")
    guard = text.index(r'if not exist "%ROOT%data\gpu-backend.txt" goto sync')
    group = text.index(command + " group")
    assert choose < guard < group < text.index("if not defined GPU_GROUP goto fail_gpu")
    assert (
        group
        < text.index('set "GPU_ARGS=--no-group gpu --group %GPU_GROUP%"')
        < text.index("\n:sync\n")
    )
    assert text.count('"%UV%" sync ') == 2


class Console(io.StringIO):
    def isatty(self) -> bool:
        return True


def backend(data, *args, stdin=None, platform="win32"):
    out, err = io.StringIO(), io.StringIO()
    code = gpu_backend.main(
        ["--data", str(data), *args], stdin=stdin or Console(), out=out, err=err, platform=platform
    )
    return code, out.getvalue(), err.getvalue()


def test_standalone_group_without_environment(tmp_path):
    script = PROJECT_ROOT / "src/kitshot/setup/gpu_backend.py"
    result = procs.run_quiet(
        [sys.executable, "-I", "-B", "-S", str(script), "--data", str(tmp_path), "group"],
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert result.stdout == "nvidia\n" and result.stderr == ""


@pytest.mark.parametrize("number,target", list(enumerate(gpu_backend.TARGETS.values(), 1)))
def test_choose_and_clear_each_radeon_series(tmp_path, number, target):
    group, series = target
    data = tmp_path / "install data"
    code, menu, err = backend(data, "choose", "amd", stdin=Console(str(number)))
    assert code == 0 and not err
    assert gpu_backend.EXPERIMENTAL in menu and gpu_backend.COMPATIBILITY_URL in menu
    assert f"{number}. {series}" in menu and "1.7 GB" in menu and "Adrenalin" in menu
    assert backend(data, "group") == (0, group + "\n", "")
    code, menu, _ = backend(data, "choose", "amd", stdin=Console("\n"))
    assert code == 1 and f"{series} (current)" in menu
    assert backend(data, "group") == (0, group + "\n", "")
    assert backend(data, "choose", "nvidia")[0] == 0
    assert not (data / "gpu-backend.txt").exists()
    assert backend(data, "group") == (0, "nvidia\n", "")


@pytest.mark.parametrize(
    "stdin,platform",
    [
        (Console("6"), "win32"),
        (Console("junk"), "win32"),
        (Console("1"), "linux"),
        (io.StringIO("1"), "win32"),
    ],
)
def test_failed_choice_preserves_selection(tmp_path, stdin, platform):
    path = tmp_path / "gpu-backend.txt"
    path.write_bytes(b"amd-gfx1101\n")
    assert backend(tmp_path, "choose", "amd", stdin=stdin, platform=platform)[0] == 1
    assert path.read_bytes() == b"amd-gfx1101\n"


@pytest.mark.parametrize(
    "content", [b"", b"amd-gfx1036", b"amd-gfx1201\n&echo injected", b"\xff", None]
)
def test_invalid_or_unreadable_choice_never_prints_a_token(tmp_path, content):
    path = tmp_path / "gpu-backend.txt"
    if content is None:
        path.mkdir()
    else:
        path.write_bytes(content)
    code, token, err = backend(tmp_path, "group")
    assert code != 0 and token == ""
    assert "Start.bat --amd or --nvidia" in err
    if content is not None:
        assert backend(tmp_path, "choose", "amd", stdin=Console("1"))[0] == 0
        assert backend(tmp_path, "group")[1] == "amd-gfx1201\n"
