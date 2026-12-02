"""kitshot-app.exe made from this venv's real pythonw.exe launcher with the Win32 resource
functions: Windows reads Kitshot's name and icon from it, and it starts Python in the venv."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from kitshot.desktop import app_exe
from kitshot.desktop.app_icon import ICO_SIZES, write_ico
from kitshot.platform import procs

pytestmark = [
    pytest.mark.windows_only,
    pytest.mark.skipif(os.name != "nt", reason="Win32 resources of a real venv launcher"),
]


def version_string(path: Path, field: str) -> str:
    import ctypes
    from ctypes import wintypes

    version = ctypes.WinDLL("version")  # type: ignore[attr-defined]
    version.GetFileVersionInfoSizeW.argtypes = (wintypes.LPCWSTR, wintypes.LPVOID)
    version.GetFileVersionInfoW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
    )
    version.VerQueryValueW.argtypes = (
        wintypes.LPCVOID,
        wintypes.LPCWSTR,
        ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.POINTER(wintypes.UINT),
    )
    size = version.GetFileVersionInfoSizeW(str(path), None)
    assert size
    block = ctypes.create_string_buffer(size)
    assert version.GetFileVersionInfoW(str(path), 0, size, block)
    text, length = ctypes.c_wchar_p(), wintypes.UINT()
    key = rf"\StringFileInfo\040904B0\{field}"
    assert version.VerQueryValueW(block, key, ctypes.byref(text), ctypes.byref(length))
    return text.value or ""


@pytest.fixture
def scripts(tmp_path: Path) -> Path:
    scripts = Path(sys.executable).parent
    if not (scripts.parent / "pyvenv.cfg").is_file() or not (scripts / "pythonw.exe").is_file():
        pytest.skip("not run from a venv with a pythonw.exe launcher")
    copied = tmp_path / "venv" / "Scripts"
    copied.mkdir(parents=True)
    shutil.copy(scripts.parent / "pyvenv.cfg", copied.parent / "pyvenv.cfg")
    shutil.copy(scripts / "pythonw.exe", copied / "pythonw.exe")
    return copied


def test_the_launcher_copy_says_kitshot_and_starts_python(tmp_path: Path, scripts: Path) -> None:
    icon = write_ico(tmp_path / "app")

    exe = app_exe.ensure(scripts, icon, "1.2.3")
    assert exe == scripts / app_exe.APP_EXE
    assert version_string(exe, "FileDescription") == "Kitshot"
    kernel32 = app_exe._kernel32()
    found = app_exe._resources(kernel32, exe, (app_exe.RT_ICON, app_exe.RT_GROUP_ICON))
    assert sorted(name for kind, name, _ in found if kind == app_exe.RT_ICON) == list(
        range(1, len(ICO_SIZES) + 1)
    )
    assert [name for kind, name, _ in found if kind == app_exe.RT_GROUP_ICON] == [1]
    done = procs.run_quiet(
        [str(exe), "-c", "import sys; print(sys.executable); print(sys.prefix)"],
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    executable, prefix = done.stdout.split("\n")[:2]
    assert Path(executable) == exe and Path(prefix) == scripts.parent
    assert app_exe.ensure(scripts, icon, "1.2.3") == exe  # up to date: kept


def test_update_while_the_original_launcher_is_running(tmp_path: Path, scripts: Path) -> None:
    icon = write_ico(tmp_path / "app")
    exe = app_exe.ensure(scripts, icon, "1.2.3")
    assert exe == scripts / app_exe.APP_EXE
    original_image = exe.read_bytes()
    backup = exe.with_suffix(".exe.old")
    ready = tmp_path / "ready"
    # Closing the pipe lets the base interpreter and its waiting venv launcher exit together.
    script = "import sys; from pathlib import Path; Path(sys.argv[1]).touch(); sys.stdin.read()"
    with procs.popen_quiet([str(exe), "-c", script, str(ready)], stdin=subprocess.PIPE) as running:
        deadline = time.monotonic() + app_exe.START_SECONDS
        while not ready.exists():
            assert running.poll() is None, "the launcher exited during startup"
            assert time.monotonic() < deadline, "the launcher did not reach Python"
            time.sleep(0.05)
        assert app_exe.in_use(exe)
        assert app_exe.ensure(scripts, icon, "1.2.4") == exe
        assert version_string(exe, "FileVersion") == "1.2.4"
        assert backup.read_bytes() == original_image
        assert version_string(backup, "FileVersion") == "1.2.3"
        assert version_string(backup, "FileDescription") == "Kitshot"
        assert app_exe.in_use(backup)
        assert app_exe.starts_python(exe)
        assert running.poll() is None

    assert running.returncode == 0
    assert app_exe.ensure(scripts, icon, "1.2.4", maker=lambda *_: pytest.fail("rebuilt")) == exe
    assert not backup.exists()
