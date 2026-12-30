"""Process liveness, bounded polling and isolated interpreter launches.

`os.kill(pid, 0)` asks this only on POSIX; on Windows it is not a probe and fails with
WinError 87 for a process that is gone. There, the process is opened and its exit code read.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

from kitshot.platform import procs
from support.paths import ROOT

STILL_ACTIVE = 259
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def has_exited(pid: int) -> bool:
    if os.name != "nt":
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        return False
    import ctypes
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:  # no such process any more
        return True
    try:
        code = wintypes.DWORD()
        if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value != STILL_ACTIVE
    finally:
        kernel32.CloseHandle(handle)


def wait_for(check: Callable[[], bool], timeout: float = 20.0, *, interval: float = 0.02) -> None:
    """Poll a condition using the caller's deadline and cadence."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(interval)
    raise AssertionError("timed out")


def run_python(
    tmp_path: Path, *arguments: str, timeout: float = 10, input: str | None = None
) -> subprocess.CompletedProcess[str]:
    """Run a fresh interpreter in a temporary directory with only src on PYTHONPATH."""
    options = {} if input is None else {"input": input}
    return procs.run_quiet(
        [sys.executable, *arguments],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=timeout,
        **options,
    )
