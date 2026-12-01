"""Worker and GPU file locks and FM27 running-process detection."""

from __future__ import annotations

import os
import subprocess
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from kitshot.platform import platform_info, procs
from kitshot.platform.locking import LockBusy, file_lock


def fm_running() -> bool | None:
    """Whether FM27 (fm.exe) runs; None if it cannot be told.

    On Windows and WSL Windows's `tasklist.exe` is asked (from System32 when it is not on
    PATH), with no console window. On another Linux FM27 can only run under Wine or Proton,
    where its process keeps its name.
    """
    kind = platform_info.current()
    if kind == "linux":
        return procs.linux_process_running(_process_names())
    tasklist = procs.windows_tool("tasklist.exe", kind, os.environ)
    if tasklist is None:
        return None
    try:
        out = procs.run_quiet(procs.tasklist_command(tasklist), capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return procs.tasklist_says_running(out.stdout)


def _process_names() -> list[str]:
    names = []
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            names.append(comm.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return names


class WorkerBusy(RuntimeError):
    """Another worker holds the lock."""


@contextmanager
def _exclusive_worker_lock(path: Path) -> Iterator[None]:
    if path.is_symlink():
        raise OSError(f"Worker lock must be inside Kitshot data: {path}")
    try:
        with file_lock(path, blocking=False):
            yield
    except LockBusy as exc:
        raise WorkerBusy("another Kitshot worker is running") from exc


def worker_lock(data_dir: Path) -> AbstractContextManager[None]:
    """The session owner keeps the queue reserved across renderer replacements."""
    return _exclusive_worker_lock(data_dir / "worker.lock")


def gpu_lock(data_dir: Path) -> AbstractContextManager[None]:
    """The process drawing on the GPU retains ownership even if its supervisor dies."""
    return _exclusive_worker_lock(data_dir / "gpu.lock")
