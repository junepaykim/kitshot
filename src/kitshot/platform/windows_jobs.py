"""Tie a Windows helper to the lifetime of the process that started it."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def kill_on_close_job(pid: int) -> Iterator[None]:
    """Kill the assigned process when the owner's last job handle closes, even on a hard exit."""
    import ctypes as ct
    from ctypes import wintypes as win

    class BasicLimitInformation(ct.Structure):
        _fields_ = [
            ("per_process_time", ct.c_longlong),
            ("per_job_time", ct.c_longlong),
            ("flags", win.DWORD),
            ("minimum_working_set", ct.c_size_t),
            ("maximum_working_set", ct.c_size_t),
            ("active_process_limit", win.DWORD),
            ("affinity", ct.c_size_t),
            ("priority", win.DWORD),
            ("scheduling", win.DWORD),
        ]

    class ExtendedLimitInformation(ct.Structure):
        _fields_ = [
            ("basic", BasicLimitInformation),
            ("io_counters", ct.c_ulonglong * 6),
            ("process_memory", ct.c_size_t),
            ("job_memory", ct.c_size_t),
            ("peak_process_memory", ct.c_size_t),
            ("peak_job_memory", ct.c_size_t),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (ct.c_void_p, win.LPCWSTR)
    kernel.CreateJobObjectW.restype = win.HANDLE
    kernel.SetInformationJobObject.argtypes = (win.HANDLE, ct.c_int, ct.c_void_p, win.DWORD)
    kernel.SetInformationJobObject.restype = win.BOOL
    kernel.OpenProcess.argtypes = (win.DWORD, win.BOOL, win.DWORD)
    kernel.OpenProcess.restype = win.HANDLE
    kernel.AssignProcessToJobObject.argtypes = (win.HANDLE, win.HANDLE)
    kernel.AssignProcessToJobObject.restype = win.BOOL
    kernel.CloseHandle.argtypes = (win.HANDLE,)
    kernel.CloseHandle.restype = win.BOOL

    job = kernel.CreateJobObjectW(None, None)  # The handle is not inheritable.
    if not job:
        raise ct.WinError(ct.get_last_error())
    try:
        limits = ExtendedLimitInformation()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        extended_limits = 9  # JobObjectExtendedLimitInformation
        if not kernel.SetInformationJobObject(
            job, extended_limits, ct.byref(limits), ct.sizeof(limits)
        ):
            raise ct.WinError(ct.get_last_error())
        child = kernel.OpenProcess(0x0100 | 0x0001, False, pid)  # SET_QUOTA | TERMINATE
        if not child:
            raise ct.WinError(ct.get_last_error())
        try:
            if not kernel.AssignProcessToJobObject(job, child):
                raise ct.WinError(ct.get_last_error())
        finally:
            kernel.CloseHandle(child)
        yield
    finally:
        kernel.CloseHandle(job)
