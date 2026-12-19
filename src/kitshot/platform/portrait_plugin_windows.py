"""Native Windows evidence and handle-bound operations for the optional FM27 plug-in."""

from __future__ import annotations

import ctypes as ct
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from ctypes import wintypes as win
from functools import cache
from pathlib import Path
from typing import BinaryIO, Literal

ProcessState = Literal["closed", "running", "unknown"]


class MetadataConflict(ValueError):
    """A PE version resource contains disagreeing values for the same field."""


class UnsafeHandle(OSError):
    """A mutation handle is open to a link or the wrong type of filesystem entry."""


@cache
def _library(name: str) -> ct.WinDLL:
    return ct.WinDLL(name, use_last_error=True)


def _signature(library: ct.WinDLL, name: str, result: type, *args: type):
    func = getattr(library, name)
    func.restype = result
    func.argtypes = args
    return func


def local_drive(anchor: str) -> bool:
    """Reject remote and unavailable volumes before touching a selected folder."""
    kernel = _library("kernel32")
    drive_type = _signature(kernel, "GetDriveTypeW", win.UINT, win.LPCWSTR)
    return drive_type(anchor) in (2, 3, 6)  # REMOVABLE, FIXED, RAMDISK


def ntfs_volume(anchor: str) -> bool:
    kernel = _library("kernel32")
    get_volume = _signature(
        kernel,
        "GetVolumeInformationW",
        win.BOOL,
        win.LPCWSTR,
        win.LPWSTR,
        win.DWORD,
        win.LPVOID,
        win.LPVOID,
        win.LPVOID,
        win.LPWSTR,
        win.DWORD,
    )
    filesystem = ct.create_unicode_buffer(64)
    return (
        bool(get_volume(anchor, None, 0, None, None, None, filesystem, len(filesystem)))
        and filesystem.value.upper() == "NTFS"
    )


def replace_local_record(source: Path, destination: Path) -> None:
    kernel = _library("kernel32")
    rename = _signature(kernel, "MoveFileExW", win.BOOL, win.LPCWSTR, win.LPCWSTR, win.DWORD)
    if not rename(str(source), str(destination), 0x1 | 0x8):
        raise ct.WinError(ct.get_last_error())  # REPLACE_EXISTING | WRITE_THROUGH


def native_x64() -> bool:
    if os.name != "nt":
        return False
    try:
        kernel = _library("kernel32")
        current = _signature(kernel, "GetCurrentProcess", win.HANDLE)
        query = _signature(
            kernel,
            "IsWow64Process2",
            win.BOOL,
            win.HANDLE,
            ct.POINTER(win.WORD),
            ct.POINTER(win.WORD),
        )
        process = win.WORD()
        native = win.WORD()
        return (
            bool(query(current(), ct.byref(process), ct.byref(native))) and native.value == 0x8664
        )
    except (AttributeError, OSError):
        return False


def version_strings(path: Path) -> dict[str, str]:
    """Read native PE string resources. Ask every declared translation to agree."""
    if os.name != "nt":
        return {}
    library = _library("version")
    void = win.LPVOID
    size = _signature(library, "GetFileVersionInfoSizeW", win.DWORD, win.LPCWSTR, void)
    read = _signature(
        library, "GetFileVersionInfoW", win.BOOL, win.LPCWSTR, win.DWORD, win.DWORD, void
    )
    query = _signature(
        library,
        "VerQueryValueW",
        win.BOOL,
        void,
        win.LPCWSTR,
        ct.POINTER(void),
        ct.POINTER(win.UINT),
    )
    length = size(str(path), None)
    if not length:
        code = ct.get_last_error()
        if code in (0, 1812, 1813, 1814, 1815):
            return {}
        raise ct.WinError(code)
    if length > 1024 * 1024:
        raise ValueError("Unexpectedly large PE version resource")
    buffer = ct.create_string_buffer(length)
    if not read(str(path), 0, length, buffer):
        raise ct.WinError(ct.get_last_error())
    value = void()
    count = win.UINT()
    if not query(buffer, r"\VarFileInfo\Translation", ct.byref(value), ct.byref(count)):
        return {}
    if count.value % 4:
        raise ValueError("Invalid PE version translation table")
    pairs = ct.cast(value, ct.POINTER(win.WORD))
    translations = [(pairs[i], pairs[i + 1]) for i in range(0, count.value // 2, 2)]
    result: dict[str, str] = {}
    for key in ("ProductName", "ProductVersion", "FileDescription"):
        found: set[str] = set()
        for language, codepage in translations:
            field = rf"\StringFileInfo\{language:04x}{codepage:04x}\{key}"
            if query(buffer, field, ct.byref(value), ct.byref(count)) and count.value:
                text = ct.wstring_at(value, count.value).rstrip("\0").strip()
                if text:
                    found.add(text)
        if len(found) > 1 and key != "FileDescription":
            raise MetadataConflict(key)
        if len(found) == 1:
            (result[key],) = found
    return result


def game_process_state() -> ProcessState:
    """Return unknown if a native process snapshot cannot enumerate reliably."""
    if os.name != "nt":
        return "unknown"

    class ProcessEntry(ct.Structure):
        _fields_ = [
            ("size", win.DWORD),
            ("usage", win.DWORD),
            ("pid", win.DWORD),
            ("heap_id", ct.c_size_t),
            ("module_id", win.DWORD),
            ("threads", win.DWORD),
            ("parent_pid", win.DWORD),
            ("priority", win.LONG),
            ("flags", win.DWORD),
            ("executable", win.WCHAR * 260),
        ]

    kernel = _library("kernel32")
    snapshot = _signature(kernel, "CreateToolhelp32Snapshot", win.HANDLE, win.DWORD, win.DWORD)
    first = _signature(kernel, "Process32FirstW", win.BOOL, win.HANDLE, ct.POINTER(ProcessEntry))
    next_process = _signature(
        kernel, "Process32NextW", win.BOOL, win.HANDLE, ct.POINTER(ProcessEntry)
    )
    close = _signature(kernel, "CloseHandle", win.BOOL, win.HANDLE)
    handle = snapshot(2, 0)  # TH32CS_SNAPPROCESS
    if handle in (None, win.HANDLE(-1).value):
        return "unknown"
    try:
        entry = ProcessEntry()
        entry.size = ct.sizeof(entry)
        if not first(handle, ct.byref(entry)):
            return "unknown"
        while entry.executable.casefold() != "fm.exe":
            if not next_process(handle, ct.byref(entry)):
                return "closed" if ct.get_last_error() == 18 else "unknown"  # ERROR_NO_MORE_FILES
        return "running"
    finally:
        close(handle)


@contextmanager
def _native_handle(
    path: Path,
    access: int,
    share: int,
    disposition: int,
    *,
    directory: bool = False,
    delete_on_close: bool = False,
) -> Iterator[int]:
    """Open the final component without following reparse points and confirm its type."""
    kernel = _library("kernel32")
    create = _signature(
        kernel,
        "CreateFileW",
        win.HANDLE,
        win.LPCWSTR,
        win.DWORD,
        win.DWORD,
        win.LPVOID,
        win.DWORD,
        win.DWORD,
        win.HANDLE,
    )
    close = _signature(kernel, "CloseHandle", win.BOOL, win.HANDLE)
    check = _signature(
        kernel,
        "GetFileInformationByHandleEx",
        win.BOOL,
        win.HANDLE,
        ct.c_int,
        win.LPVOID,
        win.DWORD,
    )
    flags = 0x00200000 | (0x02000000 if directory else 0x80)
    if delete_on_close:
        flags |= 0x04000000
    handle = create(str(path), access, share, None, disposition, flags, None)
    if handle in (None, win.HANDLE(-1).value):
        raise ct.WinError(ct.get_last_error())
    try:
        attributes = (win.DWORD * 2)()
        if not check(
            handle, 9, ct.byref(attributes), ct.sizeof(attributes)
        ):  # FileAttributeTagInfo
            raise ct.WinError(ct.get_last_error())
        if (attributes[0] & 0x400) or bool(attributes[0] & 0x10) != directory:
            raise UnsafeHandle(str(path))
        yield handle
    finally:
        close(handle)


@contextmanager
def directory_handle(path: Path) -> Iterator[None]:
    # FILE_LIST_DIRECTORY makes NTFS enforce sharing for this directory handle.
    # Withhold delete sharing to pin the entry while allowing child creation and rename.
    with _native_handle(path, 0x81, 3, 3, directory=True):
        yield


@contextmanager
def mutation_handle(path: Path, *, create: bool = False) -> Iterator[tuple[int, BinaryIO]]:
    """Withhold write and delete sharing while a mutation source is open."""
    import msvcrt

    access = 0x80010000 | (0x40000000 if create else 0)  # GENERIC_READ, DELETE and optional write
    with _native_handle(path, access, 1, 1 if create else 3, delete_on_close=create) as handle:
        kernel = _library("kernel32")
        get_current = _signature(kernel, "GetCurrentProcess", win.HANDLE)
        duplicate = _signature(
            kernel,
            "DuplicateHandle",
            win.BOOL,
            win.HANDLE,
            win.HANDLE,
            win.HANDLE,
            ct.POINTER(win.HANDLE),
            win.DWORD,
            win.BOOL,
            win.DWORD,
        )
        owned = win.HANDLE()
        current = get_current()
        if not duplicate(current, handle, current, ct.byref(owned), 0, False, 2):
            raise ct.WinError(ct.get_last_error())
        flags = os.O_BINARY | (os.O_RDWR if create else os.O_RDONLY)
        try:
            fd = msvcrt.open_osfhandle(owned.value, flags)
        except OSError:
            _signature(kernel, "CloseHandle", win.BOOL, win.HANDLE)(owned)
            raise
        with os.fdopen(fd, "r+b" if create else "rb") as stream:
            yield handle, stream


def rename_handle(handle: int, destination: Path) -> None:
    """Rename the open object atomically with replace disabled."""

    class RenameInfo(ct.Structure):
        _fields_ = [
            ("replace", win.DWORD),
            ("root", win.HANDLE),
            ("length", win.DWORD),
            ("name", win.WCHAR),
        ]

    data = str(destination).encode("utf-16le")
    buffer = ct.create_string_buffer(ct.sizeof(RenameInfo) + len(data))
    info = RenameInfo.from_buffer(buffer)
    info.length = len(data)
    ct.memmove(ct.addressof(buffer) + RenameInfo.name.offset, data, len(data))
    _set_file(handle, 3, buffer)  # FileRenameInfo


def keep_created_handle(handle: int) -> None:
    """Disarm DELETE_ON_CLOSE after persisting the exclusively created file identity."""
    _set_file(handle, 21, win.DWORD(0x8))  # FileDispositionInfoEx, FILE_DISPOSITION_ON_CLOSE


def delete_handle(handle: int) -> None:
    # Remove the namespace entry on close. Refuse a mapped executable image.
    _set_file(handle, 21, win.DWORD(0x1 | 0x2 | 0x4))  # FileDispositionInfoEx


def _set_file(handle: int, information_class: int, value) -> None:
    kernel = _library("kernel32")
    set_info = _signature(
        kernel,
        "SetFileInformationByHandle",
        win.BOOL,
        win.HANDLE,
        ct.c_int,
        win.LPVOID,
        win.DWORD,
    )
    if not set_info(handle, information_class, ct.byref(value), ct.sizeof(value)):
        raise ct.WinError(ct.get_last_error())


def read_shared(path: Path, size: int) -> bytes:
    """Read a bounded result without preventing atomic replacement by the FM process."""
    with _native_handle(path, 0x80000000, 7, 3) as handle:
        read = _signature(
            _library("kernel32"),
            "ReadFile",
            win.BOOL,
            win.HANDLE,
            win.LPVOID,
            win.DWORD,
            ct.POINTER(win.DWORD),
            win.LPVOID,
        )
        buffer = ct.create_string_buffer(size)
        count = win.DWORD()
        if not read(handle, buffer, size, ct.byref(count), None):
            raise ct.WinError(ct.get_last_error())
        return buffer.raw[: count.value]


def live_game(pid: int, executable: Path, written: int) -> bool:
    """Verify the image and start time on one still-live process handle (PID reuse)."""
    if os.name != "nt":
        return False
    kernel = _library("kernel32")
    open_process = _signature(kernel, "OpenProcess", win.HANDLE, win.DWORD, win.BOOL, win.DWORD)
    image = _signature(
        kernel,
        "QueryFullProcessImageNameW",
        win.BOOL,
        win.HANDLE,
        win.DWORD,
        win.LPWSTR,
        ct.POINTER(win.DWORD),
    )
    times = _signature(
        kernel, "GetProcessTimes", win.BOOL, win.HANDLE, *([ct.POINTER(win.FILETIME)] * 4)
    )
    wait = _signature(kernel, "WaitForSingleObject", win.DWORD, win.HANDLE, win.DWORD)
    close = _signature(kernel, "CloseHandle", win.BOOL, win.HANDLE)
    process = open_process(0x101000, False, pid)  # SYNCHRONIZE | QUERY_LIMITED_INFORMATION
    if not process:
        return False
    try:
        path = ct.create_unicode_buffer(32768)
        length = win.DWORD(len(path))
        created, exited, system, user = (win.FILETIME() for _ in range(4))
        if not image(process, 0, path, ct.byref(length)) or Path(path.value) != executable:
            return False
        if not times(
            process, ct.byref(created), ct.byref(exited), ct.byref(system), ct.byref(user)
        ):
            return False
        start = (created.dwHighDateTime << 32) + created.dwLowDateTime
        return start <= written and wait(process, 0) == 258  # WAIT_TIMEOUT
    finally:
        close(process)


@contextmanager
def exclusive_checkpoint(path: Path, *, create: bool) -> Iterator[Callable[[], None]]:
    """Pin the writer lock exclusively until public evidence has been invalidated."""
    access = 0xC0000000 | (0x10000 if create else 0)
    with _native_handle(path, access, 0, 1 if create else 3, delete_on_close=create) as handle:
        # FILE_STANDARD_INFO starts with two LARGE_INTEGERs and NumberOfLinks.
        info = (win.DWORD * 6)()
        check = _signature(
            _library("kernel32"),
            "GetFileInformationByHandleEx",
            win.BOOL,
            win.HANDLE,
            ct.c_int,
            win.LPVOID,
            win.DWORD,
        )
        if not check(handle, 1, ct.byref(info), ct.sizeof(info)) or (not create and info[4] != 1):
            raise UnsafeHandle(str(path))
        yield lambda: _set_file(handle, 6, ct.c_longlong(0))  # FileEndOfFileInfo
