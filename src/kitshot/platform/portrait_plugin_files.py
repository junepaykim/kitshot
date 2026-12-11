"""Inspected DLL identities and narrowly scoped mutations for the optional FM plug-in."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from kitshot.platform import portrait_plugin_windows as windows
from kitshot.platform.portrait_plugin import (
    FileId,
    UnsafePath,
    check_directories,
    checked_stat,
    file_id,
    validate_path,
)

MAX_DLL_BYTES = 32 * 1024 * 1024


@dataclass(frozen=True)
class FileEvidence:
    file_id: FileId
    size: int
    sha256: str


def directory_identity(path: Path) -> FileId | None:
    try:
        check_directories(path)
        return file_id(checked_stat(path, directory=True))
    except FileNotFoundError:
        return None


def _evidence(stream: BinaryIO, identity: FileId) -> FileEvidence:
    stream.seek(0)
    data = stream.read(MAX_DLL_BYTES + 1)
    if len(data) > MAX_DLL_BYTES:
        raise UnsafePath("DLL exceeds the supported size")
    return FileEvidence(identity, len(data), hashlib.sha256(data).hexdigest())


def inspect_file(path: Path) -> FileEvidence | None:
    try:
        check_directories(path.parent)
        before = checked_stat(path, single_link=True)
        with path.open("rb") as stream:
            value = _evidence(stream, file_id(before))
        after = checked_stat(path, single_link=True)
    except FileNotFoundError:
        return None
    if (before.st_dev, before.st_ino, before.st_mtime_ns, before.st_size) != (
        after.st_dev,
        after.st_ino,
        after.st_mtime_ns,
        after.st_size,
    ):
        raise UnsafePath("File changed while inspecting its identity")
    return value


@contextmanager
def locked_directories(path: Path) -> Iterator[None]:
    """On Windows, pin each existing ancestor against rename and reject reparse points."""
    validate_path(path)
    with ExitStack() as stack:
        for directory in (*reversed(path.parents), path):
            if os.name == "nt":
                stack.enter_context(windows.directory_handle(directory))
            checked_stat(directory, directory=True)
        yield


@dataclass
class MutationFile:
    path: Path
    stream: BinaryIO
    identity: FileId
    handle: int | None = None
    preserved: bool = False

    def evidence(self) -> FileEvidence:
        return _evidence(self.stream, self.identity)

    def is_prefix_of(self, data: bytes) -> bool:
        self.stream.seek(0)
        part = self.stream.read(len(data) + 1)
        return data.startswith(part)

    def preserve(self) -> None:
        if self.handle is not None:
            windows.keep_created_handle(self.handle)
        self.preserved = True

    def write(self, data: bytes) -> None:
        self.stream.write(data)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def rename(self, destination: Path) -> None:
        if destination.parent != self.path.parent:
            raise UnsafePath(str(destination))
        if self.handle is not None:
            windows.rename_handle(self.handle, destination)
        else:
            # Offline fixture path. The two links refer to one inode until unlink.
            self._recheck()
            os.link(self.path, destination)
            self.path.unlink()
        self.path = destination

    def remove(self) -> None:
        if self.handle is not None:
            windows.delete_handle(self.handle)
        else:
            self._recheck()
            self.path.unlink()

    def _recheck(self) -> None:
        check_directories(self.path.parent)
        if self.identity != file_id(checked_stat(self.path, single_link=True)):
            raise UnsafePath(str(self.path))


@contextmanager
def mutation_file(path: Path, *, create: bool = False) -> Iterator[MutationFile]:
    """Verify regular, single-link files and keep the native mutation handle open."""
    if os.name == "nt":
        with windows.mutation_handle(path, create=create) as (handle, stream):
            info = os.fstat(stream.fileno())
            identity = file_id(info)
            if info.st_nlink != 1 or identity != file_id(checked_stat(path, single_link=True)):
                raise UnsafePath(str(path))
            yield MutationFile(path, stream, identity, handle)
    else:
        if not create:
            checked_stat(path, single_link=True)
        flags = os.O_CREAT | os.O_EXCL | os.O_RDWR if create else os.O_RDONLY
        fd = os.open(path, flags | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "r+b" if create else "rb") as stream:
            identity = file_id(os.fstat(stream.fileno()))
            if identity != file_id(checked_stat(path, single_link=True)):
                raise UnsafePath(str(path))
            file = MutationFile(path, stream, identity)
            try:
                yield file
            finally:
                if create and not file.preserved:
                    file.remove()
