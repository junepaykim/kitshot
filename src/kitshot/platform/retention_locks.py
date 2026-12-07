"""Short, nonblocking exclusion for portrait cleanup across threads and processes."""

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

from kitshot.platform.locking import LockBusy, file_lock

SLOTS = 64
_REDIRECT_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)


class _Pool:
    def __init__(self) -> None:
        self.locks = tuple(Lock() for _ in range(SLOTS))


_pools: WeakValueDictionary[Path, _Pool] = WeakValueDictionary()
_guard = Lock()


def is_redirect(info: os.stat_result) -> bool:
    """Identify symlinks and Windows junctions while allowing cloud placeholders."""
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
        and getattr(info, "st_reparse_tag", 0) in _REDIRECT_TAGS
    )


def private_path(root: Path, path: Path) -> Path:
    """Reject redirection in any existing component below root."""
    relative = path.relative_to(root)
    if not relative.parts or ".." in relative.parts:
        raise ValueError(f"Invalid private path: {path}")
    current = root
    for part in relative.parts:
        current /= part
        try:
            info = current.lstat()
        except FileNotFoundError:
            break
        if is_redirect(info):
            raise ValueError(f"Redirected private path: {current}")
    return path


def private_root(data_dir: Path) -> Path:
    """Check the configured directory itself before creating any private state beneath it."""
    root = data_dir.absolute()
    return root if root == root.parent else private_path(root.parent, root)


@contextmanager
def retention_slot(data_dir: Path, image_id: int) -> Iterator[None]:
    """Hold one of the installation's 64 slots, without waiting on a collision."""
    root = private_root(data_dir)
    slot = image_id % SLOTS
    with _guard:
        pool = _pools.get(root)
        if pool is None:
            pool = _pools[root] = _Pool()
    lock = pool.locks[slot]
    if not lock.acquire(blocking=False):
        raise LockBusy(f"Retention slot {slot} is busy")
    try:
        path = private_path(root, root / "locks" / f"retention-{slot}.lock")
        with file_lock(path, blocking=False):
            yield
    finally:
        lock.release()
