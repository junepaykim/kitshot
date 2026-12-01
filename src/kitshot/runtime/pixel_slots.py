"""Bounded, companion-owned RGB handoff files shared with a single GPU endpoint."""

from __future__ import annotations

import errno
import mmap
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event
from typing import TYPE_CHECKING, BinaryIO
from uuid import uuid4

from kitshot.core.settings_values import DETAIL_SIZES, RENDER_SIZES
from kitshot.platform.fm_paths import require_outside_fm

if TYPE_CHECKING:
    from PIL.Image import Image

_SLOT_NAME = re.compile(r"worker-slots/[0-9a-f]{32}-(?:candidate-[01]|master)\.rgb")
_MAX_PIXELS = max(
    w * h
    for sizes in (RENDER_SIZES, *DETAIL_SIZES.values())
    if sizes is not None
    for w, h in sizes.values()
)


def _path(data_dir: Path, name: str) -> Path:
    if _SLOT_NAME.fullmatch(name) is None:
        raise ValueError("Unknown RGB slot")
    path = data_dir.resolve() / name
    if path.resolve() != path:
        raise ValueError(f"RGB slot must be inside Kitshot data: {name}")
    return path


def _reserve(stream: BinaryIO, size: int) -> None:
    allocate = getattr(os, "posix_fallocate", None)
    if allocate is not None:
        try:
            allocate(stream.fileno(), 0, size)
            return
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    # A filesystem without preallocation can still safely receive ordinary writes.
    stream.truncate(size)


def write_slot(data_dir: Path, slot: str, image: Image) -> None:
    """The GPU owns this slot exclusively until its submit message or its exit."""
    path = _path(data_dir, slot)
    with path.open("r+b") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise ValueError("RGB slot must be a private regular file")
        if info.st_size != image.width * image.height * 3:
            raise ValueError("RGB slot size changed")
        rgb = image if image.mode == "RGB" else image.convert("RGB")
        # A sparse slot (or a copy-on-write filesystem) can run out of space here.
        # write() reports ENOSPC; dirtying an mmap page could terminate the GPU with SIGBUS.
        stream.write(rgb.tobytes())


@dataclass
class _Lease:
    claim: str
    size: tuple[int, int]
    submitted: bool = False


class PixelSlots:
    def __init__(self, data_dir: Path, fm_user_dir: Path | None = None) -> None:
        self.data_dir = data_dir
        self._available = Condition()
        self._leases: dict[str, _Lease] = {}
        # A replacement never creates a file at a name its predecessor gave to a GPU.
        # Even a writer orphaned by an abrupt supervisor exit cannot populate a new lease.
        prefix = f"worker-slots/{uuid4().hex}"
        self._names = {
            "candidate": (f"{prefix}-candidate-0.rgb", f"{prefix}-candidate-1.rgb"),
            "master": (f"{prefix}-master.rgb",),
        }
        scratch = data_dir.resolve() / "worker-slots"
        if scratch.resolve() != scratch:
            raise ValueError("RGB slots must be inside Kitshot data")
        require_outside_fm(fm_user_dir, scratch)
        # The exclusive companion lock allows cold-start cleanup of interrupted transfers.
        for stale in scratch.glob("*.rgb"):
            name = f"worker-slots/{stale.name}"
            if _SLOT_NAME.fullmatch(name):
                require_outside_fm(fm_user_dir, stale)
                _path(data_dir, name).unlink(missing_ok=True)

    def wake_waiters(self) -> None:
        with self._available:
            self._available.notify_all()

    def acquire(
        self,
        claim: str,
        kind: str,
        width: int,
        height: int,
        interrupted: Event,
        *,
        wait_for_capacity: bool = True,
    ) -> str | None:
        if min(width, height) <= 0 or width * height > _MAX_PIXELS:
            raise ValueError(f"Invalid RGB dimensions {width}x{height}")
        names = self._names[kind]
        with self._available:
            if wait_for_capacity:
                self._available.wait_for(
                    lambda: interrupted.is_set() or any(n not in self._leases for n in names)
                )
            if interrupted.is_set():
                raise InterruptedError("RGB transfer interrupted")
            name = next((n for n in names if n not in self._leases), None)
            if name is None:
                return None
            path = _path(self.data_dir, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with path.open("xb") as stream:
                    _reserve(stream, width * height * 3)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            self._leases[name] = _Lease(claim, (width, height))
            return name

    def submit(self, claim: str, name: str, kind: str) -> None:
        with self._available:
            lease = self._leases.get(name)
            if (
                not lease
                or name not in self._names[kind]
                or lease.claim != claim
                or lease.submitted
            ):
                raise ValueError("RGB slot does not belong to this handoff")
            lease.submitted = True

    def read(self, name: str) -> Image:
        from PIL import Image

        with self._available:
            size = self._leases[name].size
        path = _path(self.data_dir, name)
        with (
            path.open("rb") as stream,
            mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as view,
        ):
            return Image.frombytes("RGB", size, view)

    def release(self, name: str) -> None:
        with self._available:
            try:
                _path(self.data_dir, name).unlink(missing_ok=True)
            finally:
                del self._leases[name]
                self._available.notify_all()

    def discard_unsubmitted(self, claim: str) -> None:
        with self._available:
            for name, lease in list(self._leases.items()):
                if lease.claim == claim and not lease.submitted:
                    self.release(name)
