"""Bounded thumbnail cache (FEAT-013 step 5): two generation buckets of 64 MiB each.

Every derived picture the web pages ask for (WebP thumbnails, cutouts and full-size card
PNGs) is content-addressed by its sources, so a cached entry never changes. It lives in one
of two generation folders under `data/thumb-cache/`:

- A hit opens the entry in the current or previous generation and reads its bytes. It does
  no SQLite write, records no access time and takes no lock: once open, its bytes are served
  even if another process retires that generation meanwhile (Windows then refuses that
  file's deletion, and reclamation retries it later).
- A miss encodes once outside every lock, then admits the bytes under a cross-process lock by
  their actual length. The byte count is reserved in `state.json` before the file is written,
  so a crash can only over-count; a stray temp is reclaimed with its generation.
- When the current generation would exceed its budget it becomes the previous one and the
  former previous generation retires. Retired files are deleted in bounded chunks on later
  admissions. Until enough is reclaimed, a miss is served directly without admission; the
  retiring bytes count against the budget. An entry over `oversize` always bypasses.
- The pre-upgrade flat `data/thumbs/` folder retires the same way, as one resumable
  generation of unknown size, as do generation folders a lost `state.json` no longer names.

Nothing walks an image tree: reclamation lists only a retiring generation's own folder, and
stops after a fixed number of entries.
"""

from __future__ import annotations

import json
import os
import re
import threading
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from kitshot.platform.locking import file_lock

BUCKET_BYTES = 64 * 1024 * 1024
OVERSIZE_BYTES = 8 * 1024 * 1024
"""Bigger than any 1024-high card PNG; such an entry is served without caching."""
RECLAIM_CHUNK = 64
"""Deletions per admission; at most four times as many folder entries are examined."""
LEGACY = "legacy"
STATE = "state.json"
LOCK = ".lock"
_GENERATION = re.compile(r"g(\d+)")
_ENTRY = re.compile(r"[0-9a-f]{20}(?:-\d+)?\.(?:webp|png)")


@dataclass
class _State:
    current: int = 1
    previous: int | None = None
    sizes: dict[int, int] = field(default_factory=lambda: {1: 0})
    """Reserved bytes per sized generation: current, previous and retiring."""
    retiring: list[int] = field(default_factory=list)
    unsized: list[str] = field(default_factory=list)
    """Generation folders of unknown size still to delete: `legacy` or `g<N>`."""

    @property
    def total(self) -> int:
        return sum(self.sizes.values())

    def to_json(self) -> str:
        return json.dumps(
            {
                "version": 1,
                "current": self.current,
                "previous": self.previous,
                "sizes": {str(k): v for k, v in self.sizes.items()},
                "retiring": self.retiring,
                "unsized": self.unsized,
            }
        )

    @classmethod
    def parse(cls, text: str) -> _State:
        raw = json.loads(text)
        if not isinstance(raw, dict) or raw.get("version") != 1:
            raise ValueError("unknown thumbnail cache state")
        state = cls(
            current=int(raw["current"]),
            previous=None if raw["previous"] is None else int(raw["previous"]),
            sizes={int(k): max(0, int(v)) for k, v in raw["sizes"].items()},
            retiring=[int(e) for e in raw["retiring"]],
            unsized=[str(n) for n in raw["unsized"]],
        )
        known = {state.current, *state.retiring}
        if state.previous is not None:
            known.add(state.previous)
        if state.current not in state.sizes or not known <= set(state.sizes):
            raise ValueError("inconsistent thumbnail cache state")
        if any(n != LEGACY and not _GENERATION.fullmatch(n) for n in state.unsized):
            raise ValueError("unknown generation in thumbnail cache state")
        return state


class ThumbCache:
    def __init__(
        self,
        root: Path,
        legacy: Path | None = None,
        *,
        bucket_bytes: int = BUCKET_BYTES,
        oversize: int = OVERSIZE_BYTES,
        chunk: int = RECLAIM_CHUNK,
    ) -> None:
        self.root = root
        self._legacy = legacy
        self.bucket_bytes = bucket_bytes
        self._oversize = min(oversize, bucket_bytes)
        self._chunk = chunk
        self._mutex = threading.Lock()
        self._epochs: tuple[int, ...] | None = None
        """This process's view of (current, previous); refreshed on every admission."""

    # -- reading ------------------------------------------------------------------------

    def lookup(self, name: str) -> bytes | None:
        if not _ENTRY.fullmatch(name):
            raise ValueError(f"not a thumbnail cache entry: {name!r}")
        epochs = self._epochs
        if epochs is None:
            epochs = self._read_epochs()
        for epoch in epochs:
            try:
                with open(self.root / f"g{epoch}" / name, "rb") as stream:
                    return stream.read()
            except (FileNotFoundError, NotADirectoryError):
                continue
            except PermissionError:
                # Windows: being replaced or deleted right now. Try the other generation,
                # else re-encode; the bytes are identical either way.
                continue
        return None

    def get(self, name: str, encode: Callable[[], bytes]) -> bytes:
        """The entry's bytes: a hit, or `encode()` once, admitted when the budget allows."""
        cached = self.lookup(name)
        if cached is not None:
            return cached
        data = encode()
        self.admit(name, data)
        return data

    def _read_epochs(self) -> tuple[int, ...]:
        """First use in this process: a read-only peek; recovery happens on admission."""
        try:
            state = _State.parse((self.root / STATE).read_text(encoding="utf-8"))
        except (OSError, ValueError, KeyError, TypeError):
            return ()
        epochs = (state.current,) + ((state.previous,) if state.previous is not None else ())
        self._epochs = epochs
        return epochs

    # -- admission ----------------------------------------------------------------------

    def admit(self, name: str, data: bytes) -> bool:
        """Store `data` as `name` if it fits; False when it was served without caching."""
        if not _ENTRY.fullmatch(name):
            raise ValueError(f"not a thumbnail cache entry: {name!r}")
        size = len(data)
        if size > self._oversize:
            return False
        with self._mutex, file_lock(self.root / LOCK):
            state, dirty = self._load()
            dirty |= self._reclaim(state)
            folder = self.root / f"g{state.current}"
            if (folder / name).is_file() or (
                state.previous is not None and (self.root / f"g{state.previous}" / name).is_file()
            ):
                self._finish(state, dirty)
                return True
            if state.sizes[state.current] + size > self.bucket_bytes and state.sizes[state.current]:
                self._rotate(state)
                self._reclaim(state)
                dirty = True
                folder = self.root / f"g{state.current}"
            if (
                state.sizes[state.current] + size > self.bucket_bytes
                or state.total + size > 2 * self.bucket_bytes
            ):
                self._finish(state, dirty)
                return False
            # Reserve first: a crash between here and the rename only over-counts.
            state.sizes[state.current] += size
            self._finish(state, True)
            tmp = folder / f".{name}.{uuid4().hex}.part"
            try:
                folder.mkdir(parents=True, exist_ok=True)
                tmp.write_bytes(data)
                os.replace(tmp, folder / name)
            except OSError:
                with suppress(OSError):
                    tmp.unlink(missing_ok=True)
                # A temp that could not be removed keeps its reservation: an error may only
                # over-count, and the bytes are released when its generation retires.
                if not tmp.exists():
                    state.sizes[state.current] -= size
                    self._finish(state, True)
                return False
            return True

    def reclaim(self) -> None:
        """One bounded reclamation step (tests and maintenance)."""
        with self._mutex, file_lock(self.root / LOCK):
            state, dirty = self._load()
            dirty |= self._reclaim(state)
            self._finish(state, dirty)

    def state(self) -> dict:
        """The persisted counters, for tests and diagnostics."""
        with self._mutex, file_lock(self.root / LOCK):
            state, dirty = self._load()
            self._finish(state, dirty)
            return json.loads(state.to_json())

    def _finish(self, state: _State, dirty: bool) -> None:
        if dirty:
            tmp = self.root / f".{STATE}.{uuid4().hex}.tmp"
            tmp.write_text(state.to_json(), encoding="utf-8")
            os.replace(tmp, self.root / STATE)
        self._epochs = (state.current,) + ((state.previous,) if state.previous is not None else ())

    def _load(self) -> tuple[_State, bool]:
        """The persisted state, or a recovered one that retires everything it cannot vouch
        for: the legacy flat cache and any generation folder of unknown size."""
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            return _State.parse((self.root / STATE).read_text(encoding="utf-8")), False
        except (OSError, ValueError, KeyError, TypeError):
            pass  # missing or unreadable: recover below
        found: list[int] = []
        with os.scandir(self.root) as entries:  # only state, lock and generation folders
            for entry in entries:
                match = _GENERATION.fullmatch(entry.name)
                if match and entry.is_dir(follow_symlinks=False):
                    found.append(int(match[1]))
        current = max(found, default=0) + 1
        state = _State(current=current, sizes={current: 0})
        state.unsized = [f"g{e}" for e in sorted(found)]
        if self._legacy is not None and self._legacy.is_dir():
            state.unsized.insert(0, LEGACY)
        return state, True

    def _rotate(self, state: _State) -> None:
        if state.previous is not None:
            state.retiring.append(state.previous)
        state.previous = state.current
        state.current = max(state.sizes) + 1
        state.sizes[state.current] = 0

    def _folder(self, name: str) -> Path | None:
        if name == LEGACY:
            return self._legacy
        return self.root / name

    def _reclaim(self, state: _State) -> bool:
        """Delete up to `chunk` retired files; True when the state changed."""
        budget = [self._chunk, 4 * self._chunk]  # deletions, entries examined
        changed = False
        for name in list(state.unsized):
            folder = self._folder(name)
            done = True if folder is None else self._empty(folder, budget)[0]
            if done:
                state.unsized.remove(name)
                changed = True
            if budget[0] <= 0 or budget[1] <= 0:
                return changed
        for epoch in list(state.retiring):
            done, deleted, held = self._empty(self.root / f"g{epoch}", budget)
            if done:
                state.retiring.remove(epoch)
                state.sizes.pop(epoch, None)
                changed = True
            elif held is not None:
                # Every remaining file was seen: count exactly what is still held open.
                changed |= state.sizes.get(epoch) != held
                state.sizes[epoch] = held
            elif deleted:
                state.sizes[epoch] = max(0, state.sizes.get(epoch, 0) - deleted)
                changed = True
            if budget[0] <= 0 or budget[1] <= 0:
                return changed
        return changed

    def _empty(self, folder: Path, budget: list[int]) -> tuple[bool, int, int | None]:
        """Delete files directly inside `folder` within `budget`. Returns (removed, deleted
        bytes, held): held is the bytes of files that could not be deleted (open on Windows,
        or read-only), known only when every entry was seen."""
        deleted = held = 0
        complete = True
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    if budget[0] <= 0 or budget[1] <= 0:
                        complete = False
                        break
                    budget[1] -= 1
                    if entry.is_dir(follow_symlinks=False):
                        continue  # never descend; rmdir below then keeps the folder
                    size = 0
                    try:
                        size = entry.stat(follow_symlinks=False).st_size
                        os.unlink(entry.path)
                    except FileNotFoundError:
                        continue
                    except OSError:
                        held += size
                        continue
                    budget[0] -= 1
                    deleted += size
        except (FileNotFoundError, NotADirectoryError):
            return True, deleted, 0
        if not complete:
            return False, deleted, None
        try:
            os.rmdir(folder)
        except FileNotFoundError:
            return True, deleted, 0
        except OSError:
            return False, deleted, held
        return True, deleted, 0
