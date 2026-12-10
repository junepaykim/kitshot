"""Discover FM saves and copy stable snapshots without writing to the source folder."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from contextlib import suppress
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from kitshot.datasource.base import SaveBusyError, SaveReadError
from kitshot.platform.fm_paths import UnsafeOutputPath, require_outside_fm

# FM27 keeps the previous save under this name when one is overwritten.
_BACKUP_PREFIX = "last save overwrite backup"


def list_saves(games_dirs: Path | Iterable[Path]) -> list[Path]:
    """Career saves in the game's saves folder, or in several (the local one and the cloud
    ones, FEAT-023), newest first; of two as new, the one in the earlier folder first. A
    folder that does not exist has none."""
    folders = (games_dirs,) if isinstance(games_dirs, Path) else tuple(games_dirs)
    saves = [
        p
        for folder in folders
        if folder.is_dir()
        for p in folder.glob("*.fm")
        if p.is_file() and not p.name.lower().startswith(_BACKUP_PREFIX)
    ]
    # A stable sort, also in reverse: equally new saves keep the folders' order.
    return sorted(saves, key=lambda p: p.stat().st_mtime, reverse=True)


def find_latest_save(games_dirs: Path | Iterable[Path]) -> Path | None:
    """The newest save in one folder or several (`list_saves`); None if there is none."""
    saves = list_saves(games_dirs)
    return saves[0] if saves else None


def _signature(path: Path) -> tuple[int, int]:
    st = path.stat()
    return st.st_size, st.st_mtime_ns


def _single_file(info: os.stat_result) -> bool:
    return stat.S_ISREG(info.st_mode) and info.st_nlink <= 1


@dataclass(frozen=True, slots=True)
class ManagedSnapshot:
    """Identity of one copy made by Kitshot."""

    name: str
    size: int
    mtime_ns: int
    dev: int | None = None
    ino: int | None = None
    source: str | None = None

    @classmethod
    def of(cls, path: Path, *, source: Path | None = None) -> ManagedSnapshot:
        info = path.lstat()
        return cls(
            path.name,
            info.st_size,
            info.st_mtime_ns,
            info.st_dev if info.st_ino else None,
            info.st_ino or None,
            str(source) if source is not None else None,
        )

    def matches(self, info: os.stat_result) -> bool:
        if not _single_file(info) or (info.st_size, info.st_mtime_ns) != (self.size, self.mtime_ns):
            return False
        if self.ino and info.st_ino:
            return info.st_ino == self.ino and (self.dev is None or info.st_dev == self.dev)
        return True


def _managed_by_fold(managed: Mapping[str, ManagedSnapshot]) -> dict[str, list[ManagedSnapshot]]:
    by_fold: dict[str, list[ManagedSnapshot]] = {}
    for record in managed.values():
        by_fold.setdefault(record.name.casefold(), []).append(record)
    return by_fold


def _matches_managed(
    path: Path, info: os.stat_result, managed_by_fold: Mapping[str, list[ManagedSnapshot]]
) -> bool:
    return any(record.matches(info) for record in managed_by_fold.get(path.name.casefold(), ()))


def check_directory(
    path: Path, expected: os.stat_result | None = None, *, allow_links: bool = True
) -> os.stat_result:
    """Check directory identity across a copy or parse. Pruning also rejects linked roots."""
    info = path.stat() if allow_links else path.lstat()
    if not stat.S_ISDIR(info.st_mode) or (not allow_links and path.is_junction()):
        raise SaveReadError(f"unsafe linked or non-directory snapshots folder: {path}")
    if expected is not None and not os.path.samestat(info, expected):
        raise SaveReadError(f"snapshots folder was replaced: {path}")
    return info


def prepare_directory(snapshots_dir: Path, fm_user_dir: Path | None) -> tuple[Path, os.stat_result]:
    """Check the configured directory before creation and capture its identity for later checks."""
    allow_links = fm_user_dir is not None
    existing = None
    if snapshots_dir.exists() or snapshots_dir.is_symlink() or snapshots_dir.is_junction():
        existing = check_directory(snapshots_dir, allow_links=allow_links)
    root = snapshots_dir.resolve()
    require_outside_fm(fm_user_dir, snapshots_dir, root)
    snapshots_dir.mkdir(parents=True, exist_ok=True)
    return root, check_directory(snapshots_dir, existing, allow_links=allow_links)


def _destination_info(
    path: Path, managed_by_fold: Mapping[str, list[ManagedSnapshot]] | None
) -> os.stat_result | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if managed_by_fold is not None and not _matches_managed(path, info, managed_by_fold):
        raise SaveReadError(f"snapshot destination was replaced: {path}")
    return info


def _matches_snapshot(
    path: Path,
    signature: tuple[int, int],
    managed_by_fold: Mapping[str, list[ManagedSnapshot]] | None,
    *,
    source: Path | None = None,
) -> bool:
    info = _destination_info(path, managed_by_fold)
    if info is None or not _single_file(info) or (info.st_size, info.st_mtime_ns) != signature:
        return False
    if source is None:
        return True
    if managed_by_fold is not None:
        return any(
            record.source == str(source) and record.matches(info)
            for record in managed_by_fold.get(path.name.casefold(), ())
        )
    # Standalone callers have no record of which same-named source produced this copy.
    with source.open("rb") as original, path.open("rb") as copied:
        while block := original.read(1024 * 1024):
            if block != copied.read(len(block)):
                return False
        return not copied.read(1)


def _discard_partial(partial: Path, recheck_directory: Callable[[], None]) -> None:
    with suppress(OSError, SaveReadError, UnsafeOutputPath):
        recheck_directory()
        if _single_file(partial.lstat()):
            partial.unlink()


def _copy_if_stable(
    source: Path,
    dest: Path,
    before: tuple[int, int],
    recheck_directory: Callable[[], None],
    managed_by_fold: Mapping[str, list[ManagedSnapshot]] | None,
) -> bool:
    # Each attempt owns its inode. Orphans after a killed sync match the normal prune pattern.
    recheck_directory()
    with tempfile.NamedTemporaryFile(dir=dest.parent, suffix=".fm.part", delete=False) as stream:
        staging = Path(stream.name)
    try:
        recheck_directory()
        shutil.copyfile(source, staging)
        if _signature(source) != before:
            return False
        recheck_directory()
        # A standalone cleanup may have removed our temporary file while the copy was open.
        with suppress(FileNotFoundError):
            copied = staging.lstat()
            if _single_file(copied) and copied.st_size == before[0]:
                os.utime(staging, ns=(copied.st_atime_ns, before[1]))
                recheck_directory()
                _destination_info(dest, managed_by_fold)
                os.replace(staging, dest)
                return True
        return False
    finally:
        _discard_partial(staging, recheck_directory)


def copy_snapshot(
    source: Path,
    snapshots_dir: Path,
    *,
    fm_user_dir: Path | None = None,
    managed: Mapping[str, ManagedSnapshot] | None = None,
    attempts: int = 3,
    settle_seconds: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """Copy a save into snapshots_dir, or reuse its matching stable copy.

    The source is only read. The copy keeps the source's modification time. If the source's
    size or modification time changes during the copy, wait and try again.
    """
    source = source.resolve()
    allow_links = fm_user_dir is not None
    root, directory = prepare_directory(snapshots_dir, fm_user_dir)

    def recheck_directory() -> None:
        check_directory(snapshots_dir, directory, allow_links=allow_links)
        if snapshots_dir != root:
            check_directory(root, directory, allow_links=allow_links)
        require_outside_fm(fm_user_dir, snapshots_dir, root)

    recheck_directory()
    dest = root / source.name
    if dest == source:
        raise ValueError("the snapshot would overwrite its source")
    managed_by_fold = _managed_by_fold(managed) if managed is not None else None
    if managed_by_fold is not None:
        # A same-named user file can even match the game's size and time. Neither
        # overwrite it nor adopt it as a managed copy that could later be pruned.
        user_names = set()
        for path in root.iterdir():
            with suppress(OSError):
                if _matches_managed(path, path.lstat(), managed_by_fold):
                    continue
            user_names.add(path.name.casefold())
        if dest.name.casefold() in user_names:
            source_key = hashlib.sha256(os.fsencode(source)).hexdigest()
            dest = root / f"kitshot-{source_key}.fm"
            number = 1
            while dest.name.casefold() in user_names:
                dest = root / f"kitshot-{source_key}-{number}.fm"
                number += 1
    partial = dest.with_name(dest.name + ".part")
    for attempt in range(attempts):
        recheck_directory()
        before = _signature(source)
        if _matches_snapshot(dest, before, managed_by_fold, source=source):
            if _signature(source) == before:
                _discard_partial(partial, recheck_directory)
                recheck_directory()
                if _matches_snapshot(dest, before, managed_by_fold):
                    return dest
        else:
            # An interrupted copy may have left a regular temporary file here.
            with suppress(FileNotFoundError):
                if not _single_file(partial.lstat()):
                    raise SaveReadError(
                        f"cannot overwrite linked or non-regular snapshot temporary file: {partial}"
                    )
            if _copy_if_stable(source, dest, before, recheck_directory, managed_by_fold):
                _discard_partial(partial, recheck_directory)
                return dest
        if attempt + 1 < attempts:
            sleep(settle_seconds)
    _discard_partial(partial, recheck_directory)
    raise SaveBusyError(f"{source.name} kept changing while it was copied; is FM27 saving?")


def read_manifest(path: Path) -> dict[str, ManagedSnapshot]:
    """Only recorded identities grant permission to replace or prune save files."""
    try:
        document = json.loads(path.read_bytes())
    except (OSError, UnicodeDecodeError, ValueError, TypeError, RecursionError):
        return {}
    if not isinstance(document, dict) or document.get("version") != 2:
        return {}
    entries = document.get("entries")
    if not isinstance(entries, list):
        return {}
    managed = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        name, size, mtime_ns = entry.get("name"), entry.get("size"), entry.get("mtime_ns")
        dev, ino = entry.get("dev"), entry.get("ino")
        if (
            not isinstance(name, str)
            or name in ("", ".", "..")
            or "/" in name
            or "\\" in name
            or "\x00" in name
            or Path(name).name != name
            or type(size) is not int
            or size < 0
            or type(mtime_ns) is not int
            or (dev is not None and type(dev) is not int)
            or (ino is not None and type(ino) is not int)
        ):
            continue
        try:
            os.fsencode(name)
        except UnicodeEncodeError:
            continue
        source = entry.get("source")
        managed[name] = ManagedSnapshot(
            name, size, mtime_ns, dev, ino, source if isinstance(source, str) else None
        )
    return managed


def write_manifest(path: Path, managed: Mapping[str, ManagedSnapshot]) -> None:
    entries = [asdict(managed[name]) for name in sorted(managed)]
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete_on_close=False
    ) as stream:
        json.dump({"version": 2, "entries": entries}, stream)
        stream.close()  # Windows requires the temporary file to be closed before replacement.
        os.replace(stream.name, path)


def prune_snapshots(
    snapshots_dir: Path,
    *,
    keep: Path | Collection[Path] = (),
    managed: Mapping[str, ManagedSnapshot] | None = None,
) -> list[Path]:
    """Remove managed save copies and orphaned copy temporaries directly inside snapshots_dir."""
    kept = (keep,) if isinstance(keep, Path) else keep
    names = {path.name.casefold() for path in kept}
    managed_by_fold = _managed_by_fold(managed or {})
    resolved = set()
    kept_stats = []
    for path in kept:
        with suppress(OSError, RuntimeError):
            resolved.add(path.resolve())
        with suppress(OSError):
            kept_stats.append(path.stat())

    removed = []
    with suppress(OSError, SaveReadError):
        directory = check_directory(snapshots_dir, allow_links=False)
        entries = list(snapshots_dir.iterdir())
        for path in entries:
            name = path.name.casefold()
            if name in names or not name.endswith((".fm", ".fm.part")):
                continue
            with suppress(OSError, RuntimeError):
                if path.resolve() in resolved:
                    continue
                check_directory(snapshots_dir, directory, allow_links=False)
                info = path.lstat()
                if not _single_file(info):
                    continue
                if name.endswith(".fm") and not _matches_managed(path, info, managed_by_fold):
                    continue
                if info.st_ino and any(os.path.samestat(info, other) for other in kept_stats):
                    continue
                path.unlink()
                removed.append(path)
    return removed


@dataclass(frozen=True, slots=True)
class SaveVersion:
    """One version of a save file: its path, size and modification time."""

    path: Path
    size: int
    mtime_ns: int
    mtime: float

    @classmethod
    def of(cls, path: Path) -> SaveVersion:
        st = path.stat()
        return cls(path, st.st_size, st.st_mtime_ns, st.st_mtime)

    def saved_at(self) -> str:
        return datetime.fromtimestamp(self.mtime).strftime("%Y-%m-%d %H:%M")
