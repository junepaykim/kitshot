"""Read the FM runtime's local result. Only an explicit recheck invalidates its checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from kitshot.platform import portrait_plugin_windows as windows
from kitshot.platform.portrait_plugin import (
    PLUGIN_PATH,
    GameObservation,
    UnsafePath,
    check_directories,
    checked_stat,
)
from kitshot.platform.portrait_plugin_files import locked_directories, mutation_file

_LIMIT = 4096
_STAGES = {
    "pending": ("binding.awaiting-opportunity",),
    "checking": ("hook.patch", "resource.open", "assign.widget"),
    "assigned": ("binding.assigned",),
    "incompatible": (
        "hook.platform",
        "hook.interop",
        "hook.patch",
        "interop.redirected",
        "interop.stale-cache",
        "interop.mixed-cache",
        "interop.mixed-assemblies",
        "interop.assembly-origin",
        "interop.signature",
        "interop.collection-signature",
        "interop.native-type",
        "interop.hook-pointer",
        "interop.native-hook",
        "interop.ambiguous-native-hook",
    ),
    "failed": (
        "session.interrupted",
        "hook.arguments",
        "target.describe",
        "resource.subsystem",
        "resource.open",
        "binding.watch",
        "binding.poll",
        "binding.detach",
        "assign.warm",
        "assign.widget-rejected",
        "assign.binding-changed",
    ),
}
_INPUTS = {
    "game_assembly_sha256": "GameAssembly.dll",
    "fm_exe_sha256": "fm.exe",
    "metadata_sha256": "fm_Data/il2cpp_data/Metadata/global-metadata.dat",
    "loader_sha256": "BepInEx/core/BepInEx.Unity.IL2CPP.dll",
    "dll_sha256": PLUGIN_PATH,
}
_STAMP = "BepInEx/interop/assembly-hash.txt"


@dataclass(frozen=True)
class ProbeResult:
    state: str = "pending"
    stage: str = ""
    combination: str = field(default="", compare=False)


def _combination(record: dict) -> str:
    identity = {key: value for key, value in record.items() if key not in ("pid", "state", "stage")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def combination_inputs(game: GameObservation) -> tuple[tuple[int, ...], ...]:
    """Cheap change guard for the FM inputs during an already verified DLL swap."""
    root = game.root
    assert root
    stamp = root / _STAMP
    try:
        check_directories(stamp.parent)
        ticks = _ticks(checked_stat(stamp))
    except FileNotFoundError:
        ticks = 0  # The runtime records a missing interop stamp as zero.
    identities = [(ticks,)]
    for key, name in _INPUTS.items():
        if key != "dll_sha256":
            path = root / name
            check_directories(path.parent)
            identities.append(_identity(checked_stat(path)))
    return tuple(identities)


def current_combination(game: GameObservation, digest: str) -> str | None:
    """Fingerprint an offer before installation using the runtime's combination key."""
    root = game.root
    if not root or not game.loader_version:
        return None
    try:
        before = combination_inputs(game)
        identity = {
            "schema": 1,
            "probe_revision": 1,
            "installation_key": installation_key(root),
            "loader_identity": game.loader_version,
            "dll_sha256": digest,
            "interop_stamp": before[0][0],
        }
        for key, name in _INPUTS.items():
            if key != "dll_sha256":
                with (root / name).open("rb") as stream:
                    identity[key] = hashlib.file_digest(stream, "sha256").hexdigest()
        return _combination(identity) if before == combination_inputs(game) else None
    except (OSError, ValueError):
        return None


def installation_key(root: PurePath) -> str:
    """The detector has already rejected redirected or noncanonical installations."""
    path = str(root).replace("/", "\\")
    normalized = "".join(c.lower() if "A" <= c <= "Z" else c for c in path)
    return hashlib.sha256(normalized.encode()).hexdigest()


def _result_path(root: Path, local: Path | None) -> Path:
    if local is None:
        value = os.getenv("LOCALAPPDATA")
        if not value or os.name != "nt":
            raise UnsafePath("Local application data unavailable")
        local = Path(value)
    directory = local / "Kitshot" / "manager-portrait"
    if directory.is_relative_to(root):
        raise UnsafePath(str(directory))
    ancestor = check_directories(directory, allow_missing=True)
    if ancestor.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise UnsafePath(str(directory))
    return directory / f"{installation_key(root)}.json"


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate evidence field")
    return result


def _ticks(info: os.stat_result) -> int:
    return info.st_mtime_ns // 100 + 116444736000000000


def _read(path: Path) -> tuple[dict, int]:
    try:
        before = checked_stat(path, single_link=True)
        if before.st_size > _LIMIT:
            return {}, 0
        if os.name == "nt":
            data = windows.read_shared(path, _LIMIT + 1)
        else:
            with path.open("rb") as stream:
                data = stream.read(_LIMIT + 1)
        if len(data) > _LIMIT or _identity(before) != _identity(
            checked_stat(path, single_link=True)
        ):
            return {}, 0
        record = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
        if (
            isinstance(record, dict)
            and isinstance(record.get("state"), str)
            and record.get("stage") in _STAGES.get(record["state"], ())
            and type(record.get("pid")) is int
            and 0 < record["pid"] < 2**31
        ):
            return record, _ticks(before)
    except (FileNotFoundError, ValueError, RecursionError):
        pass
    return {}, 0


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def read_result(game: GameObservation, dll_sha256: str, local: Path | None = None) -> ProbeResult:
    """Validate against current files, including on known builds. Never read the lock."""
    root = game.root
    assert root is not None
    paths = {key: root / name for key, name in _INPUTS.items()}
    try:
        for item in paths.values():
            check_directories(item.parent)
            checked_stat(item)
            # The plugin cannot produce a result if it cannot open an input.
            with item.open("rb") as stream:
                if not stream.read(1):
                    return ProbeResult("identity")
    except (OSError, ValueError):
        return ProbeResult("identity")
    try:
        result = _result_path(root, local)
        record, written = _read(result)
    except (OSError, ValueError):
        return ProbeResult("storage")
    stamp = root / _STAMP
    try:
        check_directories(stamp.parent)
        ticks = _ticks(checked_stat(stamp))
    except UnsafePath:
        return ProbeResult("identity")
    except OSError:
        ticks = 0
    pending = ProbeResult() if ticks else ProbeResult("cache")
    expected = {
        "schema": 1,
        "probe_revision": 1,
        "installation_key": result.stem,
        "loader_identity": game.loader_version,
        "dll_sha256": dll_sha256,
        "interop_stamp": ticks,
    }
    if (
        not game.loader_version
        or record.keys() != expected.keys() | paths.keys() | {"state", "stage", "pid"}
        or any(type(record[k]) is not type(v) or record[k] != v for k, v in expected.items())
        or (not ticks and record["state"] != "incompatible")
    ):
        return pending
    try:
        # Revalidate every input after streaming the large binaries. Never combine two builds.
        before = {k: _identity(checked_stat(path)) for k, path in paths.items()}
        for key, path in paths.items():
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != record[key]:
                    return pending
        if any(before[k] != _identity(checked_stat(path)) for k, path in paths.items()):
            return pending
        if ticks and ticks != _ticks(checked_stat(stamp)):
            return pending
    except (OSError, ValueError):
        return ProbeResult("identity")
    # A failure may have superseded a previous assignment while we hashed FM.
    try:
        if _read(result) != (record, written):
            return pending
    except OSError:
        return ProbeResult("storage")
    state = record["state"]
    if state == "checking":
        try:
            if not windows.live_game(record["pid"], root / "fm.exe", written):
                return pending
        except OSError:
            return pending
    if state in ("assigned", "checking") and (game.reasons or game.loader != "ready"):
        return ProbeResult("identity")
    return ProbeResult(state, record["stage"], _combination(record))


@contextmanager
def _checkpoint(path: Path, exists: bool) -> Iterator[Callable[[], None]]:
    if os.name == "nt":
        with windows.exclusive_checkpoint(path, create=not exists) as clear:
            yield clear
        return
    import fcntl

    flags = os.O_RDWR | os.O_NOFOLLOW
    if not exists:
        flags |= os.O_EXCL | os.O_CREAT
    with os.fdopen(os.open(path, flags, 0o600), "r+b") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield lambda: stream.truncate(0)
        finally:
            if not exists:
                path.unlink()


def clear_result(root: Path, local: Path | None, check_closed: Callable[[], None]) -> None:
    """Acquire both files before clearing either. Keep a writer out until both are gone."""
    check_closed()
    path = _result_path(root, local)
    lock = path.with_suffix(".json.lock")
    try:
        check_directories(path.parent)
    except FileNotFoundError:
        return
    with locked_directories(path.parent), ExitStack() as stack:
        try:
            checked_stat(lock, single_link=True)
            exists = True
        except FileNotFoundError:
            exists = False
        try:
            checked_stat(path, single_link=True)
            published = True
        except FileNotFoundError:
            published = False
        if not (exists or published):
            return
        # Reserve a missing lock temporarily to close the writer-start race.
        clear = stack.enter_context(_checkpoint(lock, exists))
        public = stack.enter_context(mutation_file(path)) if published else None
        check_closed()
        clear()
        if public is not None:
            public.remove()
