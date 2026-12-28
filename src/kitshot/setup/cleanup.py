"""What Kitshot keeps on this PC besides its program, and removing it (user, 2026-11-29).

The uninstaller (installer/kitshot.iss) runs `python -m kitshot.setup.cleanup` twice: `--list
--out FILE` for the sizes it shows beside its check boxes, then `--remove KEY,...` with the
ones the user ticked. Settings → Advanced → System lists the model files with `stored_models`
and deletes one that is not in use with `remove_model`.

The items, by key:

  pack          Kitshot's pictures in FM27: graphics/kitshot/
                (`pipeline.publish.remove_packs`, under the publish lock).
  data          The data folder: pictures, the database and the settings. Listed only: the
                uninstaller deletes it itself once the program is gone.
  models        Kitshot's model repositories in the Hugging Face cache (`models.REPOS`), never
                the cache itself, which other programs use too.
  python-cache  uv's download cache, shared with any other program that uses uv. `.venv`'s
                files are hardlinks into it, so deleting `.venv` alone frees almost nothing.

`.venv`'s compiled modules are hardlinks to uv's cache files, and Windows refuses to delete
the last name of a loaded module (research.md section 38; older Windows 10 builds, not
checked, may refuse any of its names). As a precaution this module imports only the standard
library and kitshot modules that load nothing compiled from `.venv`, and `remove` cleans uv's
cache first, then the models, then the pack, whose code loads the native extension.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from kitshot.core.settings_values import MASKED_BACKGROUNDS, Paths, StyleSettings
from kitshot.locations import PROJECT_ROOT
from kitshot.platform import fm_paths, procs
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.setup import model_catalog, models
from kitshot.setup.models import HubCache, gigabytes

PACK, DATA, MODELS, PYTHON_CACHE = "pack", "data", "models", "python-cache"
QUANTIZED_CACHE = "quantized-cache"
KEYS = (PACK, DATA, MODELS, PYTHON_CACHE, QUANTIZED_CACHE)
"""In the order the uninstaller lists them."""
REMOVABLE = (PYTHON_CACHE, MODELS, QUANTIZED_CACHE, PACK)
"""What `remove` deletes, in the order it does (see the module docstring)."""

UV_WAITING = "waiting for other uv processes"
"""What uv prints when `uv cache clean` waits for another uv (0.10.0, research.md section 38)."""
CLEAN_TIMEOUT = 600.0
"""Seconds `uv cache clean` may take: an uninstaller must never hang."""

Uv = str | Sequence[str]
"""uv's program, or a command standing in for it (the tests' fake uv)."""


class CleanupError(Exception):
    """Something could not be removed; the message says what and why."""


@dataclass(frozen=True, slots=True)
class Item:
    key: str
    size: int
    """Bytes in its files."""
    where: Path
    """The folder to name: the pack, the data folder, the Hugging Face cache, uv's cache."""


@dataclass(frozen=True, slots=True)
class Outcome:
    key: str
    where: Path | None
    error: str | None = None
    """None: removed, or there was nothing to remove."""

    @property
    def removed(self) -> bool:
        return self.error is None


@dataclass(frozen=True, slots=True)
class StoredModel:
    """A model repository in the Hugging Face cache, for Settings."""

    repo: str
    size: int
    partial: int
    """Bytes of unfinished downloads in it (a download cut short leaves them behind)."""
    in_use: bool
    """A configured portrait model or the published background needs it."""
    roles: tuple[str, ...] = ()
    """Role labels for the repository, empty for background matting or a legacy key lookup."""


def folder_size(path: Path) -> int:
    """Bytes in the files under `path`, without following links or junctions; 0 when it is
    not there. What cannot be read counts as nothing."""
    total = 0
    stack = [path]
    while stack:
        folder = stack.pop()
        try:
            with os.scandir(folder) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            if not entry.is_junction():
                                stack.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _retry_writable(func: Callable[..., Any], path: str, exc: BaseException) -> None:
    """rmtree's onexc: Windows refuses to delete a read-only file; make it writable once."""
    if isinstance(exc, PermissionError):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
            return
        except OSError:
            pass
    raise exc


def remove_tree(path: Path) -> bool:
    """Delete the folder `path`; a link or junction with its name is removed, not what it
    leads to. False when there was nothing there."""
    if path.is_symlink() or path.is_junction():
        path.unlink()
        return True
    if not path.exists():
        return False
    shutil.rmtree(path, onexc=_retry_writable)
    return True


_PUBLISHED = re.compile(r"(transformer|text_encoder)-[0-9a-f]{40}-v[0-9]+")
_STAGING = re.compile(r"\.conversion-[a-z0-9_]{8}")
_COMPONENT_FILES = {"manifest.json", "weights.safetensors"}


def _redirected(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


@contextmanager
def quantized_cache_lock(cache: Path) -> Iterator[None]:
    """Exclude conversion and removal without waiting for another worker.

    Keep the lock beside the cache so removing the cache cannot replace the locked file.
    """
    lock = cache.with_name(f"{cache.name}.lock")
    for path in (*reversed(cache.absolute().parents), cache, lock):
        if _redirected(path):
            raise OSError("Quantized cache path is redirected")
    if lock.exists() and not lock.is_file():
        raise OSError("Invalid quantized cache lock")
    with file_lock(lock, blocking=False):
        yield


def quantized_entry_files(entry: Path) -> list[Path] | None:
    """Recognize only the local codec layout, including interrupted writes.

    None means the entire entry must be left alone. The cache root and its ancestors
    are checked separately by the lock holder (or by read-only inventory).
    """
    staging = _STAGING.fullmatch(entry.name)
    if not staging and not _PUBLISHED.fullmatch(entry.name):
        return None
    if _redirected(entry) or not entry.is_dir():
        return None
    files = list(entry.iterdir())
    if staging and files:
        if len(files) != 1 or files[0].name != "component":
            return None
        component = files[0]
        if _redirected(component) or not component.is_dir():
            return None
        files = list(component.iterdir())
    for file in files:
        if file.name not in _COMPONENT_FILES or _redirected(file):
            return None
        info = file.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            return None
    return files


def remove_quantized_entry(entry: Path) -> None:
    """Under quantized_cache_lock, recheck ownership before unlinking individual files."""
    files = quantized_entry_files(entry)
    if files is None:
        return
    for file in files:
        file.unlink()
    if _STAGING.fullmatch(entry.name) and (entry / "component").exists():
        (entry / "component").rmdir()
    entry.rmdir()


def reclaim_quantized_cache(cache: Path, *, current: Path | None = None) -> None:
    """Under the lock, reclaim staging and obsolete versions of the requested component.

    An explicit cleanup (no current component) removes both kinds of derived weights.
    """
    component = None
    if current is not None:
        match = _PUBLISHED.fullmatch(current.name)
        if current.parent != cache or match is None:
            raise ValueError("Invalid local component path")
        component = match[1]
    if not cache.is_dir():
        return
    for entry in cache.iterdir():
        published = _PUBLISHED.fullmatch(entry.name)
        if entry == current or (component and published and published[1] != component):
            continue
        remove_quantized_entry(entry)
    if current is None and not any(cache.iterdir()):
        cache.rmdir()


def _quantized_size(cache: Path) -> int | None:
    try:
        if any(_redirected(p) for p in (*cache.absolute().parents, cache)) or not cache.is_dir():
            return None
        return sum(
            file.lstat().st_size
            for entry in cache.iterdir()
            for file in quantized_entry_files(entry) or ()
        )
    except OSError:
        return None


# --- the models ---------------------------------------------------------------------------


def _lock_dir(cache: HubCache, repo: str) -> Path:
    """huggingface_hub's lock files for a repository (hub/.locks/models--org--name)."""
    return cache.root / ".locks" / cache.repo_dir(repo).name


def _present(path: Path) -> bool:
    return path.exists() or path.is_symlink()


def model_folders(cache: HubCache) -> list[Path]:
    """Kitshot's repository folders in the cache, in `models.REPOS` order."""
    return [cache.repo_dir(r) for r in models.REPOS if _present(cache.repo_dir(r))]


def _repo_usage(model: str | StyleSettings, background: str) -> dict[str, tuple[str, ...]]:
    if isinstance(model, str):
        usage = {f.repo: () for f in model_catalog.variant_files(model)}
    else:
        usage = models.repo_roles(model)
    if background in MASKED_BACKGROUNDS:
        usage.setdefault(models.CUTOUT_FILE.repo, ())
    return usage


def used_repos(model: str | StyleSettings, background: str = "studio") -> set[str]:
    """The repositories needed for the configured portrait models and background."""
    return set(_repo_usage(model, background))


def stored_models(
    cache: HubCache, model: str | StyleSettings, background: str = "studio"
) -> list[StoredModel]:
    """Kitshot's cached repositories with their sizes and current use."""
    usage = _repo_usage(model, background)
    return [
        StoredModel(
            repo, folder_size(folder), cache.partial_bytes(repo), repo in usage, usage.get(repo, ())
        )
        for repo in models.REPOS
        if _present(folder := cache.repo_dir(repo))
    ]


def remove_model(cache: HubCache, repo: str) -> None:
    """Delete one of Kitshot's repositories from the cache, with its lock files. Raises
    CleanupError for any other name, OSError when a file cannot be deleted (in use)."""
    if repo not in models.REPOS:
        raise CleanupError(f"{repo} is not one of Kitshot's models")
    remove_tree(cache.repo_dir(repo))
    remove_tree(_lock_dir(cache, repo))


def remove_partials(cache: HubCache, repo: str) -> int:
    """Delete a repository's unfinished downloads; the bytes freed. Not while a download
    runs: its current file is one of them."""
    if repo not in models.REPOS:
        raise CleanupError(f"{repo} is not one of Kitshot's models")
    freed = 0
    try:
        entries = list(os.scandir(cache.repo_dir(repo) / "blobs"))
    except OSError:
        return 0
    for entry in entries:
        if entry.name.endswith(".incomplete") and entry.is_file(follow_symlinks=False):
            size = entry.stat(follow_symlinks=False).st_size
            os.unlink(entry.path)
            freed += size
    return freed


def remove_models(cache: HubCache) -> None:
    """Delete every one of Kitshot's repositories; the first failure is raised after trying
    them all."""
    failed: list[str] = []
    for repo in models.REPOS:
        try:
            remove_model(cache, repo)
        except OSError as exc:
            failed.append(f"{repo}: {exc}")
    if failed:
        raise CleanupError("; ".join(failed))


# --- uv's cache ---------------------------------------------------------------------------


def find_uv(
    root: Path = PROJECT_ROOT, which: Callable[[str], str | None] = shutil.which
) -> str | None:
    """uv as Start.bat finds it: on PATH, else in Kitshot's .bin folder."""
    found = which("uv")
    if found:
        return found
    for candidate in (
        root / ".bin" / "uv.exe",
        root / ".bin" / "bin" / "uv.exe",
        root / ".bin" / "uv",
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def _command(uv: Uv, *args: str) -> list[str]:
    return [uv, *args] if isinstance(uv, str) else [*uv, *args]


def uv_cache_dir(uv: Uv, cwd: Path = PROJECT_ROOT) -> Path | None:
    """The cache uv uses in Kitshot's folder (`uv cache dir`, which reads UV_CACHE_DIR and the
    project's settings as `uv sync` does); None when uv does not answer."""
    try:
        done = procs.run_quiet(
            _command(uv, "cache", "dir"),
            timeout=30,
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except (OSError, subprocess.SubprocessError):
        return None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        return None
    return Path(lines[-1].strip())


def clean_uv_cache(uv: Uv, cwd: Path = PROJECT_ROOT, *, timeout: float = CLEAN_TIMEOUT) -> None:
    """`uv cache clean`. Raises CleanupError when uv waits for another uv process (it is
    stopped at once: the cache is in use), fails, or takes longer than `timeout`."""
    try:
        proc = procs.popen_quiet(
            _command(uv, "cache", "clean"),
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except OSError as exc:
        raise CleanupError(f"uv could not be started: {exc}") from exc
    waiting = threading.Event()
    said: list[str] = []

    def read() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            said.append(line.rstrip())
            if UV_WAITING in line:
                waiting.set()

    reader = threading.Thread(target=read, name="uv-cache-clean", daemon=True)
    reader.start()
    deadline = time.monotonic() + timeout
    try:
        while proc.poll() is None:
            if waiting.wait(0.1):
                raise CleanupError(
                    "another program is using uv's cache; close it and run `uv cache clean`"
                )
            if time.monotonic() > deadline:
                raise CleanupError(f"`uv cache clean` took longer than {timeout:g} s")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        reader.join(timeout=2)
    if proc.returncode != 0:
        last = next((line for line in reversed(said) if line.strip()), "")
        raise CleanupError(last or f"`uv cache clean` ended with exit code {proc.returncode}")


# --- the pack -----------------------------------------------------------------------------


def pack_folders(fm_user_dir: Path | None) -> list[Path]:
    """List graphics/kitshot/ if present. Loads pipeline.publish, and with
    it the native extension: never before `clean_uv_cache` in the same process."""
    if fm_user_dir is None:
        return []
    from kitshot.pipeline.publish import packs_root

    root = packs_root(fm_user_dir)
    return [root] if _present(root) else []


def remove_pack(paths: Paths) -> None:
    from kitshot.pipeline.publish import PublishError, remove_packs

    if paths.fm_user_dir is None:
        return
    try:
        remove_packs(paths.fm_user_dir, paths.data_dir)
    except PublishError as exc:
        raise CleanupError(str(exc)) from exc


# --- all of it ----------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Places:
    """Where to look; the tests give temporary ones."""

    paths: Paths
    root: Path = PROJECT_ROOT
    """Kitshot's folder: the data folder the uninstaller deletes is its `data`."""
    hub_root: Callable[[], Path] | None = None
    """The Hub cache; None: the one for `paths.model_cache_dir` (FEAT-015), which may be on
    another drive, else the environment's."""
    uv: Callable[[], Uv | None] | None = None
    """Finds uv; None: `find_uv(root)`."""
    clean: Callable[[Uv, Path], None] = clean_uv_cache

    def find_uv(self) -> Uv | None:
        return self.uv() if self.uv is not None else find_uv(self.root)

    def hub(self) -> HubCache:
        """Only Kitshot's repositories in it are ever deleted; never the folder itself."""
        if self.hub_root is not None:
            return HubCache(self.hub_root())
        return HubCache(models.hub_cache_root(model_cache_dir=self.paths.model_cache_dir))


def inventory(places: Places) -> list[Item]:
    """What is on this PC now, in `KEYS` order; an item that is not there is left out (uv's
    cache too when uv is not found, as nothing could clean it)."""
    found: dict[str, Item] = {}
    packs = pack_folders(places.paths.fm_user_dir)
    if packs:
        found[PACK] = Item(PACK, sum(folder_size(p) for p in packs), packs[0])
    data = places.root / "data"
    if data.is_dir():
        found[DATA] = Item(DATA, folder_size(data), data)
    quantized = data / "quantized-zimage"
    if (size := _quantized_size(quantized)) is not None:
        # The uninstaller's data total includes this optional, independently removable cache.
        found[QUANTIZED_CACHE] = Item(QUANTIZED_CACHE, size, quantized)
    hub = places.hub()
    folders = model_folders(hub)
    if folders:
        found[MODELS] = Item(MODELS, sum(folder_size(f) for f in folders), hub.root)
    uv = places.find_uv()
    cache = uv_cache_dir(uv, places.root) if uv else None
    if cache is not None and cache.is_dir():
        found[PYTHON_CACHE] = Item(PYTHON_CACHE, folder_size(cache), cache)
    return [found[key] for key in KEYS if key in found]


def remove(keys: Collection[str], places: Places) -> list[Outcome]:
    """Delete the items named, in `REMOVABLE` order; each one's outcome. `data` is the
    uninstaller's to delete and is refused here."""
    unknown = set(keys) - set(REMOVABLE)
    if unknown:
        raise CleanupError(f"not removed here: {', '.join(sorted(unknown))}")
    outcomes: list[Outcome] = []
    for key in REMOVABLE:
        if key not in keys:
            continue
        where: Path | None = None
        try:
            if key == PYTHON_CACHE:
                uv = places.find_uv()
                if uv is None:
                    raise CleanupError("uv was not found")
                where = uv_cache_dir(uv, places.root)
                places.clean(uv, places.root)
            elif key == MODELS:
                hub = places.hub()
                where = hub.root
                remove_models(hub)
            elif key == QUANTIZED_CACHE:
                where = places.root / "data" / "quantized-zimage"
                fm_paths.require_outside_fm(places.paths.fm_user_dir, where)
                with quantized_cache_lock(where):
                    reclaim_quantized_cache(where)
            else:
                fm = places.paths.fm_user_dir
                where = fm / "graphics" if fm is not None else None
                remove_pack(places.paths)
        except (OSError, CleanupError, LockBusy) as exc:
            outcomes.append(Outcome(key, where, str(exc) or type(exc).__name__))
        else:
            outcomes.append(Outcome(key, where))
    return outcomes


# --- the command --------------------------------------------------------------------------


def _write(
    lines: Sequence[str], out_file: Path | None, out: TextIO, fm_user_dir: Path | None
) -> None:
    """The uninstaller's file: UTF-8 without a byte-order mark, one item per line, fields
    separated by tabs (Inno Setup's LoadStringsFromFile reads it)."""
    if out_file is not None:
        fm_paths.require_outside_fm(fm_user_dir, out_file)
        out_file.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    else:
        for line in lines:
            print(line.replace("\t", "  "), file=out)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m kitshot.setup.cleanup",
        description="What Kitshot keeps on this PC, and removing it (the uninstaller's).",
    )
    parser.add_argument("--config", type=Path, help="defaults file (default: config/default.toml)")
    parser.add_argument(
        "--remove",
        metavar="KEYS",
        help=f"delete these, separated by commas: {', '.join(REMOVABLE)}",
    )
    parser.add_argument("--yes", action="store_true", help="with --remove: do not ask")
    parser.add_argument(
        "--out", type=Path, metavar="FILE", help="write tab-separated lines here (the uninstaller)"
    )
    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    out: TextIO | None = None,
    places: Places | None = None,
    ask: Callable[[str], str] = input,
) -> int:
    """List (key, size, folder) or remove. Exit 1 when something was not removed, 2 for a
    wrong key or unsafe output path."""
    out = out or sys.stdout
    args = build_parser().parse_args(argv)
    if places is None:
        from kitshot.persistence.settings import load_settings

        places = Places(load_settings(defaults_path=args.config).paths)
    try:
        if args.out is not None:
            fm_paths.require_outside_fm(places.paths.fm_user_dir, args.out)
        return _list_or_remove(args, places, out, ask)
    except fm_paths.UnsafeOutputPath as exc:
        print(f"--out: {exc}", file=out)
        return 2


def _list_or_remove(
    args: argparse.Namespace, places: Places, out: TextIO, ask: Callable[[str], str]
) -> int:
    if args.remove is None:
        items = inventory(places)
        _write(
            [f"{i.key}\t{gigabytes(i.size)}\t{i.where}" for i in items],
            args.out,
            out,
            places.paths.fm_user_dir,
        )
        return 0
    keys = [k.strip() for k in args.remove.split(",") if k.strip()]
    if not keys or set(keys) - set(REMOVABLE):
        print(f"Name what to delete: {', '.join(REMOVABLE)}.", file=out)
        return 2
    if not args.yes:
        answer = ask(f"Delete {', '.join(keys)}? [y/N] ")
        if answer.strip().lower() not in ("y", "yes"):
            print("Nothing was removed.", file=out)
            return 1
    outcomes = remove(keys, places)
    _write(
        [
            f"{o.key}\t{'removed' if o.removed else 'failed'}\t{o.where or ''}\t{o.error or ''}"
            for o in outcomes
        ],
        args.out,
        out,
        places.paths.fm_user_dir,
    )
    return 0 if all(o.removed for o in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
