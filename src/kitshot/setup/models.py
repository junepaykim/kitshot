"""Model cache inspection and public setup API for model status and downloads.

HubCache checks `refs/main` without importing huggingface_hub, accepting both symlinks and
Windows copies. Static model file lists live in `model_catalog.py`; the download child process
and parent controller live in `model_download.py`.
"""

from __future__ import annotations

import functools
import hashlib
import os
import shutil
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from kitshot.core.settings_values import CUTOUT_MODEL
from kitshot.setup.model_catalog import (
    ANIMAGINE,
    CUTOUT_FILE,
    IP_ADAPTER,
    MODELS,
    REALVIS,
    REPOS,
    REVISION,
    TAGGER,
    ZIMAGE_TURBO,
    ModelFile,
    files_for,
    gigabytes,
    missing,
    total_size,
)
from kitshot.setup.model_download import (
    DownloadStatus,
    ModelDownload,
    run_child,
    wait_and_print,
)

__all__ = [
    "ANIMAGINE",
    "CUTOUT_FILE",
    "CUTOUT_MODEL",
    "IP_ADAPTER",
    "MODELS",
    "REALVIS",
    "REPOS",
    "REVISION",
    "SPACE_MARGIN",
    "TAGGER",
    "ZIMAGE_TURBO",
    "DownloadStatus",
    "HubCache",
    "ModelDownload",
    "ModelFile",
    "ModelsStatus",
    "files_for",
    "free_space",
    "gigabytes",
    "hub_cache_root",
    "missing",
    "ready_now",
    "run_child",
    "status",
    "total_size",
    "wait_and_print",
]

SPACE_MARGIN = 1 << 30
"""Free space wanted beyond the files themselves: huggingface_hub writes each file beside its
final place before moving it, and the disk should not be left full."""


def hub_cache_root(env: Mapping[str, str] | None = None) -> Path:
    """The Hugging Face cache folder, as huggingface_hub works it out (HF_HUB_CACHE, HF_HOME,
    then ~/.cache/huggingface/hub). Without huggingface_hub (an install without the GPU group,
    such as CI's), the same rules from its documentation, so the status still answers."""
    if env is None:
        try:
            from huggingface_hub import constants
        except ImportError:
            pass
        else:
            return Path(constants.HF_HUB_CACHE)
        env = os.environ
    cache = env.get("HF_HUB_CACHE") or env.get("HUGGINGFACE_HUB_CACHE")
    if cache:
        return Path(cache).expanduser()
    home = env.get("HF_HOME")
    if not home:
        base = env.get("XDG_CACHE_HOME") or str(Path("~/.cache").expanduser())
        home = str(Path(base) / "huggingface")
    return Path(home).expanduser() / "hub"


def _snapshot_has(snapshot: Path | None, filename: str) -> bool:
    try:
        return snapshot is not None and (snapshot / filename).is_file()
    except OSError:
        return False


@functools.lru_cache(maxsize=8)
def _file_digest(path: Path, stat_key: tuple[int, ...]) -> str:
    """Avoid re-reading unchanged weights on every settings/status poll."""
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


class HubCache:
    """The Hugging Face cache at `root`, read directly (layout: models--<org>--<name>/refs/main,
    snapshots/<commit>/<file>, blobs/)."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def repo_dir(self, repo: str) -> Path:
        return self.root / ("models--" + repo.replace("/", "--"))

    def snapshot(self, repo: str) -> Path | None:
        try:
            commit = (self.repo_dir(repo) / "refs" / REVISION).read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return self.repo_dir(repo) / "snapshots" / commit if commit else None

    def pinned_path(self, f: ModelFile) -> Path:
        if f.revision == REVISION:
            raise ValueError("the file has no pinned revision")
        return self.repo_dir(f.repo) / "snapshots" / f.revision / f.filename

    def has(self, f: ModelFile) -> bool:
        if f.sha256 is None:
            return _snapshot_has(self.snapshot(f.repo), f.filename)
        path = self.pinned_path(f)
        try:
            st = path.stat()
            key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            return st.st_size == f.size and _file_digest(path, key) == f.sha256
        except OSError:
            return False

    def missing_files(self, files: Iterable[ModelFile]) -> list[ModelFile]:
        """Resolve each repository's main reference once for this check."""
        snapshot = functools.cache(self.snapshot)
        return missing(
            files,
            lambda f: self.has(f) if f.sha256 else _snapshot_has(snapshot(f.repo), f.filename),
        )

    def partial_bytes(self, repo: str) -> int:
        """Total size of unfinished blobs for cache inspection, including abandoned transfers."""
        total = 0
        try:
            with os.scandir(self.repo_dir(repo) / "blobs") as entries:
                for e in entries:
                    if e.name.endswith(".incomplete"):
                        try:
                            total += e.stat().st_size
                        except OSError:
                            continue
        except OSError:
            return 0
        return total


def free_space(path: Path) -> int | None:
    """Free bytes on the disk that holds `path`, or the nearest folder above it that exists."""
    for folder in (path, *path.parents):
        try:
            if folder.exists():
                return shutil.disk_usage(folder).free
        except OSError:
            continue
    return None


@dataclass(frozen=True, slots=True)
class ModelsStatus:
    model: str
    """The `style.model` key whose files these are."""
    cache: Path
    files: tuple[ModelFile, ...]
    """All the model's files, missing or not."""
    missing: tuple[ModelFile, ...]
    free_bytes: int | None

    @property
    def ready(self) -> bool:
        return not self.missing

    @property
    def total_bytes(self) -> int:
        return total_size(self.files)

    @property
    def missing_bytes(self) -> int:
        return total_size(self.missing)

    @property
    def enough_space(self) -> bool:
        return self.free_bytes is None or self.free_bytes >= self.missing_bytes + SPACE_MARGIN

    def missing_repos(self) -> list[str]:
        """The repositories with a file missing, in the list's order."""
        return list(dict.fromkeys(f.repo for f in self.missing))

    def describe(self) -> str:
        n = len(self.files)
        if self.ready:
            return f"{self.model}: all {n} files are in {self.cache}"
        return (
            f"{self.model}: {len(self.missing)} of {n} files missing"
            f" ({gigabytes(self.missing_bytes)}), to go into {self.cache}"
        )


def status(model: str, cache: HubCache | None = None) -> ModelsStatus:
    """The files of the image model `model` (a `style.model` key) in the cache: `cache`, or
    this PC's Hugging Face cache."""
    files = files_for(model)
    cache = cache or HubCache(hub_cache_root())
    return ModelsStatus(
        model=model,
        cache=cache.root,
        files=files,
        missing=tuple(cache.missing_files(files)),
        free_bytes=free_space(cache.root),
    )


def ready_now(model: str) -> bool:
    """Whether the selected model's files are all in this PC's cache: the worker asks before
    it loads the models."""
    try:
        return status(model).ready
    except Exception:  # noqa: BLE001 - a cache it cannot read: loading reports the real error
        return True
