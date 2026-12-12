"""Model cache inspection and public setup API for model status and downloads.

HubCache checks `refs/main` without importing huggingface_hub, accepting both symlinks and
Windows copies. Static model file lists live in `model_catalog.py`; the download child process
and parent controller live in `model_download.py`.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from kitshot.core.settings_values import CUTOUT_MODEL, StyleSettings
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
    files_for_models,
    gigabytes,
    missing,
    total_size,
    unique_files,
)
from kitshot.setup.model_download import (
    DownloadStatus,
    ModelDownload,
    run_child,
    wait_and_print,
)

__all__ = [
    "ANIMAGINE",
    "CACHE_ENV_KEYS",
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
    "ConfiguredModelsStatus",
    "DownloadStatus",
    "HubCache",
    "ModelDownload",
    "ModelFile",
    "ModelsStatus",
    "apply_cache_env",
    "cache_env",
    "download_token",
    "files_for",
    "files_for_models",
    "free_space",
    "gigabytes",
    "hub_cache_root",
    "missing",
    "ready_now",
    "repo_roles",
    "run_child",
    "status",
    "status_for_style",
    "total_size",
    "wait_and_print",
]

SPACE_MARGIN = 1 << 30
"""Free space wanted beyond the files themselves: huggingface_hub writes each file beside its
final place before moving it, and the disk should not be left full."""


CACHE_ENV_KEYS = ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE", "HF_ASSETS_CACHE")
"""What a chosen model folder sets (FEAT-015): Hub files, Xet's chunks and assets all go in it."""
LEGACY_HUB_KEY = "HUGGINGFACE_HUB_CACHE"
"""An older name for HF_HUB_CACHE, dropped when a folder is chosen so it cannot win."""


def hub_cache_root(
    env: Mapping[str, str] | None = None, *, model_cache_dir: Path | None = None
) -> Path:
    """The Hub cache: `<model_cache_dir>/hub` when the user chose a folder (FEAT-015), which
    wins over any HF_* variable; otherwise as Hugging Face resolves it from the environment,
    without importing huggingface_hub."""
    if model_cache_dir is not None:
        return Path(model_cache_dir) / "hub"

    def expand(path: str) -> str:
        path = os.path.expanduser(path)
        return os.path.expandvars(path) if env is None else path

    values = os.environ if env is None else env
    cache = values.get("HF_HUB_CACHE") or values.get(LEGACY_HUB_KEY)
    if not cache:
        base = values.get("XDG_CACHE_HOME") or "~/.cache"
        home = values.get("HF_HOME") or os.path.join(base, "huggingface")
        # The Hub expands HF_HOME before using it to build the default cache path.
        cache = os.path.join(expand(home), "hub")
    return Path(expand(cache))


def _cache_values(root: Path) -> dict[str, str]:
    return {
        "HF_HOME": str(root),
        "HF_HUB_CACHE": str(root / "hub"),
        "HF_XET_CACHE": str(root / "xet"),
        "HF_ASSETS_CACHE": str(root / "assets"),
    }


def cache_env(
    model_cache_dir: Path | None, base: Mapping[str, str] | None = None
) -> dict[str, str]:
    """A child process's environment for the model folder: `base` (this process's own by
    default) with the HF_* folders pointed into `model_cache_dir`, or unchanged when none is
    chosen. huggingface_hub reads them once, when imported, so a child gets them at start."""
    env = dict(os.environ if base is None else base)
    if model_cache_dir is not None:
        env.pop(LEGACY_HUB_KEY, None)
        env.update(_cache_values(Path(model_cache_dir)))
    return env


def apply_cache_env(model_cache_dir: Path | None) -> None:
    """Point this process's HF_* folders at `model_cache_dir`, for a command run by hand: call
    it before huggingface_hub, diffusers, transformers or timm is imported. Nothing when no
    folder is chosen."""
    if model_cache_dir is None:
        return
    os.environ.pop(LEGACY_HUB_KEY, None)
    os.environ.update(_cache_values(Path(model_cache_dir)))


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
        if f.revision == REVISION and f.sha256 is None:
            return _snapshot_has(self.snapshot(f.repo), f.filename)
        path = self.pinned_path(f)
        try:
            if f.sha256 is None:
                return path.is_file()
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
            lambda f: (
                _snapshot_has(snapshot(f.repo), f.filename)
                if f.revision == REVISION and f.sha256 is None
                else self.has(f)
            ),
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


class _CacheStatus:
    __slots__ = ()

    cache: Path
    files: tuple[ModelFile, ...]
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

    def _describe(self, label: str) -> str:
        n = len(self.files)
        if self.ready:
            return f"{label}: all {n} files are in {self.cache}"
        return (
            f"{label}: {len(self.missing)} of {n} files missing"
            f" ({gigabytes(self.missing_bytes)}), to go into {self.cache}"
        )


@dataclass(frozen=True, slots=True)
class ModelsStatus(_CacheStatus):
    model: str
    """The model key whose files these are."""
    cache: Path
    files: tuple[ModelFile, ...]
    """All the model's files, missing or not."""
    missing: tuple[ModelFile, ...]
    free_bytes: int | None

    def describe(self) -> str:
        return self._describe(self.model)


@dataclass(frozen=True, slots=True)
class ConfiguredModelsStatus(_CacheStatus):
    """A single cache check of all role models and their unique required files."""

    cache: Path
    files: tuple[ModelFile, ...]
    missing: tuple[ModelFile, ...]
    free_bytes: int | None
    by_model: tuple[ModelsStatus, ...]
    """One status per distinct model key in role order."""

    @property
    def active_models(self) -> tuple[str, ...]:
        return tuple(s.model for s in self.by_model)

    @property
    def missing_models(self) -> tuple[str, ...]:
        return tuple(s.model for s in self.by_model if not s.ready)

    def describe(self) -> str:
        return self._describe(", ".join(self.active_models))


def status(
    model: str, cache: HubCache | None = None, *, model_cache_dir: Path | None = None
) -> ModelsStatus:
    """The files of the image model `model` (a `style.model` key) in the cache: `cache`, or
    the one for `model_cache_dir` (this PC's Hugging Face cache when None)."""
    files = files_for(model)
    cache = cache or HubCache(hub_cache_root(model_cache_dir=model_cache_dir))
    return ModelsStatus(
        model=model,
        cache=cache.root,
        files=files,
        missing=tuple(cache.missing_files(files)),
        free_bytes=free_space(cache.root),
    )


def status_for_style(
    style: StyleSettings,
    cache: HubCache | None = None,
    *,
    model_cache_dir: Path | None = None,
    status_provider: Callable[[str], ModelsStatus] | None = None,
) -> ConfiguredModelsStatus:
    """Check the configured role models at one destination, regardless of target switches.

    A per-key provider can supply statuses for an injected app. The disk path checks the
    union once, then derives per-model readiness from that same result.
    """
    active = style.active_models()
    if status_provider is not None:
        by_model = tuple(status_provider(key) for key in active)
        root = by_model[0].cache
        if any(s.cache != root for s in by_model):
            raise ValueError("model status was checked in different cache folders")
        files = unique_files(f for s in by_model for f in s.files)
        absent = {f for s in by_model for f in s.missing}
        # A shared file reported missing by any check affects all models that need it.
        by_model = tuple(
            replace(s, missing=tuple(f for f in s.files if f in absent)) for s in by_model
        )
        free = min((s.free_bytes for s in by_model if s.free_bytes is not None), default=None)
        return ConfiguredModelsStatus(
            root, files, tuple(f for f in files if f in absent), free, by_model
        )

    cache = cache or HubCache(hub_cache_root(model_cache_dir=model_cache_dir))
    required = tuple((key, files_for(key)) for key in active)
    files = unique_files(f for _, model_files in required for f in model_files)
    absent_files = tuple(cache.missing_files(files))
    absent = set(absent_files)
    free = free_space(cache.root)
    by_model = tuple(
        ModelsStatus(
            key, cache.root, model_files, tuple(f for f in model_files if f in absent), free
        )
        for key, model_files in required
    )
    return ConfiguredModelsStatus(cache.root, files, absent_files, free, by_model)


def download_token(style: StyleSettings, snapshot: ConfiguredModelsStatus) -> str:
    """Identify the shown download plan. Consent and fresh space checks are separate."""
    identity = {
        "version": 1,
        "settings": {
            "style.model": style.model,
            "style.staff_model": style.staff_model,
            "style.journalist_model": style.journalist_model,
        },
        "models": snapshot.active_models,
        "cache": str(snapshot.cache),
        "missing": [asdict(f) for f in snapshot.missing],
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def repo_roles(style: StyleSettings) -> dict[str, tuple[str, ...]]:
    """The roles served by each required repository, in Players, Staff, Journalists order."""
    usage: dict[str, list[str]] = {}
    roles = ("players", "staff", "journalists")
    for role, key in zip(roles, style.role_models(), strict=True):
        for repo in dict.fromkeys(f.repo for f in files_for(key)):
            usage.setdefault(repo, []).append(role)
    return {repo: tuple(roles) for repo, roles in usage.items()}


def ready_now(model: str, *, model_cache_dir: Path | None = None) -> bool:
    """Whether the selected model's files are all in the model folder: the worker asks before
    it loads the models."""
    try:
        return status(model, model_cache_dir=model_cache_dir).ready
    except Exception:  # noqa: BLE001 - a cache it cannot read: loading reports the real error
        return True
