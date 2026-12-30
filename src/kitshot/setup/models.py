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
import stat
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, replace
from hmac import compare_digest
from pathlib import Path

from kitshot.core.settings_values import CUTOUT_MODEL, MODEL_CHOICES, StyleSettings
from kitshot.platform import platform_info
from kitshot.setup import model_catalog
from kitshot.setup.folder_setup import _drive_root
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
    DownloadPlanChanged,
    DownloadStatus,
    ModelDownload,
    manifest_id,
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
    "CacheInspectionError",
    "ConfiguredModelsStatus",
    "DownloadPlan",
    "DownloadStatus",
    "HubCache",
    "ModelDownload",
    "ModelFile",
    "ModelsStatus",
    "apply_cache_env",
    "cache_env",
    "compact_components",
    "cutout_download_token",
    "download_token",
    "files_for",
    "files_for_models",
    "free_space",
    "gigabytes",
    "hub_cache_root",
    "missing",
    "ready_now",
    "repo_roles",
    "resolve_download_plan",
    "run_child",
    "status",
    "status_for_style",
    "total_size",
    "validate_cutout_download",
    "validate_download_plan",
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


class CacheInspectionError(OSError):
    """The model cache or its configuration could not be inspected."""


WORKER_CACHE_FOLDER = "KITSHOT_WORKER_CACHE_FOLDER"


def validate_worker_cache_dir(model_cache_dir: Path | None) -> None:
    """Check an explicit folder, allowing a new folder on an accessible drive."""
    if model_cache_dir is None:
        return
    drive = _drive_root(model_cache_dir, platform_info.current())
    try:
        for folder in (model_cache_dir, *model_cache_dir.parents):
            if drive is not None and not folder.is_relative_to(drive):
                break
            try:
                mode = folder.stat().st_mode
            except FileNotFoundError:
                # A dangling symlink cannot be created as a directory.
                try:
                    folder.lstat()
                except FileNotFoundError:
                    continue
                raise CacheInspectionError(f"Model folder is unavailable: {folder}") from None
            if not stat.S_ISDIR(mode):
                raise CacheInspectionError(f"Model folder is not a directory: {folder}")
            with os.scandir(folder):
                pass
            if not os.access(folder, os.X_OK):
                raise CacheInspectionError(f"Model folder cannot be accessed: {folder}")
            if folder != model_cache_dir and not os.access(folder, os.W_OK):
                raise CacheInspectionError(f"Model folder cannot be created in: {folder}")
            return
        raise CacheInspectionError(f"Model folder drive is unavailable: {model_cache_dir}")
    except CacheInspectionError:
        raise
    except OSError as exc:
        raise CacheInspectionError(f"Cannot inspect model folder: {exc}") from exc


def worker_cache_env(model_cache_dir: Path | None) -> dict[str, str]:
    """Validate the explicit folder before launching inference children."""
    validate_worker_cache_dir(model_cache_dir)
    env = cache_env(model_cache_dir)
    env[WORKER_CACHE_FOLDER] = str(model_cache_dir) if model_cache_dir is not None else ""
    return env


def apply_worker_cache_env(model_cache_dir: Path | None) -> None:
    """Require the same configured folder as the supervisor at child startup."""
    env = worker_cache_env(model_cache_dir)
    if WORKER_CACHE_FOLDER in os.environ and (
        os.environ[WORKER_CACHE_FOLDER] != env[WORKER_CACHE_FOLDER]
    ):
        raise CacheInspectionError("Model folder changed during worker launch; retry.")
    apply_cache_env(model_cache_dir)


def apply_cache_env(model_cache_dir: Path | None) -> None:
    """Point this process's HF_* folders at `model_cache_dir`, for a command run by hand: call
    it before huggingface_hub, diffusers, transformers or timm is imported. Nothing when no
    folder is chosen."""
    if model_cache_dir is None:
        return
    os.environ.pop(LEGACY_HUB_KEY, None)
    os.environ.update(_cache_values(Path(model_cache_dir)))


def _is_file(path: Path) -> bool:
    try:
        return stat.S_ISREG(path.stat().st_mode)
    except FileNotFoundError:
        return False


def _snapshot_has(snapshot: Path | None, filename: str) -> bool:
    return snapshot is not None and _is_file(snapshot / filename)


@functools.lru_cache(maxsize=128)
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
        except FileNotFoundError:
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
                return _is_file(path)
            st = path.stat()
            key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            return (
                stat.S_ISREG(st.st_mode)
                and st.st_size == f.size
                and _file_digest(path, key) == f.sha256
                and _valid_component_manifest(f, path)
            )
        except FileNotFoundError:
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


def _valid_component_manifest(f: ModelFile, path: Path) -> bool:
    """Check pinned format identity and its cross-reference to the weight pin."""
    if not f.filename.endswith("/manifest.json"):
        return True
    for model, pins in model_catalog.COMPACT_PINS.items():
        if f not in pins:
            continue
        component = f.filename.split("/")[0]
        weight = next(
            other for other in pins if other.filename == f"{component}/weights.safetensors"
        )
        codec, dtype, source_dtype, count = {
            "transformer": ("nf4", "torch.bfloat16", "torch.float32", 238),
            "text_encoder": ("int8", "torch.bfloat16", "torch.bfloat16", 252),
            "unet": ("int8", "torch.float16", "torch.float16", 700),
        }[component]
        try:
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                return False
            layers = manifest.get("layers")
            tensors = manifest.get("tensors")
            parameters = manifest.get("parameters")
            if (
                not isinstance(layers, dict)
                or len(layers) != count
                or not isinstance(tensors, dict)
                or not tensors
                or not isinstance(parameters, dict)
            ):
                return False
            if codec == "nf4":
                codebook = parameters.get("codebook")
                if (
                    parameters.get("group_size") != 64
                    or parameters.get("packing") != "low-nibble-first"
                    or not isinstance(codebook, list)
                    or len(codebook) != 16
                ):
                    return False
            elif parameters != {"axis": 0, "maximum": 127, "minimum_scale": 1e-8}:
                return False
            return all(
                manifest.get(key) == value
                for key, value in {
                    "format_version": 1,
                    "source_repo": files_for(model)[0].repo,
                    "source_revision": model_catalog.COMPACT_SOURCE_REVISIONS[model],
                    "component": component,
                    "codec": codec,
                    "dtype": dtype,
                    "source_dtype": source_dtype,
                    "layer_count": count,
                    "file": {
                        "name": "weights.safetensors",
                        "bytes": weight.size,
                        "sha256": weight.sha256,
                    },
                }.items()
            )
        except (FileNotFoundError, ValueError):
            return False
    return True


def selected_files(model: str, cache: HubCache) -> tuple[ModelFile, ...]:
    """Prefer a complete upstream model body, otherwise the compact variant.

    Shared dependencies can be downloaded independently of an existing model.
    """
    legacy = files_for(model)
    compact = model_catalog.compact_files(model)
    if compact and cache.missing_files(f for f in legacy if f not in compact):
        return compact
    return legacy


def compact_components(model: str, cache: HubCache | None = None) -> dict[str, Path]:
    """Validated component directories for the selected ready model."""
    cache = cache or HubCache(hub_cache_root())
    files = selected_files(model, cache)
    pins = model_catalog.COMPACT_PINS.get(model, ())
    if not pins or pins[0] not in files:
        return {}
    if cache.missing_files(files):
        raise ValueError(f"The compact {model} cache is incomplete or invalid")
    return {
        f.filename.split("/")[0]: cache.pinned_path(f).parent
        for f in pins
        if f.filename.endswith("/manifest.json")
    }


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
    validate_worker_cache_dir(model_cache_dir)
    cache = cache or HubCache(hub_cache_root(model_cache_dir=model_cache_dir))
    files = selected_files(model, cache)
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
    validate_worker_cache_dir(model_cache_dir)
    active = style.active_models()
    if status_provider is not None:
        by_model = tuple(status_provider(key) for key in active)
        if tuple(s.model for s in by_model) != active:
            raise ValueError("model status does not match the requested model")
    else:
        cache = cache or HubCache(hub_cache_root(model_cache_dir=model_cache_dir))
        required = tuple((key, selected_files(key, cache)) for key in active)
        files = unique_files(f for _, model_files in required for f in model_files)
        absent = set(cache.missing_files(files))
        free = free_space(cache.root)
        by_model = tuple(
            ModelsStatus(
                key, cache.root, model_files, tuple(f for f in model_files if f in absent), free
            )
            for key, model_files in required
        )
    return combine_model_statuses(by_model)


def combine_model_statuses(by_model: tuple[ModelsStatus, ...]) -> ConfiguredModelsStatus:
    """Normalize single-model and role status into the same cache and file union."""
    root = by_model[0].cache
    if any(s.cache.absolute() != root.absolute() for s in by_model):
        raise ValueError("model status was checked in different cache folders")
    files = unique_files(f for s in by_model for f in s.files)
    absent = {f for s in by_model for f in s.missing}
    # A shared file reported missing by any check affects all models that need it.
    by_model = tuple(replace(s, missing=tuple(f for f in s.files if f in absent)) for s in by_model)
    free = min((s.free_bytes for s in by_model if s.free_bytes is not None), default=None)
    return ConfiguredModelsStatus(
        root, files, tuple(f for f in files if f in absent), free, by_model
    )


def cutout_download_token(snapshot: ModelsStatus) -> str:
    """Identify the displayed optional cutout transfer, including its full catalog."""
    if snapshot.model != CUTOUT_MODEL:
        raise ValueError("the cutout download needs the cutout model")
    manifest = manifest_id(snapshot.cache, snapshot.missing, required=snapshot.files)
    return hashlib.sha256(f"{snapshot.model}:{manifest}".encode()).hexdigest()


def validate_cutout_download(snapshot: ModelsStatus, token: str) -> None:
    """Accept only the current cutout proposal with sufficient space."""
    if not token.isascii() or not compare_digest(token, cutout_download_token(snapshot)):
        raise DownloadPlanChanged("the cutout files or cache changed; check the download again")
    if not snapshot.ready and not snapshot.enough_space:
        raise DownloadPlanChanged("not enough free space; check the download again")


def download_token(style: StyleSettings, snapshot: ConfiguredModelsStatus) -> str:
    """Identify the shown download plan. Consent and fresh space checks are separate."""
    identity = {
        "version": 2,
        "settings": {
            "style.model": style.model,
            "style.staff_model": style.staff_model,
            "style.journalist_model": style.journalist_model,
        },
        "models": snapshot.active_models,
        "cache": str(snapshot.cache.absolute()),
        "files": [asdict(f) for f in snapshot.files],
        "missing": [asdict(f) for f in snapshot.missing],
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True, slots=True)
class DownloadPlan:
    """The cache inspection and consent identity for a proposed portrait style."""

    snapshot: ConfiguredModelsStatus
    token: str


def resolve_download_plan(
    style: StyleSettings,
    cache: HubCache | None = None,
    *,
    model_cache_dir: Path | None = None,
    plan_provider: Callable[[StyleSettings], ConfiguredModelsStatus] | None = None,
) -> DownloadPlan:
    """Inspect the proposed role choices without saving settings or starting a download."""
    if any(key not in MODEL_CHOICES for key in style.role_models()):
        raise ValueError("the proposed style needs valid portrait model choices")
    snapshot = (
        status_for_style(style, cache, model_cache_dir=model_cache_dir)
        if plan_provider is None
        else plan_provider(style)
    )
    if snapshot.active_models != style.active_models():
        raise ValueError("model status does not match the requested model")
    snapshot = combine_model_statuses(snapshot.by_model)
    return DownloadPlan(snapshot, download_token(style, snapshot))


def validate_download_plan(
    style: StyleSettings,
    token: str,
    cache: HubCache | None = None,
    *,
    model_cache_dir: Path | None = None,
    plan_provider: Callable[[StyleSettings], ConfiguredModelsStatus] | None = None,
) -> DownloadPlan:
    """Rebuild the proposal using current inputs before accepting its consent token."""
    plan = resolve_download_plan(
        style, cache, model_cache_dir=model_cache_dir, plan_provider=plan_provider
    )
    if not token.isascii() or not compare_digest(token, plan.token):
        raise DownloadPlanChanged(
            "the model choices, files or cache changed; check the download again"
        )
    if not plan.snapshot.ready and not plan.snapshot.enough_space:
        raise DownloadPlanChanged("not enough free space; check the download again")
    return plan


def repo_roles(style: StyleSettings) -> dict[str, tuple[str, ...]]:
    """The roles each supported variant repository can serve, for cleanup protection."""
    usage: dict[str, list[str]] = {}
    roles = ("players", "staff", "journalists")
    for role, key in zip(roles, style.role_models(), strict=True):
        for repo in dict.fromkeys(f.repo for f in model_catalog.variant_files(key)):
            usage.setdefault(repo, []).append(role)
    return {repo: tuple(roles) for repo, roles in usage.items()}


def ready_now(model: str, *, model_cache_dir: Path | None = None) -> bool:
    """Whether the selected model's files are all in the model folder: the worker asks before
    it loads the models."""
    try:
        return status(model, model_cache_dir=model_cache_dir).ready
    except Exception as exc:
        raise CacheInspectionError(f"Cannot inspect model cache for {model}: {exc}") from exc
