"""Settings' Storage card (user, 2026-11-29): Kitshot's model files on disk, read for the page.

Only the model files: each of Kitshot's repositories in the Hugging Face cache, a few files
each, so the page stays quick. Python's environment and the pictures are offered by the
uninstaller (setup/cleanup.py), as the running app's own files cannot go.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import PurePath

from kitshot.core.settings_values import FOUND, Paths, StyleSettings
from kitshot.i18n import Translator
from kitshot.persistence.settings import MODEL_CACHE_KEY
from kitshot.setup import cleanup
from kitshot.setup.models import gigabytes, hub_cache_root, validate_worker_cache_dir
from kitshot.web.context import AppContext


@dataclass(frozen=True, slots=True)
class StoredRow:
    repo: str
    size: str
    partial: str | None
    """The unfinished downloads' size, when there are any."""
    in_use: bool
    role_labels: tuple[str, ...]
    """Localized role names in Players, Staff, Journalists order."""


@dataclass(frozen=True, slots=True)
class StorageView:
    cache: str
    """The Hugging Face cache folder."""
    models: list[StoredRow]
    downloading: bool
    """A download runs: nothing is deleted until it ends."""
    folder: str = ""
    """The chosen model folder (FEAT-015); empty: Hugging Face's own cache is used."""
    origin: str = ""
    """Where the chosen folder is set (the local file's name); empty when none is chosen."""
    origin_label: str = ""
    """Concise localized description of the source."""
    can_open: bool = False
    """The folder can be shown in Explorer (Windows)."""
    can_browse: bool = False
    """Browse can open a folder dialog here."""
    error: str | None = None


def folder_origin(origin: str | None, t: Translator) -> str:
    if origin == FOUND:
        return t("settings.folders.found")
    if not origin or PurePath(origin).name == "local.toml":
        return t("settings.folders.custom")
    return t("settings.folders.config")


def storage_view(
    ctx: AppContext, style: StyleSettings, background: str, paths: Paths, *, t: Translator
) -> StorageView | None:
    """The local repositories and their use by the configured roles and background."""
    if ctx.model_cache is None:
        return None
    chosen = paths.model_cache_dir
    origin = paths.origins.get(MODEL_CACHE_KEY, "") if chosen else ""
    error = None
    root = hub_cache_root(model_cache_dir=chosen)
    try:
        validate_worker_cache_dir(chosen)
        cache = ctx.model_cache()
        root = cache.root
        rows = [
            StoredRow(
                m.repo,
                gigabytes(m.size),
                gigabytes(m.partial) if m.partial else None,
                m.in_use,
                tuple(t(f"model_role.{role}") for role in m.roles),
            )
            for m in cleanup.stored_models(cache, style, background)
        ]
    except (OSError, ValueError) as exc:
        rows = []
        error = str(exc)
    running = ctx.download is not None and ctx.download.status().running
    return StorageView(
        str(root),
        rows,
        running,
        str(chosen) if chosen else "",
        origin,
        folder_origin(origin, t) if chosen else t("settings.storage.folder_default"),
        ctx.open_folder is not None,
        ctx.browse is not None,
        error,
    )
