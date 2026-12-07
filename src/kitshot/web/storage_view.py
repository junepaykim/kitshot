"""Settings' Storage card (user, 2026-11-29): Kitshot's model files on disk, read for the page.

Only the model files: each of Kitshot's repositories in the Hugging Face cache, a few files
each, so the page stays quick. Python's environment and the pictures are offered by the
uninstaller (setup/cleanup.py), as the running app's own files cannot go.
"""

from __future__ import annotations

from dataclasses import dataclass

from kitshot.core.settings_values import Paths
from kitshot.persistence.settings import MODEL_CACHE_KEY
from kitshot.setup import cleanup
from kitshot.setup.models import gigabytes
from kitshot.web.context import AppContext


@dataclass(frozen=True, slots=True)
class StoredRow:
    repo: str
    size: str
    partial: str | None
    """The unfinished downloads' size, when there are any."""
    in_use: bool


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
    can_open: bool = False
    """The folder can be shown in Explorer (Windows)."""
    can_browse: bool = False
    """Browse can open a folder dialog here."""


def storage_view(
    ctx: AppContext, model: str, background: str, paths: Paths | None = None
) -> StorageView | None:
    """The card for the selected picture style `model`; None where this process has no model
    files (no real GPU worker). `paths`: the folders now, for the chosen model folder."""
    if ctx.model_cache is None:
        return None
    cache = ctx.model_cache()
    chosen = paths.model_cache_dir if paths is not None else None
    origin = paths.origins.get(MODEL_CACHE_KEY, "") if paths is not None and chosen else ""
    rows = [
        StoredRow(
            m.repo,
            gigabytes(m.size),
            gigabytes(m.partial) if m.partial else None,
            m.in_use,
        )
        for m in cleanup.stored_models(cache, model, background)
    ]
    running = ctx.download is not None and ctx.download.status().running
    return StorageView(
        str(cache.root),
        rows,
        running,
        str(chosen) if chosen else "",
        origin,
        ctx.open_folder is not None,
        ctx.browse is not None,
    )
