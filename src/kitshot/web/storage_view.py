"""Settings' Storage card (user, 2026-11-29): Kitshot's model files on disk, read for the page.

Only the model files: each of Kitshot's repositories in the Hugging Face cache, a few files
each, so the page stays quick. Python's environment and the pictures are offered by the
uninstaller (setup/cleanup.py), as the running app's own files cannot go.
"""

from __future__ import annotations

from dataclasses import dataclass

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


def storage_view(ctx: AppContext, model: str, background: str) -> StorageView | None:
    """The card for the selected picture style `model`; None where this process has no model
    files (no real GPU worker)."""
    if ctx.model_cache is None:
        return None
    cache = ctx.model_cache()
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
    return StorageView(str(cache.root), rows, running)
