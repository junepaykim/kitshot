"""Deleting model files from Settings' Storage card (user, 2026-11-29).

A model the selected picture style does not use can be deleted, and the unfinished downloads
of one it uses; nothing while a download runs. The worker may still hold a model it drew with
before the style changed: on Windows its files cannot be deleted then, and the page says to
try again after Kitshot restarts.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from kitshot.setup import cleanup, models
from kitshot.setup.models import gigabytes
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.responses import _redirect, _safe_next

logger = logging.getLogger("kitshot")

STORAGE = "/settings/advanced#storage"
ACTIONS = ("remove", "partial")
"""Delete the whole repository, or only its unfinished downloads."""


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx

    def used_repos() -> set[str]:
        conn = deps.connect()
        try:
            current = deps.settings_now(conn)
            return cleanup.used_repos(current.style.model, current.picture.background)
        finally:
            conn.close()

    @router.post("/storage/models")
    async def storage_models(request: Request) -> Response:
        form = await form_of(request)
        repo = str(form.get("repo") or "")
        action = str(form.get("action") or "")
        if repo not in models.REPOS or action not in ACTIONS:
            raise HTTPException(404)
        back = _safe_next(str(form.get("next") or ""), STORAGE)
        t = await run_in_threadpool(deps.translator, request)
        if ctx.model_cache is None:
            return _redirect(back, err=t("msg.storage.absent"))
        if ctx.download is not None and ctx.download.status().running:
            return _redirect(back, err=t("msg.storage.downloading"))
        name = t(f"models.repo.{repo}")
        cache = ctx.model_cache()

        def delete() -> int | None:
            """Bytes freed; None when the selected style uses the repository."""
            if action == "partial":
                return cleanup.remove_partials(cache, repo)
            if repo in used_repos():
                return None
            size = cleanup.folder_size(cache.repo_dir(repo))
            cleanup.remove_model(cache, repo)
            return size

        try:
            freed = await run_in_threadpool(delete)
        except OSError as exc:
            logger.warning("could not delete %s (%s): %s", repo, action, exc)
            return _redirect(back, err=t("msg.storage.failed", name=name))
        if freed is None:
            return _redirect(back, err=t("msg.storage.in_use", name=name))
        key = "msg.storage.partial_removed" if action == "partial" else "msg.storage.removed"
        logger.info("deleted %s (%s): %s freed", repo, action, gigabytes(freed))
        return _redirect(back, msg=t(key, name=name, size=gigabytes(freed)))

    return router
