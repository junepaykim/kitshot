"""Settings' Storage card actions (user, 2026-11-29; FEAT-013 step 5).

A model the selected picture style does not use can be deleted, and the unfinished downloads
of one it uses; nothing while a download runs. The worker may still hold a model it drew with
before the style changed: on Windows its files cannot be deleted then, and the page says to
try again after Kitshot restarts.

Portrait cleanup: "Clean up now" only wakes the same retention service that expires work on
its own. It processes what is already due with the same protections and never shortens a
grace period. Failed work can be retried at once, and an owner whose pre-upgrade history was
put on hold can be resolved to the album or to the Standard policy (each with fresh grace).
"""

from __future__ import annotations

import logging
import time
from contextlib import closing, nullcontext
from datetime import datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool

from kitshot.persistence import db, retention_events
from kitshot.persistence.retention_owners import keep_in_album, resolve_standard
from kitshot.persistence.retention_status import cleanup_status, retry_failed
from kitshot.setup import cleanup, models
from kitshot.setup.models import gigabytes
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.responses import _redirect, back_to

logger = logging.getLogger("kitshot")

STORAGE = "/settings/advanced#storage"
ACTIONS = ("remove", "partial")
"""Delete the whole repository, or only its unfinished downloads."""
PORTRAITS = "/settings/advanced#portrait-storage"
HOLD_CHOICES = ("album", "standard")
"""Keep a held owner's older versions in the album, or apply the Standard policy."""


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx

    @router.post("/storage/models")
    async def storage_models(request: Request) -> Response:
        form = await form_of(request)
        repo = str(form.get("repo") or "")
        action = str(form.get("action") or "")
        if repo not in models.REPOS or action not in ACTIONS:
            raise HTTPException(404)
        back = back_to(form, STORAGE)

        def delete() -> Response:
            t = deps.translator(request)
            if ctx.model_cache is None:
                return _redirect(back, err=t("msg.storage.absent"))
            name = t(f"models.repo.{repo}")
            guard = ctx.download.idle_guard() if ctx.download is not None else nullcontext(True)
            with guard as idle:
                if not idle:
                    return _redirect(back, err=t("msg.storage.downloading"))
                cache = ctx.model_cache()
                try:
                    if action == "partial":
                        freed = cleanup.remove_partials(cache, repo)
                    else:
                        # Hold settings writes until the checked repository has been removed.
                        with closing(deps.connect()) as conn, db.transaction(conn):
                            current = deps.settings_now(conn)
                            if repo in cleanup.used_repos(
                                current.style, current.picture.background
                            ):
                                return _redirect(back, err=t("msg.storage.in_use", name=name))
                            freed = cleanup.folder_size(cache.repo_dir(repo))
                            cleanup.remove_model(cache, repo)
                except OSError as exc:
                    logger.warning("could not delete %s (%s): %s", repo, action, exc)
                    return _redirect(back, err=t("msg.storage.failed", name=name))
            key = "msg.storage.partial_removed" if action == "partial" else "msg.storage.removed"
            logger.info("deleted %s (%s): %s freed", repo, action, gigabytes(freed))
            return _redirect(back, msg=t(key, name=name, size=gigabytes(freed)))

        return await run_in_threadpool(delete)

    @router.post("/storage/portraits/cleanup")
    async def storage_cleanup(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, PORTRAITS)
        t = await run_in_threadpool(deps.translator, request)

        def status():
            conn = deps.connect()
            try:
                return cleanup_status(conn, int(time.time()))
            finally:
                conn.close()

        now = await run_in_threadpool(status)
        if not retention_events.wake(ctx.db_path):
            return _redirect(back, err=t("msg.portrait_storage.no_service"))
        if now.due:
            return _redirect(back, msg=t("msg.portrait_storage.started", n=now.due))
        if now.next_at is not None:
            day = datetime.fromtimestamp(now.next_at).date().isoformat()
            return _redirect(back, msg=t("msg.portrait_storage.nothing_due_until", date=day))
        return _redirect(back, msg=t("msg.portrait_storage.nothing_due"))

    @router.post("/storage/portraits/retry")
    async def storage_retry(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, PORTRAITS)
        t = await run_in_threadpool(deps.translator, request)

        def retry() -> int:
            conn = deps.connect()
            try:
                with db.transaction(conn):
                    return retry_failed(conn, int(time.time()))
            finally:
                conn.close()

        n = await run_in_threadpool(retry)
        retention_events.wake(ctx.db_path)
        return _redirect(back, msg=t("msg.portrait_storage.retrying", n=n))

    @router.post("/storage/portraits/hold")
    async def storage_hold(request: Request) -> Response:
        form = await form_of(request)
        choice = str(form.get("choice") or "")
        try:
            owner = int(str(form.get("owner") or ""))
        except ValueError:
            raise HTTPException(404) from None
        if choice not in HOLD_CHOICES:
            raise HTTPException(404)
        back = back_to(form, PORTRAITS)
        t = await run_in_threadpool(deps.translator, request)

        def resolve() -> str | None:
            """The policy the held versions now follow; None when nothing was held."""
            conn = deps.connect()
            try:
                with db.transaction(conn):
                    if not conn.execute(
                        "SELECT 1 FROM images WHERE retention_owner=? AND legacy_hold=1"
                        " AND storage_state='full' LIMIT 1",
                        (owner,),
                    ).fetchone():
                        return None
                    if choice == "album":
                        keep_in_album(conn, owner)
                        return "album"
                    # An album member stays one: its holds follow the album policy.
                    return "standard" if resolve_standard(conn, owner) else "album"
            finally:
                conn.close()

        policy = await run_in_threadpool(resolve)
        if policy is None:
            return _redirect(back, err=t("msg.portrait_storage.no_hold"))
        retention_events.wake(ctx.db_path)
        return _redirect(back, msg=t(f"msg.portrait_storage.hold.{policy}"))

    return router
