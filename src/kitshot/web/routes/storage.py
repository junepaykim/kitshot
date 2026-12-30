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
import secrets
import sqlite3
import time
from contextlib import closing, nullcontext
from datetime import datetime

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.persistence import db, retention_events
from kitshot.persistence.retention_owners import keep_in_album, resolve_holds_bulk, resolve_standard
from kitshot.persistence.retention_status import cleanup_status, retry_failed
from kitshot.setup import cleanup, models
from kitshot.setup.models import gigabytes
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to, wants_json
from kitshot.web.security import origin_tuple

logger = logging.getLogger("kitshot")

STORAGE = "/settings/advanced#storage"
ACTIONS = ("remove", "partial")
"""Delete the whole repository, or only its unfinished downloads."""
PORTRAITS = "/settings/advanced#portrait-storage"
HOLD_CHOICES = ("album", "standard")
"""Keep a held owner's older versions in the album, or apply the Standard policy."""


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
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

    router.include_router(create_hold_router(deps, presentation))
    return router


def held_page(value: object) -> int:
    """Clamp even oversized page input before passing it to SQLite."""
    raw = str(value).strip()
    digits = raw.removeprefix("+").lstrip("0")
    if len(digits) > 19 and digits.isascii() and digits.isdecimal():
        return 2**63 - 1
    try:
        return min(max(1, int(raw)), 2**63 - 1)
    except ValueError:
        return 1


def held_scope(value: object) -> str:
    return "active_career" if value == "active_career" else "all"


def create_hold_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()

    def refreshed(
        request: Request,
        conn: sqlite3.Connection,
        page: int,
        scope: str,
        message: str = "",
        **counts: int,
    ) -> Response:
        status = cleanup_status(conn, int(time.time()), held_page=page, held_scope=scope)
        fragment = presentation.fragment(
            request,
            "_portrait_storage.html" if wants_json(request) else "_portrait_holds.html",
            conn,
            portrait_storage=status,
            holds_open=True,
        )
        if not wants_json(request):
            return fragment
        return JSONResponse(
            dict(
                ok=True,
                message=message,
                html=fragment.body.decode(),
                held_people=status.held_people,
                held_versions=status.held_versions,
                held_active_career_people=status.held_active_career_people,
                held_active_career_versions=status.held_active_career_versions,
                page=status.held_page,
                total_pages=status.held_total_pages,
                scope=status.held_scope,
                **counts,
            ),
            headers={"Cache-Control": "no-store"},
        )

    @router.get("/storage/portraits/holds")
    def storage_holds(request: Request) -> Response:
        origins = request.headers.getlist("origin")
        target = origin_tuple(f"{request.url.scheme}://{request.headers['host']}")
        if (
            origins
            and (len(origins) != 1 or origin_tuple(origins[0]) != target)
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            raise HTTPException(403)
        supplied = request.headers.get("x-csrf-token", "")
        expected_csrf = presentation.templates.env.globals["csrf_token"]
        if not secrets.compare_digest(supplied.encode("utf-8"), expected_csrf.encode("ascii")):
            raise HTTPException(403)
        scope = request.query_params.get("scope", "all")
        if scope not in ("all", "active_career"):
            raise HTTPException(400)
        with closing(deps.connect()) as conn:
            conn.execute("BEGIN")
            return refreshed(request, conn, held_page(request.query_params.get("page")), scope)

    async def resolve(request: Request, *, bulk: bool) -> Response:
        form = await form_of(request)
        choice = str(form.get("choice") or "")
        scope = str(form.get("scope") or ("" if bulk else "all"))
        back = back_to(form, PORTRAITS)
        page = held_page(form.get("page"))
        view_scope = held_scope(form.get("view_scope", scope))

        def run() -> Response:
            with closing(deps.connect()) as conn:
                t = deps.translator(request, conn)

                def failure(key: str, code: int) -> Response:
                    if wants_json(request):
                        return JSONResponse(
                            {"ok": False, "message": t(key)},
                            status_code=code,
                            headers={"Cache-Control": "no-store"},
                        )
                    return _redirect(back, err=t(key))

                if choice not in HOLD_CHOICES or scope not in ("all", "active_career"):
                    if not bulk and not wants_json(request):
                        raise HTTPException(404)
                    return failure("msg.portrait_storage.invalid_hold", 400)

                counts = {}
                with db.transaction(conn):
                    if bulk:
                        if form.get("confirmed") != "yes":
                            return failure("msg.portrait_storage.confirm_hold", 400)
                        status = cleanup_status(conn, int(time.time()), held_scope=scope)
                        career = None
                        if scope == "active_career":
                            career = status.held_active_career_id
                            if career is None or form.get("career_id") != str(career):
                                return failure("msg.portrait_storage.career_changed", 409)
                        expected = (
                            (status.held_active_career_people, status.held_active_career_versions)
                            if career is not None
                            else (status.held_people, status.held_versions)
                        )
                        if any(
                            form.get(key) is not None and form.get(key) != str(value)
                            for key, value in zip(("people", "versions"), expected, strict=True)
                        ):
                            return failure("msg.portrait_storage.count_changed", 409)
                        outcome = resolve_holds_bulk(conn, choice=choice, career_id=career)
                        counts = {
                            "resolved_people": outcome.resolved_people,
                            "album_people": outcome.album_people,
                            "standard_people": outcome.standard_people,
                            "released_versions": outcome.released_versions,
                        }
                        message = t(
                            "msg.portrait_storage.bulk_resolved",
                            people=outcome.resolved_people,
                            versions=outcome.released_versions,
                        )
                    else:
                        try:
                            owner = int(str(form.get("owner") or ""))
                            if not 0 < owner < 2**63:
                                raise ValueError
                        except ValueError:
                            if not wants_json(request):
                                raise HTTPException(404) from None
                            return failure("msg.portrait_storage.invalid_hold", 400)
                        if not conn.execute(
                            "SELECT 1 FROM images WHERE retention_owner=? AND legacy_hold=1"
                            " AND storage_state='full' LIMIT 1",
                            (owner,),
                        ).fetchone():
                            return failure("msg.portrait_storage.no_hold", 409)
                        if choice == "album":
                            keep_in_album(conn, owner)
                            policy = "album"
                        else:
                            policy = "standard" if resolve_standard(conn, owner) else "album"
                        message = t(f"msg.portrait_storage.hold.{policy}")
                # Reconciliation marks the write transaction for one wake after commit.
                if not wants_json(request):
                    return _redirect(back, msg=message)
                conn.execute("BEGIN")
                return refreshed(request, conn, page, view_scope, message, **counts)

        return await run_in_threadpool(run)

    @router.post("/storage/portraits/hold")
    async def storage_hold(request: Request) -> Response:
        return await resolve(request, bulk=False)

    @router.post("/storage/portraits/hold/bulk")
    async def storage_hold_bulk(request: Request) -> Response:
        return await resolve(request, bulk=True)

    return router
