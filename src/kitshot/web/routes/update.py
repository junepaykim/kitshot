"""The update offer's actions (Phase 13): check now, later, and update.

Updating runs only where the desktop app set `AppContext.install_update` (Windows, a folder
that is not a git checkout): it starts `Start.bat --update` in a console of its own and quits
Kitshot, as the files cannot be replaced while Kitshot runs.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.pipeline import settings_history
from kitshot.runtime.update_service import UpdateStatus
from kitshot.web import whats_new
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to, wants_json

ABOUT = "/settings/advanced#about"


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx

    def reply(request: Request, back: str, status: UpdateStatus | None = None) -> Response:
        msg, err = "", ""
        as_json = wants_json(request)
        if not as_json and request.url.path != "/update/check":
            return _redirect(back)
        with closing(deps.connect()) as conn:
            t = deps.translator(request, conn)
            if ctx.updates is None:
                err = t("msg.update.absent")
                return JSONResponse({"error": err}) if as_json else _redirect(back, err=err)
            if status is not None:
                if status.error is not None:
                    err = t("msg.update.failed")
                elif status.available:
                    msg = t("msg.update.available", version=status.latest)
                else:
                    msg = t("msg.update.latest", version=status.current)
            if as_json:
                offer, parts = presentation.update_parts(request, conn, here=back)
                result = {"error": err} if err else {"ok": True, "message": msg}
                return JSONResponse({**result, "state": offer["state"], "parts": parts})
        return _redirect(back, msg=msg, err=err)

    @router.post("/update/check")
    async def check(request: Request) -> Response:
        """Ask GitHub now, whatever `updates.check` says: the user asked."""
        form = await form_of(request)
        back = back_to(form, ABOUT)
        status = (
            await run_in_threadpool(ctx.updates.check_now, manual=True) if ctx.updates else None
        )
        return await run_in_threadpool(reply, request, back, status)

    @router.post("/update/later")
    async def later(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        if ctx.updates is not None:
            version = form.get("version")
            await run_in_threadpool(ctx.updates.later, str(version) if version else None)
        return await run_in_threadpool(reply, request, back)

    @router.post("/update/reveal")
    async def reveal(request: Request) -> Response:
        back = back_to(await form_of(request), "/#update")
        if ctx.updates is not None:
            await run_in_threadpool(ctx.updates.reveal)
        return await run_in_threadpool(reply, request, back)

    @router.post("/whats-new/seen")
    async def whats_new_seen(request: Request) -> Response:
        """The What's new window was closed: this version is seen (app state, not a setting).
        `auto` (sent only when its box changed) turns `updates.show_whats_new` on or off."""
        form = await form_of(request)
        if ctx.updates is None:
            return Response(status_code=204)
        auto = form.get("auto")
        current = ctx.updates.current

        def work() -> None:
            whats_new.mark_seen(deps.data_dir, current)
            if auto not in ("0", "1"):
                return
            conn = deps.connect()
            try:
                settings_history.save(
                    conn,
                    {"updates.show_whats_new": auto == "1"},
                    defaults_path=ctx.defaults_path,
                )
            finally:
                conn.close()

        await run_in_threadpool(work)
        return Response(status_code=204)

    @router.post("/update/install", response_class=HTMLResponse)
    async def install(request: Request) -> Response:
        t = await run_in_threadpool(deps.translator, request)
        if ctx.updates is None or ctx.install_update is None:
            return _redirect("/", err=t("msg.update.not_here"))
        status = await run_in_threadpool(ctx.updates.status)
        if not status.available:
            return _redirect("/", msg=t("msg.update.latest", version=status.current))

        def render() -> Response:
            conn: sqlite3.Connection = deps.connect()
            try:
                return presentation.page(request, "updating.html", conn, release=status)
            finally:
                conn.close()

        response = await run_in_threadpool(render)
        assert ctx.install_update is not None
        try:
            # Starts the update's console, then quits Kitshot a moment later: this page is
            # sent first.
            await run_in_threadpool(ctx.install_update)
        except OSError as exc:
            return _redirect("/", err=t("msg.update.not_started", error=str(exc)))
        return response

    return router
