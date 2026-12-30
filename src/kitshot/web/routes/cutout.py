"""Independent cutout status, consent and batch actions."""

from __future__ import annotations

import sqlite3

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.settings_values import MASKED_BACKGROUNDS
from kitshot.persistence import db, masks
from kitshot.persistence.settings import SettingsError
from kitshot.setup.models import gigabytes, validate_cutout_download
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to
from kitshot.web.settings_view import cutout_context


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    wake = deps.wake

    @router.get("/settings/cutout/status", response_class=HTMLResponse)
    def cutout_status(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        current = settings_now(conn)
        return presentation.fragment(
            request,
            "_cutout_status.html",
            conn,
            settings=current,
            **cutout_context(deps, conn, current),
        )

    @router.post("/settings/cutout/{action}")
    async def cutout_action(action: str, request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/settings/basic")

        def apply() -> Response:
            conn = deps.connect()
            try:
                t = deps.translator(request, conn)
                current = settings_now(conn)
                if current.picture.background not in MASKED_BACKGROUNDS:
                    return _redirect(back, err=t("settings.cutout.select_first"))
                if ctx.models is None:
                    return _redirect(back, err=t("msg.models.absent"))
                if action == "download":
                    if form.get("confirm") != "download" or ctx.download is None:
                        return _redirect(back, err=t("msg.models.confirm"))
                    try:
                        status = ctx.inspect_model(masks.MODEL, current)
                        if status.ready:
                            return _redirect(back, err=t("settings.cutout.recheck"))
                        validate_cutout_download(
                            status, str(form.get("cutout_download_token") or "")
                        )
                        if not ctx.download.start_approved(status):
                            return _redirect(back, err=t("msg.models.running"))
                    except (OSError, SettingsError):
                        return _redirect(back, err=t("worker.reason.model_cache_error"))
                    except ValueError:
                        return _redirect(back, err=t("settings.cutout.recheck"))
                    size = gigabytes(status.missing_bytes)
                    return _redirect(back, msg=t("msg.models.started", size=size))
                if action != "batch":
                    raise HTTPException(404)
                try:
                    status = ctx.inspect_model(masks.MODEL, current)
                except (OSError, SettingsError):
                    return _redirect(back, err=t("worker.reason.model_cache_error"))
                if not status.ready:
                    return _redirect(back, err=t("settings.cutout.model_required"))
                career = db.active_career_id(conn)
                if career is None or form.get("career_id") != str(career):
                    return _redirect(back, err=t("settings.cutout.career_changed"))
                try:
                    count = masks.enqueue_batch(conn, career, masks.MODEL, deps.data_dir)
                except ValueError:
                    return _redirect(back, err=t("settings.cutout.career_changed"))
                wake()
                return _redirect(back, msg=t("settings.cutout.added", count=count))
            finally:
                conn.close()

        return await run_in_threadpool(apply)

    return router
