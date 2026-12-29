"""The picture wall (Phase 12h): everyone's current picture, newest first, with filters."""

from __future__ import annotations

import sqlite3
from functools import partial
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manual
from kitshot.pipeline.publish import FolderNotSetError, PublishConflictError, PublishError
from kitshot.web import filters, live, queries, thumbnail_identity
from kitshot.web.dependencies import AppDependencies, form_career
from kitshot.web.filters import GalleryFilter
from kitshot.web.forms import form_of
from kitshot.web.messages import manual_error_text, removal_summary
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, _safe_next, wants_json


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    Conn = deps.connection

    def wall(request: Request, conn: sqlite3.Connection) -> dict[str, Any]:
        career = load_career(conn)
        settings = deps.settings_now(conn)
        hide = settings.display.hide_abilities
        f, rows, total, pages = filters.one_page(
            lambda asked: queries.gallery_page(conn, career.id, asked) if career else ([], 0),
            GalleryFilter.from_query(request.query_params, hide_abilities=hide),
            queries.GALLERY_PER_PAGE,
        )
        thumbnail_identity.decorate(deps, conn, rows, settings)
        return {
            "settings": settings,
            "sorts": filters.GALLERY_PLAIN_SORTS if hide else filters.GALLERY_SORTS,
            "f": f,
            "rows": rows,
            "total": total,
            "pages": pages,
            "has_career": career is not None,
            "career": career,
        }

    @router.get("/gallery", response_class=HTMLResponse)
    def gallery(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        context = wall(request, conn)
        rev = live.initial_pictures_revision(conn, context["career"])
        return presentation.page(
            request,
            "gallery.html",
            conn,
            rev=rev,
            portrait_instance=deps.thumbnail_namespace,
            wheres=filters.WHERE_FILTERS,
            groups=filters.GALLERY_GROUPS,
            roles=filters.ROLES,
            **context,
        )

    @router.get("/gallery/part", response_class=HTMLResponse)
    def gallery_part(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        """The wall without the page around it, for live updates."""
        return presentation.fragment(request, "_gallery.html", conn, **wall(request, conn))

    @router.post("/gallery/remove")
    async def gallery_remove(request: Request) -> Response:
        form = await form_of(request)
        t = await run_in_threadpool(deps.translator, request)
        target = str(form.get("next") or "")
        try:
            back = _safe_next(target, "/gallery") if "\\" not in target else "/gallery"
        except ValueError:
            back = "/gallery"
        is_json = wants_json(request)

        def error(message: str, status: int) -> Response:
            if is_json:
                return JSONResponse({"ok": False, "error": message}, status_code=status)
            return _redirect(back, err=message)

        values = form.getlist("uid")
        if not values:
            return error(t("msg.player.tick_first"), 400)
        if len(values) > queries.GALLERY_PER_PAGE or any(
            not isinstance(raw, str)
            or not raw.isascii()
            or not raw.isdecimal()
            or len(raw) > 10
            or not 1 <= int(raw) <= 0xFFFFFFFF
            for raw in values
        ):
            return error(t("msg.player.bad_id"), 400)
        uids = [int(raw) for raw in values]

        def run() -> manual.RemovalResult:
            conn = deps.connect()
            try:
                career = form_career(conn, form.get("career_id"), t)
                settings = deps.settings_now(conn)
                return manual.remove_pictures(
                    conn,
                    career.id,
                    career.key,
                    uids,
                    settings,
                    active_only=True,
                    read_settings=partial(deps.settings_now, conn),
                )
            finally:
                conn.close()

        try:
            result = await run_in_threadpool(run)
        except manual.ManualError as exc:
            return error(manual_error_text(exc, t), 409)
        except HTTPException as exc:
            return error(str(exc.detail), exc.status_code)
        except FolderNotSetError:
            return error(t("problem.do.folder"), 409)
        except PublishConflictError:
            return error(t("gallery.remove_conflict"), 409)
        except (PublishError, OSError, sqlite3.Error):
            return error(t("gallery.remove_failed"), 500)
        deps.wake()
        message, skipped = removal_summary(result, t)
        if is_json:
            return JSONResponse(
                {
                    "ok": True,
                    "message": message,
                    "removed": len(result.removed),
                    "skipped": len(skipped),
                    "skipped_items": skipped,
                }
            )
        return _redirect(back, msg=message)

    return router
