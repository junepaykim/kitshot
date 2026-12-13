"""The picture wall (Phase 12h): everyone's current picture, newest first, with filters."""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response

from kitshot.persistence.jobs import load_career
from kitshot.web import filters, live, queries, thumbnail_identity
from kitshot.web.dependencies import AppDependencies
from kitshot.web.filters import GalleryFilter
from kitshot.web.presentation import Presentation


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

    return router
