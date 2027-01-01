"""The picture wall (Phase 12h): everyone's current picture, newest first, with filters."""

from __future__ import annotations

import sqlite3
from functools import partial
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.settings_values import Settings
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manual
from kitshot.pipeline.publish import FolderNotSetError, PublishConflictError, PublishError
from kitshot.web import filters, live, thumbnail_identity
from kitshot.web.actions import run_bulk
from kitshot.web.dependencies import AppDependencies, form_career
from kitshot.web.filters import GalleryFilter
from kitshot.web.forms import form_of
from kitshot.web.messages import (
    manual_error_text,
    manual_summary,
    removal_summary,
    removal_undo_summary,
)
from kitshot.web.presentation import Presentation
from kitshot.web.queries import gallery as gallery_reads
from kitshot.web.responses import _redirect, _safe_next, wants_json


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    Conn = deps.connection

    def wall(request: Request, conn: sqlite3.Connection) -> dict[str, Any]:
        career = load_career(conn)
        settings = deps.settings_now(conn)
        hide = settings.display.hide_abilities
        f, rows, total, pages = filters.one_page(
            lambda asked: gallery_reads.gallery_page(conn, career.id, asked) if career else ([], 0),
            GalleryFilter.from_query(request.query_params, hide_abilities=hide),
            gallery_reads.GALLERY_PER_PAGE,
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
            roles=filters.role_options(context["f"].role),
            **context,
        )

    @router.get("/gallery/part", response_class=HTMLResponse)
    def gallery_part(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        """The wall without the page around it, for live updates."""
        return presentation.fragment(request, "_gallery.html", conn, **wall(request, conn))

    async def gallery_action(request: Request, action: str) -> Response:
        form = await form_of(request)
        t = await run_in_threadpool(deps.translator, request)
        target = str(form.get("next") or "")
        try:
            back = _safe_next(target, "/gallery") if "\\" not in target else "/gallery"
        except ValueError:
            back = "/gallery"
        is_json = wants_json(request)

        def error(message: str, status: int, *, retryable: bool = False) -> Response:
            if is_json:
                body = {"ok": False, "error": message}
                if retryable:
                    body["retryable"] = True
                return JSONResponse(body, status_code=status)
            return _redirect(back, err=message)

        values = form.getlist("uid")
        packed = form.getlist("uids")
        uids = []
        undo_token = form.get("undo_token")
        if action == "undo":
            if not isinstance(undo_token, str) or len(undo_token) != 43:
                return error(t("gallery.undo_invalid"), 409)
        else:
            if packed:
                # Keep the serialized field within the form parser's part-size limit,
                # and bound the number of IDs before performing any database work.
                if (
                    values
                    or len(packed) != 1
                    or not isinstance(packed[0], str)
                    or len(packed[0]) > 1024 * 1024
                    or packed[0].count(",") >= 100_000
                ):
                    return error(t("msg.player.bad_id"), 400)
                values = packed[0].split(",")
            if not values:
                return error(t("msg.player.tick_first"), 400)
            if any(
                not isinstance(raw, str)
                or not raw.isascii()
                or not raw.isdecimal()
                or len(raw) > 10
                or not 1 <= int(raw) <= 0xFFFFFFFF
                for raw in values
            ):
                return error(t("msg.player.bad_id"), 400)
            uids = list(dict.fromkeys(int(raw) for raw in values))
            if len(values) - len(uids) >= gallery_reads.GALLERY_PER_PAGE:
                return error(t("msg.player.bad_id"), 400)

        undo_retryable = False

        def run() -> dict[str, Any]:
            nonlocal undo_retryable
            conn = deps.connect()
            try:
                career = form_career(conn, form.get("career_id"), t)
                settings = deps.settings_now(conn)
                fresh = partial(deps.settings_now, conn)
                if action == "undo":
                    first_read = True

                    def undo_settings() -> Settings:
                        nonlocal first_read, undo_retryable
                        current = fresh()
                        # The first read is inside the active-career transaction,
                        # before token consumption. Later reads are for publication.
                        if first_read:
                            first_read = False
                            folder = current.paths.fm_user_dir
                            if folder is None or not folder.is_dir():
                                undo_retryable = True
                                raise FolderNotSetError()
                        return current

                    result = manual.restore_removed_pictures(
                        conn,
                        career.id,
                        career.key,
                        undo_token,
                        settings,
                        active_only=True,
                        undo_store=deps.removal_undo,
                        read_settings=undo_settings,
                    )
                    done = len(result.restored)
                    skipped = len(result.skipped)
                    return {
                        "done": done,
                        "restored": done,
                        "skipped": skipped,
                        "message": removal_undo_summary(result, t),
                    }
                if action == "remove":
                    removal = manual.remove_pictures(
                        conn,
                        career.id,
                        career.key,
                        uids,
                        settings,
                        active_only=True,
                        undo_store=deps.removal_undo,
                        read_settings=fresh,
                    )
                    message, skipped_items = removal_summary(removal, t)
                    return {
                        "message": message,
                        "done": len(removal.removed),
                        "removed": len(removal.removed),
                        "skipped": len(skipped_items),
                        "skipped_items": skipped_items,
                        "undo_token": removal.undo_token,
                    }

                def selection(uid: int) -> sqlite3.Row | None:
                    return conn.execute(
                        "SELECT i.id AS image_id, custom.unique_id AS custom_id FROM players p"
                        " LEFT JOIN images i ON i.career_id=p.career_id"
                        " AND i.unique_id=p.unique_id AND i.is_current=1"
                        " LEFT JOIN custom_portraits custom ON custom.career_id=p.career_id"
                        " AND custom.unique_id=p.unique_id"
                        " WHERE p.career_id=? AND p.unique_id=?",
                        (career.id, uid),
                    ).fetchone()

                # Gallery actions apply to current AI pictures, including stale cross-page picks.
                eligible = []
                stale = []
                for uid in uids:
                    row = selection(uid)
                    if row is not None and row["custom_id"] is not None:
                        stale.append((uid, manual.REFUSALS["custom_portrait"]))
                    elif row is None or row["image_id"] is None:
                        stale.append((uid, manual.REFUSALS["no_picture"]))
                    else:
                        eligible.append(uid)

                def checked_settings(own: sqlite3.Connection) -> Settings:
                    # run_bulk reads settings inside its active-career write transaction.
                    # Reroll normally supports people without a picture; a Gallery pick must
                    # still have a current portrait before queuing it. The pipeline refuses
                    # custom portraits that appeared after the first read.
                    for uid in eligible:
                        row = selection(uid)
                        if row is None or (row["custom_id"] is None and row["image_id"] is None):
                            raise manual.ManualError(
                                "The selected portrait changed", "picture_changed"
                            )
                    return deps.settings_now(own)

                result, message = run_bulk(
                    conn, career.id, eligible, settings, action, checked_settings, t
                )
                if stale:
                    result.skipped.extend(stale)
                    message = t(
                        "msg.bulk.new_picture" if action == "new-picture" else "msg.bulk.new_face",
                        summary=manual_summary(result, t),
                    )
                return {
                    "message": message,
                    "done": len(result.queued),
                    "skipped": len(result.skipped),
                }
            finally:
                conn.close()

        try:
            result = await run_in_threadpool(run)
        except manual.ManualError as exc:
            message = (
                t("gallery.undo_invalid")
                if exc.code == "invalid_undo"
                else manual_error_text(exc, t)
            )
            return error(message, 409)
        except HTTPException as exc:
            return error(str(exc.detail), exc.status_code)
        except FolderNotSetError:
            if action == "undo":
                deps.wake()
                return error(t("gallery.undo_failed"), 409, retryable=undo_retryable)
            return error(t("problem.do.folder"), 409)
        except PublishConflictError:
            if action == "undo":
                deps.wake()
                return error(t("gallery.undo_failed"), 409)
            return error(t("gallery.remove_conflict"), 409)
        except (PublishError, OSError, sqlite3.Error):
            if action == "undo":
                deps.wake()
                return error(t("gallery.undo_failed"), 500)
            message = (
                t("gallery.remove_failed") if action == "remove" else t("gallery.queue_failed")
            )
            return error(message, 500)
        deps.wake()
        if is_json:
            return JSONResponse({"ok": True, **result})
        return _redirect(back, msg=result["message"])

    @router.post("/gallery/remove")
    async def gallery_remove(request: Request) -> Response:
        return await gallery_action(request, "remove")

    @router.post("/gallery/new-picture")
    async def gallery_new_picture(request: Request) -> Response:
        return await gallery_action(request, "new-picture")

    @router.post("/gallery/new-face")
    async def gallery_new_face(request: Request) -> Response:
        return await gallery_action(request, "new-face")

    @router.post("/gallery/undo")
    async def gallery_undo(request: Request) -> Response:
        return await gallery_action(request, "undo")

    return router
