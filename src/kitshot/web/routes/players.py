"""Players routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from functools import partial

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.age import audience, table_name
from kitshot.core.classify import Group
from kitshot.core.job_records import Career
from kitshot.core.planner import REFERENCE_KINDS
from kitshot.core.traits import eyes_drawn_round
from kitshot.i18n import Translator
from kitshot.persistence import photo_index, player_queries
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manual
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.pipeline.publish import PublishError
from kitshot.runtime.logging import logger
from kitshot.web import queries
from kitshot.web.dependencies import AppDependencies, need_career, translator_for
from kitshot.web.forms import form_of
from kitshot.web.messages import manual_error_text, manual_summary, problem_line, review_problem
from kitshot.web.presentation import Presentation, portrait_gender, uses_reference
from kitshot.web.queries import PlayerPageFilter
from kitshot.web.responses import _redirect, _safe_next


def _form_career(conn: sqlite3.Connection, posted_id: object, t: Translator) -> Career:
    career = need_career(conn, t)
    if posted_id != str(career.id):
        raise CareerChanged()
    return career


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    settings_now = deps.settings_now
    data_dir = deps.data_dir
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake

    @router.get("/players", response_class=HTMLResponse)
    def players(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        career = load_career(conn)
        f, rows, total, pages = queries.one_page(
            lambda asked: (
                player_queries.players_page(conn, career.id, asked) if career else ([], 0)
            ),
            PlayerPageFilter.from_query(request.query_params),
            player_queries.PER_PAGE,
        )
        club_name = None
        if f.club_id is not None and career is not None:
            club_name = player_queries.club_name(conn, career.id, f.club_id)
            if club_name is None:
                club_name = str(f.club_id)
        # A search, a club or an empty list among the picture targets: how many the same
        # filters find in the whole save, so they are one click away (Phase 17h).
        everyone = None
        searched = f.q or f.club or f.club_id is not None or not total
        if career is not None and f.shown == "targets" and searched:
            everyone = player_queries.player_count(conn, career.id, replace(f, shown="everyone"))
        return page(
            request,
            "players.html",
            conn,
            career=career,
            f=f,
            rows=rows,
            total=total,
            pages=pages,
            club_name=club_name,
            leagues=queries.LEAGUES,
            origins=queries.ORIGINS,
            roles=queries.ROLES,
            group_filters=queries.GROUP_FILTERS,
            picture_filters=queries.PICTURE_FILTERS,
            photo_filters=queries.PHOTO_FILTERS,
            photo_status=photo_index.status(conn),
            scopes=queries.SCOPES,
            shown_options=queries.SHOWN,
            everyone=everyone if everyone and everyone > total else None,
            sorts=list(queries.SORTS),
            here=str(request.url.path) + ("?" + request.url.query if request.url.query else ""),
        )

    @router.post("/players/action")
    async def players_action(request: Request) -> Response:
        form = await form_of(request)
        back = _safe_next(str(form.get("next") or ""), "/players")
        t = await run_in_threadpool(deps.translator, request)
        try:
            uids = [int(x) for x in form.getlist("uid")]
        except ValueError:
            return _redirect(back, err=t("msg.player.bad_id"))
        if not uids:
            return _redirect(back, err=t("msg.player.tick_first"))
        action = form.get("action")

        def run() -> str:
            conn = deps.connect()
            try:
                career = _form_career(conn, form.get("career_id"), t)
                settings = settings_now(conn)
                # Read again under the write lock, so a settings change saved meanwhile stands.
                fresh = partial(settings_now, conn)
                if action == "generate":
                    group = str(form.get("group") or manual.DEFAULT_GROUP)
                    r = manual.generate(
                        conn,
                        career.id,
                        uids,
                        settings,
                        group,
                        active_only=True,
                        read_settings=fresh,
                    )
                    return t(
                        "msg.bulk.generate", group=t(f"group.{group}"), summary=manual_summary(r, t)
                    )
                if action == "new-picture":
                    r = manual.new_pictures(
                        conn, career.id, uids, settings, active_only=True, read_settings=fresh
                    )
                    return t("msg.bulk.new_picture", summary=manual_summary(r, t))
                if action == "retry":  # the review page (Phase 12i)
                    r = manual.retry_many(
                        conn, career.id, uids, settings, active_only=True, read_settings=fresh
                    )
                    return t("msg.bulk.retry", summary=manual_summary(r, t))
                if action == "new-face":
                    r = manual.new_faces(
                        conn, career.id, uids, settings, active_only=True, read_settings=fresh
                    )
                    return t("msg.bulk.new_face", summary=manual_summary(r, t))
                if action == "pin":
                    pin = str(form.get("pin") or "")
                    r = manual.set_pin(
                        conn,
                        career.id,
                        uids,
                        pin or None,
                        settings,
                        active_only=True,
                        read_settings=fresh,
                    )
                    if pin in ("a", "b", "c"):
                        return t(
                            "msg.bulk.pin", group=t(f"group.{pin}"), summary=manual_summary(r, t)
                        )
                    what = "msg.bulk.pinned_never" if pin == "never" else "msg.bulk.unpinned"
                    return t(what, count=len(r.pinned))
                raise ManualError(f"unknown action {action!r}")
            finally:
                conn.close()

        try:
            message = await run_in_threadpool(run)
        except ManualError as exc:
            return _redirect(back, err=manual_error_text(exc, t))
        except (PublishError, OSError) as exc:
            if action not in {"generate", "pin"}:
                raise
            logger.error("publishing failed after bulk %s", action, exc_info=exc)
            return _redirect(
                back, err=t("msg.player.publish_failed", error=problem_line(str(exc), t))
            )
        except HTTPException as exc:
            return _redirect(back, err=str(exc.detail))
        wake()
        return _redirect(back, msg=message)

    @router.get("/players/{uid}", response_class=HTMLResponse)
    def player(uid: int, request: Request, conn: sqlite3.Connection = Conn) -> Response:
        settings = settings_now(conn)
        t = translator_for(request, settings)
        career = need_career(conn, t)
        detail = queries.player_detail(conn, career.id, uid, data_dir)
        if detail is None:
            raise HTTPException(404, t("msg.player.none", uid=uid))
        for job in detail["jobs"]:  # an error folded under what happened (Phase 12e)
            job["problem"] = review_problem(f"job-{job['id']}", job.get("error"), t)
        p = detail["player"]
        group_for_redraw = p["group_name"] or (
            detail["current"]["group_name"] if detail["current"] else None
        )
        return page(
            request,
            "player.html",
            conn,
            career=career,
            d=detail,
            p=p,
            settings=settings,
            age_table=table_name(p["group_name"], bool(p["at_my_club"]), **audience(p)),
            next_portrait_gender=portrait_gender(p, settings),
            redraw_reference=uses_reference("redraw", p, settings, detail["current"]),
            eyes_round=bool(detail["sheet"])
            and not detail["sheet"]["man"]
            and eyes_drawn_round(
                detail["sheet"]["fields"]["eye_shape"],
                detail["sheet"]["fields"]["base_seed"],
                settings.my_club.round_eyes,
            ),
            group_for_redraw=group_for_redraw,
            photo_status=photo_index.status(conn),
            reference_kinds=REFERENCE_KINDS,
            groups=[g.value for g in Group],
        )

    @router.post("/players/{uid}/{action}")
    async def player_action(uid: int, action: str, request: Request) -> Response:
        form = await form_of(request)
        back = f"/players/{uid}"
        t = await run_in_threadpool(deps.translator, request)
        # The picture cards' quick actions (Phase 17f) post by script and show the answer in
        # place: JSON instead of a redirect with a message.
        wants_json = "application/json" in request.headers.get("accept", "")

        def answer(to: str, msg: str | None = None, err: str | None = None) -> Response:
            if not wants_json:
                return _redirect(to, msg=msg, err=err)
            if err is not None:
                return JSONResponse({"ok": False, "error": err})
            reply = {"ok": True, "message": msg}
            if action == "flag":  # the card's note: not "Queued" (Phase 17m)
                reply["note"] = t("gallery.sent")
            return JSONResponse(reply)

        def run() -> str:
            conn = deps.connect()
            try:
                career = _form_career(conn, form.get("career_id"), t)
                settings = settings_now(conn)
                # Read again under the write lock, so a settings change saved meanwhile stands.
                fresh = partial(settings_now, conn)
                match action:
                    case "generate":
                        group = str(form.get("group") or manual.DEFAULT_GROUP)
                        r = manual.generate(
                            conn,
                            career.id,
                            [uid],
                            settings,
                            group,
                            active_only=True,
                            read_settings=fresh,
                        )
                        if r.skipped:
                            raise ManualError(r.skipped[0][1])
                        if r.pinned:
                            return t("msg.player.pinned_good", group=t(f"group.{group}"))
                        return t("msg.player.queued_as", group=t(f"group.{group}"))
                    case "new-face":
                        manual.new_face(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.new_face")
                    case "new-picture":
                        manual.new_picture(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.new_picture")
                    case "pin":
                        pin = str(form.get("pin") or "")
                        r = manual.set_pin(
                            conn,
                            career.id,
                            [uid],
                            pin or None,
                            settings,
                            active_only=True,
                            read_settings=fresh,
                        )
                        if r.skipped:
                            raise ManualError(r.skipped[0][1])
                        if r.queued:
                            return t("msg.player.pinned_queued", group=t(f"group.{pin}"))
                        if pin in ("a", "b", "c"):
                            return t("msg.player.pinned_good", group=t(f"group.{pin}"))
                        if pin == "never":
                            return t("msg.player.pinned_never")
                        return t("msg.player.pin_cleared")
                    case "remove":
                        removed = manual.remove_picture(
                            conn,
                            career.id,
                            career.key,
                            uid,
                            settings,
                            active_only=True,
                            read_settings=fresh,
                        )
                        return (
                            t("msg.player.removed", reload=t("msg.reload_hint"))
                            if removed
                            else t("msg.player.nothing_published")
                        )
                    case "retry":
                        manual.retry(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.retry")
                    case "restore":
                        try:
                            image_id = int(str(form.get("image_id") or ""))
                        except ValueError:
                            raise ManualError(t("msg.player.bad_picture")) from None
                        r = manual.restore_picture(
                            conn,
                            career.id,
                            career.key,
                            uid,
                            image_id,
                            settings,
                            active_only=True,
                            read_settings=fresh,
                        )
                        where = t(
                            "msg.reload_hint" if r.publish.active else "msg.player.other_career"
                        )
                        note = t("msg.player.still_never") if r.pinned_never else ""
                        return t("msg.player.restored", version=r.version, note=note, where=where)
                    case "pick":
                        try:
                            attempt = int(str(form.get("attempt") or ""))
                            index = int(str(form.get("index") or ""))
                            shown = int(str(form.get("version") or ""))
                        except ValueError:
                            raise ManualError(t("msg.player.bad_picture")) from None
                        picked = manual.pick_candidate(
                            conn,
                            career.id,
                            career.key,
                            uid,
                            attempt,
                            index,
                            settings,
                            active_only=True,
                            version=shown,
                            read_settings=fresh,
                        )
                        where = t(
                            "msg.reload_hint"
                            if picked.publish.active
                            else "msg.player.other_career"
                        )
                        return t("msg.player.picked", version=picked.version, where=where)
                    case "cancel":
                        done = manual.cancel(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.cancelled" if done else "msg.player.nothing_to_cancel")
                    case "flag":  # Send to Review (Phase 17m, D7)
                        manual.flag(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.flagged")
                    case "keep":
                        kept = manual.keep_picture(
                            conn, career.id, uid, settings, active_only=True, read_settings=fresh
                        )
                        return t("msg.player.kept" if kept else "msg.player.not_flagged")
                raise ManualError(f"unknown action {action!r}")
            finally:
                conn.close()

        def failed(exc: Exception) -> Response:
            """An unexpected error, for the script: logged, and worded like a page's problem."""
            logger.error("%s failed for player %s", action, uid, exc_info=exc)
            said = problem_line(f"{type(exc).__name__}: {exc}", t)
            return JSONResponse({"ok": False, "error": said}, status_code=500)

        try:
            message = await run_in_threadpool(run)
        except CareerChanged as exc:
            target = _safe_next(str(form.get("next") or ""), "/players")
            return answer(target, err=manual_error_text(exc, t))
        except ManualError as exc:
            target = _safe_next(str(form.get("next") or ""), back)
            return answer(target, err=manual_error_text(exc, t))
        except HTTPException as exc:
            target = _safe_next(str(form.get("next") or ""), back)
            return answer(target, err=str(exc.detail))
        except (PublishError, OSError) as exc:
            if action not in {"pick", "restore", "remove", "generate", "pin", "cancel"}:
                if wants_json:
                    return failed(exc)
                raise
            logger.error("publishing failed for player %s", uid, exc_info=exc)
            return answer(back, err=t("msg.player.publish_failed", error=problem_line(str(exc), t)))
        except Exception as exc:
            if wants_json:
                return failed(exc)
            raise
        wake()
        return answer(_safe_next(str(form.get("next") or ""), back), msg=message)

    return router
