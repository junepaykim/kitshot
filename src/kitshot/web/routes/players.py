"""Players routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from functools import partial
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.age import audience, table_name
from kitshot.core.classify import GROUP_RANK, Group
from kitshot.core.planner import REFERENCE_KINDS
from kitshot.core.records import AGENT_ROLES, HUMAN_MANAGER_JOB
from kitshot.core.settings_values import Settings
from kitshot.i18n import Translator
from kitshot.persistence import club_queries, photo_index, player_queries, player_queue
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manual, manual_common
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.pipeline.publish import PublishError
from kitshot.runtime.logging import logger
from kitshot.web import filters
from kitshot.web.actions import BULK_ACTIONS, run_bulk
from kitshot.web.dependencies import AppDependencies, form_career, need_career, translator_for
from kitshot.web.filters import PlayerPageFilter
from kitshot.web.forms import form_of
from kitshot.web.messages import (
    Problem,
    check_failure_text,
    manual_error_text,
    manual_summary,
    problem,
    problem_line,
    review_problem,
    why_chips,
    why_tracking,
)
from kitshot.web.presentation import Presentation, group_chip, uses_reference
from kitshot.web.queries import kits as kits_reads
from kitshot.web.queries import players as players_reads
from kitshot.web.responses import _redirect, _safe_next, back_to, wants_json


def _queue_offer(
    person: dict[str, Any], settings: Settings, managed: int | None
) -> tuple[str, str] | None:
    """Only offer initial/upgrade requests or promotion of an automatic job."""
    if manual_common._refusal(person) or person["locked_image_id"] is not None:
        return None
    target = person["group_name"] or manual.apply_group(person, settings, managed)
    if person["job_status"] == "queued":
        if not person["job_manual"] and person["pin"] != "never":
            return "queue-prioritize", target
        return None
    image = person["image_group"]
    if not image or GROUP_RANK[Group(target)] < GROUP_RANK[Group(image)]:
        return "queue-add", target
    return None


def _queue_state(person: dict[str, Any], t: Translator, settings: Settings) -> dict[str, Any]:
    """Return the committed row's display state, including the worker's actual job kind."""
    status = person["job_status"]
    if person["custom_override"]:
        state = ["badge tone-accent", t("custom.badge")]
    elif status == "queued":
        state = ["st q", t("status.queued", kind=t("kind." + person["job_display_kind"]))]
    elif status == "running":
        state = ["st run", t("status.drawing")]
    elif person["latest_job"] == "failed" and person["pin"] != "never":
        state = ["st bad", t("status.in_review"), "/review"]
    elif person["flagged"]:
        state = ["st bad", t("status.sent_to_review"), "/review"]
    elif person["image_id"]:
        state = ["st ok", t("status.published" if person["published_path"] else "status.drawn")]
    else:
        state = []
    pin = person["pin"]
    chips = why_chips(person, t, settings.display.hide_abilities)
    role = person["media_role"]
    if role in AGENT_ROLES:
        chips = [
            (t("players.agent_once") if chip == t("why." + role) else chip, full)
            for chip, full in chips
        ]
    return {
        "state": state,
        "group": str(group_chip(person["group_name"], t)) if person["group_name"] else "",
        "pin": t(
            "tag.pin", pin=t("group." + pin) if pin in ("a", "b", "c") else t("player.pin_never")
        )
        if pin
        else "",
        "tracked": t("tag.tracked") if person["tracked"] and not person["custom_override"] else "",
        "tracking": why_tracking(person, t),
        "why": chips,
    }


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    settings_now = deps.settings_now
    data_dir = deps.data_dir
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake

    @router.get("/players", response_class=HTMLResponse)
    def players(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        settings = settings_now(conn)
        hide = settings.display.hide_abilities
        filters_asked = PlayerPageFilter.from_query(request.query_params, hide_abilities=hide)
        ranks = (
            kits_reads.old_kit_ranks(conn, career.id, settings)
            if career and filters_asked.picture == "old_kit"
            else None
        )
        f, rows, total, pages = filters.one_page(
            lambda asked: (
                player_queries.players_page(
                    conn, career.id, asked, hide_abilities=hide, kit_ranks=ranks
                )
                if career
                else ([], 0)
            ),
            filters_asked,
            player_queries.PER_PAGE,
        )
        if career and rows:
            people = player_queue.queue_people(conn, career.id, [r["unique_id"] for r in rows])
            managed = club_queries.managed_club_id(conn, career.id)
            for row in rows:
                person = people.get(row["unique_id"])
                offer = _queue_offer(person, settings, managed) if person else None
                row["queue_action"] = offer[0] if offer else None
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
            everyone = player_queries.player_count(
                conn, career.id, replace(f, shown="everyone"), ranks
            )
        return page(
            request,
            "players.html",
            conn,
            career=career,
            settings=settings,
            f=f,
            rows=rows,
            total=total,
            pages=pages,
            club_name=club_name,
            leagues=filters.LEAGUES,
            origins=filters.ORIGINS,
            roles=filters.role_options(f.role),
            group_filters=filters.GROUP_FILTERS,
            picture_filters=filters.PICTURE_FILTERS,
            photo_filters=filters.PHOTO_FILTERS,
            photo_status=photo_index.status(conn),
            scopes=filters.SCOPES,
            shown_options=filters.SHOWN,
            everyone=everyone if everyone and everyone > total else None,
            sorts=list(player_queries.PLAIN_SORTS if hide else player_queries.SORTS),
        )

    @router.post("/players/action")
    async def players_action(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/players")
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
                career = form_career(conn, form.get("career_id"), t)
                settings = settings_now(conn)
                if action in BULK_ACTIONS:
                    _, message = run_bulk(conn, career.id, uids, settings, action, settings_now, t)
                    return message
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
        detail = players_reads.player_detail(conn, career.id, uid, data_dir, settings=settings)
        if detail is None:
            raise HTTPException(404, t("msg.player.none", uid=uid))
        for image in detail["images"]:
            error = image["cleanup_error"]
            if error and error.startswith("UnreconstructableAppearance:"):
                detail_text = error.partition(":")[2].strip()
                reason = {
                    "Matte": "player.history_kept_matte",
                    "Card": "player.history_kept_card",
                }.get(detail_text.partition(" ")[0], "player.history_kept_full")
                image["archive_problem"] = Problem(
                    id=f"archive-{image['id']}",
                    title=t(reason),
                    cause="",
                    todo="",
                    detail=detail_text,
                    more=t("problem.details"),
                )
            elif error and image["cleanup_action"] == "archive_version":
                image["archive_problem"] = problem(
                    f"archive-{image['id']}",
                    t("player.history_pending", date=image["cleanup_date"]),
                    error,
                    t,
                    log=False,
                )
        for job in detail["jobs"]:  # an error folded under what happened (Phase 12e)
            job["problem"] = review_problem(f"job-{job['id']}", job.get("error"), t)
        current = detail["current"]
        for c in current["check"].get("candidates", []) if current else []:
            c["why"] = [check_failure_text(f, t) for f in c.get("failures", [])]
        jobs = detail["jobs"]
        # Jobs stay folded unless one needs a look: waiting, running, or the latest failed.
        jobs_open = bool(jobs) and (
            jobs[0]["status"] == "failed" or any(j["status"] in ("queued", "running") for j in jobs)
        )
        p = detail["player"]
        back = request.query_params.get("back") or ""
        club_back = _safe_next(back, "") if back == "/club" or back.startswith("/club?") else ""
        group_for_redraw = p["group_name"] or (
            detail["current"]["group_name"] if detail["current"] else None
        )
        return page(
            request,
            "player.html",
            conn,
            career=career,
            d=detail,
            club_back=club_back,
            p=p,
            human_manager=p["present"] and p["is_staff"] and p["staff_job"] == HUMAN_MANAGER_JOB,
            settings=settings,
            age_table=table_name(p["group_name"], bool(p["at_my_club"]), **audience(p)),
            redraw_reference=uses_reference("redraw", p, settings, detail["current"]),
            group_for_redraw=group_for_redraw,
            photo_status=photo_index.status(conn),
            reference_kinds=REFERENCE_KINDS,
            groups=[g.value for g in Group],
            jobs_open=jobs_open,
        )

    @router.post("/players/{uid}/{action}")
    async def player_action(uid: int, action: str, request: Request) -> Response:
        form = await form_of(request)
        back = f"/players/{uid}"
        t = await run_in_threadpool(deps.translator, request)
        # The picture cards' quick actions (Phase 17f) post by script and show the answer in
        # place: JSON instead of a redirect with a message.
        is_json = wants_json(request)
        quick_state = None

        def answer(
            to: str, msg: str | None = None, err: str | None = None, *, status: int = 200
        ) -> Response:
            if not is_json:
                return _redirect(to, msg=msg, err=err)
            if err is not None:
                return JSONResponse({"ok": False, "error": err}, status_code=status)
            reply = {"ok": True, "message": msg}
            if quick_state is not None:
                reply["row"] = quick_state
            if action == "flag":  # the card's note: not "Queued" (Phase 17m)
                reply["note"] = t("gallery.sent")
            return JSONResponse(reply)

        def run() -> str:
            nonlocal quick_state
            conn = deps.connect()
            try:
                career = form_career(conn, form.get("career_id"), t)
                settings = settings_now(conn)
                if action in ("queue-add", "queue-prioritize"):

                    def offer(current: Settings) -> tuple[str, str] | None:
                        person = player_queue.queue_people(conn, career.id, [uid]).get(uid)
                        managed = club_queries.managed_club_id(conn, career.id)
                        return _queue_offer(person, current, managed) if person else None

                    initial = offer(settings)
                    if initial is None or initial[0] != action:
                        raise ManualError(t("queue.changed"))
                    checked = False

                    def recheck() -> Settings:
                        nonlocal checked
                        current = settings_now(conn)
                        # Publication may call this reader again after the transaction.
                        if not checked:
                            if offer(current) != initial:
                                raise ManualError(t("queue.changed"))
                            checked = True
                        return current

                    if action == "queue-prioritize":
                        if not manual.prioritize(
                            conn, career.id, uid, settings, active_only=True, read_settings=recheck
                        ):
                            raise ManualError(t("queue.changed"))
                    else:
                        result = manual.generate(
                            conn,
                            career.id,
                            [uid],
                            settings,
                            initial[1],
                            active_only=True,
                            read_settings=recheck,
                        )
                        if not result.queued:
                            raise ManualError(t("queue.changed"))
                    if is_json:
                        person = player_queue.queue_people(conn, career.id, [uid])[uid]
                        quick_state = _queue_state(person, t, settings_now(conn))
                    return t("queue.prioritized" if action == "queue-prioritize" else "queue.added")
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
            return answer(back_to(form, "/players"), err=manual_error_text(exc, t))
        except ManualError as exc:
            return answer(
                back_to(form, back),
                err=manual_error_text(exc, t),
                status=409 if exc.code == "archived_version" else 200,
            )
        except HTTPException as exc:
            return answer(back_to(form, back), err=str(exc.detail))
        except (PublishError, OSError) as exc:
            if action not in {
                "pick",
                "restore",
                "remove",
                "generate",
                "pin",
                "cancel",
                "queue-add",
                "queue-prioritize",
            }:
                if is_json:
                    return failed(exc)
                raise
            logger.error("publishing failed for player %s", uid, exc_info=exc)
            person_page = back_to(form, back)
            return answer(
                person_page
                if action in ("queue-add", "queue-prioritize")
                or person_page.startswith(f"{back}?back=")
                else back,
                err=t("msg.player.publish_failed", error=problem_line(str(exc), t)),
            )
        except Exception as exc:
            if is_json:
                return failed(exc)
            raise
        wake()
        return answer(back_to(form, back), msg=message)

    return router
