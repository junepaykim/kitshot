"""My Club workspace routes (`/club`) and per-player Apply/Unapply endpoints."""

from __future__ import annotations

import sqlite3
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import QueryParams

from kitshot.core.job_records import Career
from kitshot.core.settings_values import MY_CLUB_TIER_CHOICES, Settings
from kitshot.i18n import Translator
from kitshot.persistence import club_queries, photo_index, publication
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import SettingsError, load_defaults
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.pipeline.publish import PublishError, publish_active
from kitshot.runtime.logging import logger
from kitshot.web import queries
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import form_of, parse_settings_changes
from kitshot.web.messages import (
    manual_error_text,
    manual_summary,
    problem_line,
    report_summary,
    settings_error_text,
)
from kitshot.web.presentation import Presentation
from kitshot.web.queries import ClubPageFilter
from kitshot.web.responses import _redirect, _safe_next

CLUB_POLICY_KEYS = frozenset(
    {
        "cutoffs.my_club.first_team",
        "cutoffs.my_club.youth",
        "cutoffs.my_club.loans",
        "cutoffs.my_club.academy_alumni",
        "staff.enabled",
        "staff.include_human_manager",
        "facepacks.ignore_at_my_club",
    }
)
"""Settings keys editable inline on `/club`; all other posted keys are ignored."""


def _tab_counts_json(counts: dict[str, club_queries.TabCount]) -> dict[str, dict[str, int]]:
    return {tab: {"applied": tc.applied, "total": tc.total} for tab, tc in counts.items()}


def _summary_json(summary: club_queries.ClubSummary) -> dict[str, int]:
    return {
        "applied": summary.applied,
        "queued": summary.queued,
        "unapplied": summary.unapplied,
        "review": summary.review,
        "old_kit": summary.old_kit,
        "total": summary.total,
    }


def _edit_pins(
    mode: str,
    conn: sqlite3.Connection,
    career_id: int,
    uids: list[int],
    settings: Settings,
    group: str | None,
    fresh: manual.SettingsReader,
) -> manual.ActionResult:
    if mode == "apply":
        return manual.apply_players(
            conn, career_id, uids, settings, group, active_only=True, read_settings=fresh
        )
    if mode == "unapply":
        return manual.unapply_players(
            conn, career_id, uids, settings, active_only=True, read_settings=fresh
        )
    if mode == "auto":
        return manual.set_pin(
            conn, career_id, uids, None, settings, active_only=True, read_settings=fresh
        )
    raise ManualError(f"unknown mode {mode!r}")


def _member_state(member: dict[str, Any], t: Translator) -> tuple[str, str]:
    """Machine state code and localized label for a club member row."""
    if member["custom_portrait"]:
        return "custom", t("custom.badge")
    if member["job_status"] == "running":
        return "drawing", t("status.drawing")
    if member["job_status"] == "queued":
        kind = t(f"kind.{member['job_kind']}") if member.get("job_kind") else ""
        return "queued", t("status.queued", kind=kind)
    if member["in_review"]:
        if member.get("flagged"):
            return "flagged", t("status.sent_to_review")
        return "in_review", t("status.in_review")
    if member["pin"] == "never":
        return "unapplied", t("club.state_unapplied")
    if member["applied"]:
        if member["published_path"]:
            return "published", t("status.published")
        if member["image_id"]:
            return "drawn", t("status.drawn")
        return "no_picture", t("club.state_no_picture")
    if member["photo_protected"]:
        return "photo_protected", t("club.state_photo_protected")
    if member["manual_only"]:
        return "manual_only", t("club.state_manual_only")
    return "no_picture", t("club.state_no_picture")


def _override_info(member: dict[str, Any], t: Translator) -> tuple[str, str]:
    pin = member["pin"]
    if pin in ("a", "b", "c"):
        return "manual", t("club.override_manual")
    if pin == "never":
        return "unapplied", t("club.override_unapplied")
    return "auto", t("club.override_auto")


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake

    def member_response(
        request: Request,
        conn: sqlite3.Connection,
        career: Career,
        settings: Settings,
        member: dict[str, Any],
        back: str,
        t: Translator,
    ) -> dict[str, Any]:
        url = urlsplit(back)
        filters = ClubPageFilter.from_query(
            QueryParams(url.query if url.path == "/club" else ""),
            hide_abilities=settings.display.hide_abilities,
        )
        uid = member["unique_id"]
        count, visible = club_queries.roster_membership(conn, career.id, filters, uid)
        summary = club_queries.club_summary(conn, career.id)
        state, state_label = _member_state(member, t)
        member.update(state=state, state_label=state_label)
        photo_status = photo_index.status(conn)
        context = {
            **presentation.texts(request, settings),
            "request": request,
            "career": career,
            "here": back,
            "f": filters,
            "r": member,
            "photos_known": photo_status is not None and photo_status.coverage_known,
            "summary": summary,
        }
        render = presentation.templates.get_template
        override, override_label = _override_info(member, t)
        group = member["group_name"]
        return {
            "applied": member["applied"],
            "state": state,
            "state_label": state_label,
            "group": group,
            "group_label": t(f"group.{group}") if group else None,
            "pin": member["pin"],
            "override": override,
            "override_label": override_label,
            "published": bool(member["published_path"]),
            "job_status": member["job_status"],
            "tab_counts": _tab_counts_json(club_queries.tab_counts(conn, career.id)),
            "summary_counts": _summary_json(summary),
            "row_html": render("_club_row.html").render(context) if visible else None,
            "row_count": count,
            "row_count_label": t("club.total", count=count),
            "old_kit_html": render("_club_old_kit.html").render(context),
        }

    @router.get("/club", response_class=HTMLResponse)
    def club(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        career = load_career(conn)
        settings = settings_now(conn)
        hide = settings.display.hide_abilities
        f = ClubPageFilter.from_query(request.query_params, hide_abilities=hide)
        sorts = list(club_queries.PLAIN_SORTS if hide else club_queries.SORTS)
        photo_status = photo_index.status(conn)
        if career is None:
            return page(
                request,
                "club.html",
                conn,
                career=None,
                settings=settings,
                values=settings.values,
                f=f,
                club_name=None,
                kit=None,
                tabs=None,
                summary=None,
                rows=[],
                tab_order=club_queries.TABS,
                origin_filters=club_queries.ORIGIN_FILTERS,
                sorts=sorts,
                tier_choices=MY_CLUB_TIER_CHOICES,
                photo_status=photo_status,
            )
        managed = club_queries.managed_club(conn, career.id)
        club_id = managed[0] if managed else None
        club_name = (managed[1] if managed and managed[1] else None) or career.display_name
        kit = queries.managed_club_kit(club_id, settings)
        tabs = club_queries.tab_counts(conn, career.id)
        summary = club_queries.club_summary(conn, career.id)
        rows = club_queries.club_roster(conn, career.id, f)
        translator = translator_for(request, settings)
        for row in rows:
            row["state"], row["state_label"] = _member_state(row, translator)
        return page(
            request,
            "club.html",
            conn,
            career=career,
            settings=settings,
            values=settings.values,
            f=f,
            club_name=club_name,
            kit=kit,
            tabs=tabs,
            summary=summary,
            rows=rows,
            tab_order=club_queries.TABS,
            origin_filters=club_queries.ORIGIN_FILTERS,
            sorts=sorts,
            tier_choices=MY_CLUB_TIER_CHOICES,
            photo_status=photo_status,
        )

    @router.post("/club/player/{uid}/toggle")
    async def club_toggle(uid: int, request: Request) -> Response:
        form = await form_of(request)
        back = _safe_next(str(form.get("next") or ""), "/club")
        wants_json = "application/json" in request.headers.get("accept", "")
        mode = str(form.get("mode") or "").strip().lower()
        group = str(form.get("group") or "").strip().lower() or None

        def run() -> tuple[int, dict[str, Any]]:
            conn = deps.connect()
            try:
                t = deps.translator(request, conn)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    settings = settings_now(conn)
                    fresh = partial(settings_now, conn)
                    r = _edit_pins(mode, conn, career.id, [uid], settings, group, fresh)
                    if r.skipped:
                        raise ManualError(r.skipped[0][1])

                    member = club_queries.club_member(conn, career.id, uid)
                    eff_group = (member["group_name"] if member else None) or group or "b"
                    if mode == "apply":
                        msg_key = (
                            "msg.club.applied_queued" if r.queued else "msg.club.applied_ready"
                        )
                        message = t(msg_key, group=t(f"group.{eff_group}"))
                    elif mode == "unapply":
                        message = t("msg.club.unapplied")
                    else:
                        message = t("msg.club.auto_reset")

                    payload = {"ok": True, "message": message}
                    if wants_json and member is not None:
                        payload.update(
                            member_response(request, conn, career, settings, member, back, t)
                        )
                    return 200, payload
                except CareerChanged as exc:
                    return 409, {"ok": False, "error": manual_error_text(exc, t)}
                except ManualError as exc:
                    return 400, {"ok": False, "error": manual_error_text(exc, t)}
                except HTTPException as exc:
                    return exc.status_code, {"ok": False, "error": str(exc.detail)}
                except (PublishError, OSError) as exc:
                    logger.error("publishing failed after club toggle for %s", uid, exc_info=exc)
                    return 500, {
                        "ok": False,
                        "error": t("msg.player.publish_failed", error=problem_line(str(exc), t)),
                    }
            finally:
                conn.close()

        status_code, payload = await run_in_threadpool(run)
        if payload.get("ok"):
            wake()
        if wants_json:
            return JSONResponse(payload, status_code=status_code)
        if payload.get("ok"):
            return _redirect(back, msg=payload["message"])
        return _redirect(back, err=payload["error"])

    @router.post("/club/action")
    async def club_action(request: Request) -> Response:
        form = await form_of(request)
        back = _safe_next(str(form.get("next") or ""), "/club")
        wants_json = "application/json" in request.headers.get("accept", "")
        action = str(form.get("action") or "").strip().lower()
        group = str(form.get("group") or "").strip().lower() or None

        def run() -> tuple[int, dict[str, Any]]:
            conn = deps.connect()
            try:
                t = deps.translator(request, conn)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    settings = settings_now(conn)
                    fresh = partial(settings_now, conn)
                    if action == "redraw-old-kit":
                        uids = club_queries.old_kit_uids(conn, career.id)
                        if not uids:
                            counts = club_queries.tab_counts(conn, career.id)
                            summary = club_queries.club_summary(conn, career.id)
                            return 200, {
                                "ok": True,
                                "message": t("msg.club.no_old_kit"),
                                "tab_counts": _tab_counts_json(counts),
                                "summary_counts": _summary_json(summary),
                            }
                        r = manual.new_pictures(
                            conn, career.id, uids, settings, active_only=True, read_settings=fresh
                        )
                        message = t("msg.club.redraw_old_kit", summary=manual_summary(r, t))
                    else:
                        try:
                            uids = [int(x) for x in form.getlist("uid")]
                        except ValueError:
                            return 400, {"ok": False, "error": t("msg.player.bad_id")}
                        if not uids:
                            return 400, {"ok": False, "error": t("msg.player.tick_first")}

                        if action in ("apply", "unapply", "auto"):
                            r = _edit_pins(action, conn, career.id, uids, settings, group, fresh)
                            if action == "apply":
                                message = t("msg.club.bulk_apply", summary=manual_summary(r, t))
                            elif action == "auto":
                                message = t("msg.club.bulk_auto", count=len(r.pinned))
                            elif r.skipped:
                                message = t(
                                    "msg.club.bulk_unapply_partial",
                                    count=len(r.pinned),
                                    summary=manual_summary(r, t),
                                )
                            else:
                                message = t("msg.club.bulk_unapply", count=len(r.pinned))
                        elif action == "new-picture":
                            r = manual.new_pictures(
                                conn,
                                career.id,
                                uids,
                                settings,
                                active_only=True,
                                read_settings=fresh,
                            )
                            message = t("msg.bulk.new_picture", summary=manual_summary(r, t))
                        elif action == "new-face":
                            r = manual.new_faces(
                                conn,
                                career.id,
                                uids,
                                settings,
                                active_only=True,
                                read_settings=fresh,
                            )
                            message = t("msg.bulk.new_face", summary=manual_summary(r, t))
                        elif action == "flag" and len(uids) == 1:
                            manual.flag(
                                conn,
                                career.id,
                                uids[0],
                                settings,
                                active_only=True,
                                read_settings=fresh,
                            )
                            message = t("msg.player.flagged")
                        else:
                            raise ManualError(f"unknown action {action!r}")

                        if wants_json and len(uids) == 1:
                            if action != "flag" and r.skipped:
                                raise ManualError(r.skipped[0][1])
                            member = club_queries.club_member(conn, career.id, uids[0])
                            if member is not None:
                                return 200, {
                                    "ok": True,
                                    "message": message,
                                    **member_response(
                                        request, conn, career, settings, member, back, t
                                    ),
                                }

                    counts = club_queries.tab_counts(conn, career.id)
                    summary = club_queries.club_summary(conn, career.id)
                    return 200, {
                        "ok": True,
                        "message": message,
                        "tab_counts": _tab_counts_json(counts),
                        "summary_counts": _summary_json(summary),
                    }
                except CareerChanged as exc:
                    return 409, {"ok": False, "error": manual_error_text(exc, t)}
                except ManualError as exc:
                    return 400, {"ok": False, "error": manual_error_text(exc, t)}
                except HTTPException as exc:
                    return exc.status_code, {"ok": False, "error": str(exc.detail)}
                except (PublishError, OSError) as exc:
                    logger.error("publishing failed after club bulk %s", action, exc_info=exc)
                    return 500, {
                        "ok": False,
                        "error": t("msg.player.publish_failed", error=problem_line(str(exc), t)),
                    }
            finally:
                conn.close()

        status_code, payload = await run_in_threadpool(run)
        if payload.get("ok"):
            wake()
        if wants_json:
            return JSONResponse(payload, status_code=status_code)
        if payload.get("ok"):
            return _redirect(back, msg=payload["message"])
        return _redirect(back, err=payload["error"])

    @router.post("/club/policy")
    async def club_policy(request: Request) -> Response:
        form = await form_of(request)
        back = _safe_next(str(form.get("next") or ""), "/club")
        wants_json = "application/json" in request.headers.get("accept", "")

        def run() -> tuple[int, dict[str, Any]]:
            conn = deps.connect()
            try:
                defaults = load_defaults(ctx.defaults_path)
                t = deps.translator(request, conn)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                except CareerChanged as exc:
                    return 409, {"ok": False, "error": manual_error_text(exc, t)}
                except HTTPException as exc:
                    return exc.status_code, {"ok": False, "error": str(exc.detail)}

                parsed, parsed_errors = parse_settings_changes(form, defaults, t)
                # A native form submits its whole tab. Only controls changed since that tab
                # opened should overwrite settings saved elsewhere in the meantime.
                values = {
                    k: v
                    for k, v in parsed.items()
                    if k in CLUB_POLICY_KEYS and form.get(f"original.{k}") != form.get(k)
                }
                errors = {k: v for k, v in parsed_errors.items() if k in CLUB_POLICY_KEYS}
                if errors:
                    return 400, {
                        "ok": False,
                        "errors": errors,
                        "error": t("msg.settings.check_field"),
                    }
                try:
                    outcome = settings_history.save(
                        conn,
                        values,
                        defaults_path=ctx.defaults_path,
                        convert=True,
                        expected_career_id=career.id,
                    )
                    if (
                        outcome.changed
                        and outcome.settings.paths.fm_user_dir is not None
                        and publication.pending(conn)
                    ):
                        publish_active(
                            conn, outcome.settings, read_settings=partial(settings_now, conn)
                        )
                except CareerChanged as exc:
                    return 409, {"ok": False, "error": manual_error_text(exc, t)}
                except (OSError, PublishError) as exc:
                    logger.error("publishing failed after club policy change", exc_info=exc)
                    deps.wake_publication()
                    return 500, {
                        "ok": False,
                        "changed": True,
                        "error": t("msg.player.publish_failed", error=problem_line(str(exc), t)),
                    }
                except SettingsError as exc:
                    said = settings_error_text(str(exc), t)
                    return 400, {"ok": False, "error": t("msg.settings.not_saved", error=said)}

                if outcome.changed:
                    rep = report_summary(outcome.report, t) if outcome.report is not None else ""
                    summary_line = f"{rep[:1].upper()}{rep[1:]}." if rep else ""
                    message = t("msg.club.policy_saved", summary=summary_line).strip()
                else:
                    message = t("msg.settings.nothing")
                return 200, {
                    "ok": True,
                    "changed": outcome.changed,
                    "reload": outcome.changed,
                    "message": message,
                    "tab_counts": _tab_counts_json(club_queries.tab_counts(conn, career.id)),
                    "summary_counts": _summary_json(club_queries.club_summary(conn, career.id)),
                }
            finally:
                conn.close()

        status_code, payload = await run_in_threadpool(run)
        if payload.get("changed"):
            wake()
        if wants_json:
            return JSONResponse(payload, status_code=status_code)
        if payload.get("ok"):
            return _redirect(back, msg=payload["message"])
        return _redirect(back, err=payload["error"])

    return router
