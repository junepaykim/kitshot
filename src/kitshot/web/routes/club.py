"""My Club workspace routes (`/club`) and per-player Apply/Unapply endpoints."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Callable
from contextlib import closing
from functools import partial
from typing import Any
from urllib.parse import unquote_plus, urlsplit

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData, QueryParams

from kitshot.core.card import GUNZO
from kitshot.core.job_records import Career
from kitshot.core.kit_values import KIT_ERROR_CODES, ClubKits, KitError, parse_kit
from kitshot.core.settings_values import MY_CLUB_TIER_CHOICES, Settings
from kitshot.datasource import custom_kits
from kitshot.i18n import Translator
from kitshot.persistence import club_queries, photo_index, publication
from kitshot.persistence.image_store import mark_pictures_changed
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import SettingsError, load_defaults
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.pipeline.publish import PublishError, publish_active
from kitshot.runtime.logging import logger
from kitshot.web import live, thumbnail_identity
from kitshot.web.actions import run_bulk
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.filters import ClubPageFilter
from kitshot.web.forms import form_of, parse_settings_changes
from kitshot.web.messages import (
    manual_error_text,
    manual_summary,
    problem_line,
    report_summary,
    sentence,
    settings_error_text,
)
from kitshot.web.presentation import Presentation
from kitshot.web.queries import kits as kits_reads
from kitshot.web.responses import _redirect, back_to, wants_json

CLUB_POLICY_KEYS = frozenset(
    {
        "cutoffs.my_club.first_team",
        "cutoffs.my_club.youth",
        "cutoffs.my_club.loans",
        "cutoffs.my_club.academy_alumni",
        "staff.enabled",
        "staff.include_human_manager",
        "outfits.seasonal",
        "facepacks.ignore_at_my_club",
    }
)
"""Settings keys editable inline on `/club`; all other posted keys are ignored."""

type _Reply = tuple[int, dict[str, Any]]

KIT_PARTS = (("home", False), ("gk", True))
"""The kit editor's field prefixes, and whether each is the goalkeeper's kit."""


class KitFormError(Exception):
    def __init__(self, part: str, error: KitError) -> None:
        super().__init__(str(error))
        self.part = part
        self.error = error


def _kit_part(form: FormData, prefix: str, goalkeeper: bool) -> dict[str, Any]:
    """One kit's fields as parse_kit reads them; an empty choice leaves a colour out."""

    def value(name: str) -> str:
        return str(form.get(f"{prefix}.{name}") or "").strip().lower()

    data: dict[str, Any] = {
        "shirt": [c for c in (value(f"shirt{n}") for n in (1, 2, 3)) if c],
        "pattern": value("pattern") or "plain",
    }
    for key in ("trim", "gloves" if goalkeeper else "shorts"):
        if value(key):
            data[key] = value(key)
    return data


def parse_kit_form(form: FormData) -> ClubKits:
    """The kit editor's home and goalkeeper kits, checked against the kit vocabulary."""
    kits = {}
    for prefix, goalkeeper in KIT_PARTS:
        try:
            kits[prefix] = parse_kit(
                f"{prefix} kit",
                _kit_part(form, prefix, goalkeeper),
                goalkeeper=goalkeeper,
                shorts_required=False,
            )
        except KitError as exc:
            raise KitFormError(prefix, exc) from exc
    return ClubKits(home=kits["home"], goalkeeper=kits["gk"])


def kit_error_text(exc: KitFormError, t: Translator) -> str:
    code = exc.error.code if exc.error.code in KIT_ERROR_CODES else "invalid"
    kit = t("club.kit_home" if exc.part == "home" else "club.kit_gk")
    return t("msg.club.kit_invalid", kit=kit, problem=t(f"club.kit_error.{code}"))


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


def _counts(
    conn: sqlite3.Connection, career_id: int, ranks: club_queries.KitRanks
) -> dict[str, Any]:
    return {
        "tab_counts": _tab_counts_json(club_queries.tab_counts(conn, career_id)),
        "summary_counts": _summary_json(club_queries.club_summary(conn, career_id, ranks)),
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
        kind = t(f"kind.{member['job_display_kind']}") if member.get("job_kind") else ""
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


def _secondary_actions(member: dict[str, Any]) -> list[str]:
    """Eligible secondary submitters, shared by the compact row and its editor."""
    if member["custom_portrait"]:
        return []
    actions = []
    if member["job_status"] != "running":
        actions.extend(("group-a", "group-b", "group-c"))
        if member["pin"]:
            actions.append("auto")
        if member["image_id"] and member["applied"]:
            actions.append("new-picture")
        if (member["applied"] or member["in_review"]) and member["pin"] != "never":
            actions.append("new-face")
    if member["image_id"] and not member["flagged"] and member["pin"] != "never":
        actions.append("flag")
    return actions


def _decorate_members(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    rows: list[dict[str, Any]],
    settings: Settings,
    t: Translator,
) -> None:
    renditions = thumbnail_identity.renditions(
        deps,
        conn,
        (row["image_id"] for row in rows if row["image_id"] and not row["custom_portrait"]),
        settings.picture.background,
        settings,
    )
    for row in rows:
        row["state"], row["state_label"] = _member_state(row, t)
        row["secondary_actions"] = _secondary_actions(row)
        row["rendition"] = renditions.get(row["image_id"])
        # Custom portraits use their own digest and endpoint.
        row["thumb_revision"] = hashlib.sha256(
            repr((row["custom_digest"], settings.picture.background)).encode()
        ).hexdigest()[:16]


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page

    def committed_career(conn: sqlite3.Connection, expected: Career) -> Career:
        conn.execute("BEGIN")
        current = load_career(conn)
        if current is None or current.id != expected.id:
            raise CareerChanged()
        return current

    def member_response(
        request: Request,
        conn: sqlite3.Connection,
        career: Career,
        member: dict[str, Any],
        ranks: club_queries.KitRanks,
        back: str,
        t: Translator,
    ) -> dict[str, Any]:
        # A settings save may have committed since the manual action read its settings.
        settings = settings_now(conn)
        url = urlsplit(back)
        filters = ClubPageFilter.from_query(
            QueryParams(url.query if url.path == "/club" else ""),
            hide_abilities=settings.display.hide_abilities,
        )
        uid = member["unique_id"]
        count, visible = club_queries.roster_membership(conn, career.id, filters, uid, ranks)
        counts = _counts(conn, career.id, ranks)
        _decorate_members(deps, conn, [member], settings, t)
        photo_status = photo_index.status(conn)
        context = {
            **presentation.texts(request, settings),
            "request": request,
            "career": career,
            "here": back,
            "f": filters,
            "r": member,
            "photos_known": photo_status is not None and photo_status.coverage_known,
            "summary": counts["summary_counts"],
        }
        render = presentation.templates.get_template
        return {
            "club_rev": live.club_revision(
                conn, career, custom_kits.custom_stamp(ctx.db_path.parent), settings.values
            ),
            "career_id": career.id,
            "applied": member["applied"],
            "state": member["state"],
            "group": member["group_name"],
            "pin": member["pin"],
            "published": bool(member["published_path"]),
            "job_status": member["job_status"],
            **counts,
            "row_html": render("_club_row.html").render(context) if visible else None,
            "row_count": count,
            "row_count_label": t("club.total", count=count),
            "old_kit_html": render("_club_old_kit.html").render(context),
        }

    @router.get("/club", response_class=HTMLResponse)
    def club(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        settings = settings_now(conn)
        hide = settings.display.hide_abilities
        f = ClubPageFilter.from_query(request.query_params, hide_abilities=hide)
        raw_actions = request.query_params.get("actions")
        expanded_uid = None
        if (
            raw_actions
            and raw_actions.isascii()
            and raw_actions.isdecimal()
            and len(raw_actions) <= 19
            and int(raw_actions) <= 2**63 - 1
        ):
            expanded_uid = int(raw_actions)
        query = request.url.query
        if raw_actions is not None:
            query = "&".join(
                part
                for part in query.split("&")
                if unquote_plus(part.partition("=")[0]) != "actions"
            )
        here = "/club" + ("?" + query if query else "")
        if raw_actions is not None and request.headers.getlist("accept") == ["application/json"]:
            # Read only the requested member under the current roster filters and career.
            member = None
            if career is not None and expanded_uid is not None:
                ranks = kits_reads.old_kit_ranks(conn, career.id, settings, my_club=True)
                _, visible = club_queries.roster_membership(conn, career.id, f, expanded_uid, ranks)
                if visible:
                    member = club_queries.club_member(conn, career.id, expanded_uid, ranks)
            html = None
            if member is not None and not member["custom_portrait"]:
                member["secondary_actions"] = _secondary_actions(member)
                html = presentation.templates.get_template("_club_row_actions.html").render(
                    **presentation.texts(request, settings),
                    request=request,
                    career=career,
                    here=here,
                    r=member,
                )
            return JSONResponse(
                {
                    "career_id": career.id if career else None,
                    "managed_club_id": club_queries.managed_club_id(conn, career.id)
                    if career
                    else None,
                    "uid": expanded_uid,
                    "html": html,
                },
                headers={"Cache-Control": "no-store", "Vary": "Accept"},
            )
        sorts = list(club_queries.PLAIN_SORTS if hide else club_queries.SORTS)
        photo_status = photo_index.status(conn)
        revision = live.club_revision(
            conn, career, custom_kits.custom_stamp(ctx.db_path.parent), settings.values
        )
        club_id = club_name = kit = tabs = summary = None
        rows = []
        if career is not None:
            managed = club_queries.managed_club(conn, career.id)
            club_id = managed[0] if managed else None
            club_name = (managed[1] if managed and managed[1] else None) or career.display_name
            kit = kits_reads.managed_club_kit(club_id, settings)
            tabs = club_queries.tab_counts(conn, career.id)
            ranks = kits_reads.old_kit_ranks(conn, career.id, settings, my_club=True)
            summary = club_queries.club_summary(conn, career.id, ranks)
            rows = club_queries.club_roster(conn, career.id, f, ranks)
            translator = translator_for(request, settings)
            _decorate_members(deps, conn, rows, settings, translator)
        if request.headers.getlist("accept") == ["application/json"]:
            headers = {"Cache-Control": "no-store", "Vary": "Accept"}
            if career is None:
                return JSONResponse({"career_id": None, "rev": revision}, headers=headers)
            context = {
                **presentation.texts(request, settings),
                "request": request,
                "career": career,
                "here": here,
                "f": f,
                "photos_known": photo_status is not None and photo_status.coverage_known,
                "summary": summary,
            }
            render = presentation.templates.get_template
            return JSONResponse(
                {
                    "career_id": career.id,
                    "managed_club_id": club_id,
                    "club_name": club_name,
                    "game_date": career.game_date.isoformat() if career.game_date else "",
                    "portrait_instance": deps.thumbnail_namespace,
                    "rev": revision,
                    "tab_counts": _tab_counts_json(tabs),
                    "summary_counts": _summary_json(summary),
                    "row_count_label": translator("club.total", count=len(rows)),
                    "rows": [render("_club_row.html").render(context, r=row) for row in rows],
                    "old_kit_html": render("_club_old_kit.html").render(context),
                    "policy": {key: settings.values[key] for key in CLUB_POLICY_KEYS},
                    "hide_abilities": hide,
                    "sorts": {key: translator(f"club.sort.{key}") for key in sorts},
                    "sort": f.sort,
                },
                headers=headers,
            )
        response = page(
            request,
            "club.html",
            conn,
            career=career,
            settings=settings,
            club_rev=revision,
            portrait_instance=deps.thumbnail_namespace,
            club_refresh=here,
            values=settings.values,
            f=f,
            club_name=club_name,
            managed_club_id=club_id,
            kit=kit,
            kit_editor=kits_reads.kit_editor(),
            tabs=tabs,
            summary=summary,
            rows=rows,
            expanded_uid=expanded_uid,
            here=here,
            tab_order=club_queries.TABS,
            origin_filters=club_queries.ORIGIN_FILTERS,
            sorts=sorts,
            tier_choices=MY_CLUB_TIER_CHOICES,
            photo_status=photo_status,
        )
        response.headers.add_vary_header("Accept")
        return response

    async def _answer(
        request: Request,
        form: FormData,
        operation: Callable[[sqlite3.Connection, Career, Translator, str | None], _Reply],
    ) -> Response:
        back = back_to(form, "/club")
        is_json = wants_json(request)

        def run() -> _Reply:
            # Manual actions and policy saves acquire their own locks and transactions.
            with closing(deps.connect()) as conn:
                t = deps.translator(request, conn)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    return operation(conn, career, t, back if is_json else None)
                except CareerChanged as exc:
                    return 409, {"ok": False, "error": manual_error_text(exc, t)}
                except ManualError as exc:
                    return 400, {"ok": False, "error": manual_error_text(exc, t)}
                except HTTPException as exc:
                    return exc.status_code, {"ok": False, "error": str(exc.detail)}
                except (PublishError, OSError) as exc:
                    logger.exception("publishing failed for %s", request.url.path)
                    return 500, {
                        "ok": False,
                        "error": t("msg.player.publish_failed", error=problem_line(str(exc), t)),
                    }

        status_code, payload = await run_in_threadpool(run)
        # Policy can commit before publication fails, or succeed without a change.
        if payload.get("changed", payload["ok"]):
            deps.wake()
        if is_json:
            return JSONResponse(payload, status_code=status_code)
        if payload["ok"]:
            return _redirect(back, msg=payload["message"])
        return _redirect(back, err=payload["error"])

    @router.post("/club/player/{uid}/toggle")
    async def club_toggle(uid: int, request: Request) -> Response:
        form = await form_of(request)
        mode = str(form.get("mode") or "").strip().lower()
        group = str(form.get("group") or "").strip().lower() or None

        def toggle(
            conn: sqlite3.Connection, career: Career, t: Translator, back: str | None
        ) -> _Reply:
            r = _edit_pins(
                mode, conn, career.id, [uid], settings_now(conn), group, partial(settings_now, conn)
            )
            if r.skipped:
                raise ManualError(r.skipped[0][1])
            career = committed_career(conn, career)
            ranks = kits_reads.old_kit_ranks(conn, career.id, settings_now(conn), my_club=True)
            member = club_queries.club_member(conn, career.id, uid, ranks)
            if mode == "apply":
                eff_group = (member["group_name"] if member else None) or group or "b"
                key = "msg.club.applied_queued" if r.queued else "msg.club.applied_ready"
                message = t(key, group=t(f"group.{eff_group}"))
            else:
                message = t("msg.club.unapplied" if mode == "unapply" else "msg.club.auto_reset")
            payload = {"ok": True, "message": message}
            if back is not None and member is not None:
                payload.update(member_response(request, conn, career, member, ranks, back, t))
            return 200, payload

        return await _answer(request, form, toggle)

    @router.post("/club/action")
    async def club_action(request: Request) -> Response:
        form = await form_of(request)
        action = str(form.get("action") or "").strip().lower()
        group = str(form.get("group") or "").strip().lower() or None

        def edit(
            conn: sqlite3.Connection, career: Career, t: Translator, back: str | None
        ) -> _Reply:
            settings = settings_now(conn)
            fresh = partial(settings_now, conn)
            ranks = kits_reads.old_kit_ranks(conn, career.id, settings, my_club=True)
            if action == "redraw-old-kit":
                uids = club_queries.old_kit_uids(conn, career.id, ranks)
                if uids:
                    r = manual.new_pictures(
                        conn, career.id, uids, settings, active_only=True, read_settings=fresh
                    )
                    message = t("msg.club.redraw_old_kit", summary=manual_summary(r, t))
                else:
                    message = t("msg.club.no_old_kit")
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
                elif action in ("new-picture", "new-face"):
                    r, message = run_bulk(conn, career.id, uids, settings, action, settings_now, t)
                elif action == "flag" and len(uids) == 1:
                    manual.flag(
                        conn, career.id, uids[0], settings, active_only=True, read_settings=fresh
                    )
                    r = None
                    message = t("msg.player.flagged")
                else:
                    raise ManualError(f"unknown action {action!r}")

                if back is not None and len(uids) == 1:
                    career = committed_career(conn, career)
                    ranks = kits_reads.old_kit_ranks(
                        conn, career.id, settings_now(conn), my_club=True
                    )
                    if r is not None and r.skipped:
                        raise ManualError(r.skipped[0][1])
                    member = club_queries.club_member(conn, career.id, uids[0], ranks)
                    if member is not None:
                        return 200, {
                            "ok": True,
                            "message": message,
                            **member_response(request, conn, career, member, ranks, back, t),
                        }

            if not conn.in_transaction:
                career = committed_career(conn, career)
                ranks = kits_reads.old_kit_ranks(conn, career.id, settings_now(conn), my_club=True)
            return 200, {"ok": True, "message": message, **_counts(conn, career.id, ranks)}

        return await _answer(request, form, edit)

    @router.post("/club/policy")
    async def club_policy(request: Request) -> Response:
        form = await form_of(request)

        def save(
            conn: sqlite3.Connection, career: Career, t: Translator, _back: str | None
        ) -> _Reply:
            defaults = load_defaults(ctx.defaults_path)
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
                return 400, {"ok": False, "errors": errors, "error": t("msg.settings.check_field")}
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
            except (OSError, PublishError) as exc:
                logger.exception("publishing failed after club policy change")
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
                message = t("msg.club.policy_saved", summary=sentence(rep) if rep else "").strip()
            else:
                message = t("msg.settings.nothing")
            career = committed_career(conn, career)
            return 200, {
                "ok": True,
                "changed": outcome.changed,
                "reload": outcome.changed,
                "message": message,
                **_counts(
                    conn,
                    career.id,
                    kits_reads.old_kit_ranks(conn, career.id, settings_now(conn), my_club=True),
                ),
            }

        return await _answer(request, form, save)

    @router.post("/club/kit")
    async def club_kit(request: Request) -> Response:
        """Save or reset the managed club's kit (data/custom-kits.json). Nothing is queued:
        portraits in another design show under Old kit until the user redraws them."""
        form = await form_of(request)
        action = str(form.get("action") or "save").strip().lower()

        def edit(
            conn: sqlite3.Connection, career: Career, t: Translator, _back: str | None
        ) -> _Reply:
            managed = club_queries.managed_club(conn, career.id)
            if managed is None:
                return 400, {"ok": False, "error": t("msg.club.kit_no_club")}
            club_id = managed[0]
            settings = settings_now(conn)
            data_dir = settings.paths.data_dir
            try:
                if action == "reset":
                    changed = custom_kits.remove_custom_kit(data_dir, club_id)
                    message = t("msg.club.kit_reset" if changed else "msg.club.kit_unchanged")
                elif action == "save":
                    try:
                        kits = parse_kit_form(form)
                    except KitFormError as exc:
                        return 400, {"ok": False, "error": kit_error_text(exc, t)}
                    changed = custom_kits.save_custom_kit(data_dir, club_id, kits)
                    message = t("msg.club.kit_saved" if changed else "msg.club.kit_unchanged")
                else:
                    raise ManualError(f"unknown action {action!r}")
            except (OSError, KitError) as exc:
                logger.exception("saving My Club's kit failed")
                return 500, {
                    "ok": False,
                    "error": t("msg.club.kit_not_saved", error=problem_line(str(exc), t)),
                }
            if changed:
                if settings.picture.background == GUNZO:
                    mark_pictures_changed(conn, career.id)
                logger.info("My Club kit for club %s: %s", club_id, action)
            career = committed_career(conn, career)
            return 200, {
                "ok": True,
                "changed": False,  # nothing is queued, so the worker need not wake
                "reload": changed,
                "message": message,
                "kit": kits_reads.managed_club_kit(club_id, settings),
                **_counts(
                    conn,
                    career.id,
                    kits_reads.old_kit_ranks(conn, career.id, settings, my_club=True),
                ),
            }

        return await _answer(request, form, edit)

    return router
