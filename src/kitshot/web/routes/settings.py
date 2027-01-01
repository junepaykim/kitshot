"""Settings routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import contextmanager
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.persistence import db
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import SettingsError, load_defaults
from kitshot.pipeline import settings_history
from kitshot.pipeline.settings_history import Outcome
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import (
    TABS,
    blamed_keys,
    form_of,
    parse_settings_changes,
    parse_settings_form,
    tab_anchors,
)
from kitshot.web.live import selection_revision
from kitshot.web.messages import settings_error_text
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to
from kitshot.web.routes import cutout
from kitshot.web.routes import hardware as hardware_routes
from kitshot.web.routes.storage import held_page, held_scope
from kitshot.web.settings_feedback import save_response_data
from kitshot.web.settings_panels import advanced_context, basic_context
from kitshot.web.settings_view import (
    SaveResponseView,
    history_context,
    history_revision,
    outcome_message,
    posted_preset,
    posted_shifts,
    reloads,
    remember_level,
    remembered_level,
)

BASIC = "/settings/basic"
ADVANCED = "/settings/advanced"


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake

    def locked_run(run: Callable[[], Response]) -> Response:
        with guide.model_lock(deps):
            return run()

    def wake_after_settings(outcome: Outcome) -> None:
        keys = {key for entry in outcome.entries for key in entry.after}
        if keys - {"picture.background", "style.palette_mode", "style.face_realism"}:
            wake()
        if settings_history.changes_publication(keys):
            deps.wake_publication()

    # Each change is saved as it is made (the page's script posts to /settings/save) and can
    # be undone; settings_history.py keeps the history. Without the script, the page's Save
    # button posts the whole form.

    def basic_page(
        request: Request,
        conn: sqlite3.Connection,
        changes: dict[str, Any] | None = None,
        *,
        errors: dict[str, str] | None = None,
    ) -> Response:
        if request.method == "GET" and not conn.in_transaction:
            guide.preselect_model(deps)
        defaults = load_defaults(ctx.defaults_path)
        current = settings_now(conn)
        deps.card.start()
        card = deps.card.known()
        career = load_career(conn)
        t = deps.translator(request, conn)
        data = basic_context(
            deps,
            conn,
            current,
            defaults,
            career,
            t,
            card,
            changes,
            errors,
            folder=request.query_params.get("folder"),
            err=request.query_params.get("err"),
        )
        return page(request, "settings_basic.html", conn, **data)

    def panel_data(
        request: Request,
        conn: sqlite3.Connection,
        panel: str | None,
        defaults: dict[str, Any],
        values: dict[str, Any] | None = None,
        errors: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        current = settings_now(conn)
        t = deps.translator(request, conn)
        career = load_career(conn)
        return advanced_context(
            deps,
            conn,
            current,
            defaults,
            career,
            t,
            panel,
            values,
            errors,
            folder=request.query_params.get("folder"),
            held_page=held_page(request.query_params.get("held_page")),
            held_scope=held_scope(request.query_params.get("held_scope")),
            holds_open="held_page" in request.query_params,
        )

    def settings_page(
        request: Request,
        conn: sqlite3.Connection,
        values: dict[str, Any] | None = None,
        *,
        errors: dict[str, str] | None = None,
        error: str | None = None,
    ) -> Response:
        # Ordinary links and validation responses keep every form available without scripts.
        panel = (
            "cutoffs"
            if request.method == "GET" and request.query_params.get("panels") == "1"
            else None
        )
        if not conn.in_transaction:
            if request.method == "GET":
                guide.preselect_model(deps)
            conn.execute("BEGIN")
        defaults = load_defaults(ctx.defaults_path)
        data = panel_data(request, conn, panel, defaults, values, errors)
        return page(
            request,
            "settings.html",
            conn,
            **data,
            tab_anchors=tab_anchors(),
            error=error,
            **history_context(conn, defaults, deps.translator(request, conn)),
        )

    # Keep the flat settings router in its original registration order.
    cutout.register_routes(router, deps, presentation)

    @router.get("/settings/advanced/panels/{panel}", response_class=HTMLResponse)
    def settings_panel(request: Request, panel: str, conn: sqlite3.Connection = Conn) -> Response:
        if panel not in TABS:
            raise HTTPException(status_code=404)
        guide.preselect_model(deps)
        conn.execute("BEGIN")
        data = panel_data(request, conn, panel, load_defaults(ctx.defaults_path))
        career = data["career"]
        response = presentation.fragment(
            request, "_settings_panels.html", conn, **data, path=ADVANCED
        )
        response.headers["Cache-Control"] = "no-store"
        response.headers["X-Settings-Career"] = str(career.id) if career else ""
        response.headers["X-Settings-Revision"] = data.get("selection_rev") or selection_revision(
            conn, career.id if career else None
        )
        response.headers["X-Settings-History"] = data["history_rev"]
        response.headers["X-Settings-Changed"] = "1" if data["changed_any"] else "0"
        return response

    @router.get("/settings", response_class=HTMLResponse)
    def settings_get(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        """The level shown last, Basic at first."""
        if remembered_level(deps.data_dir) == "advanced":
            return settings_page(request, conn)
        return basic_page(request, conn)

    @router.get("/settings/basic", response_class=HTMLResponse)
    def settings_basic(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        remember_level(deps.data_dir, "basic")
        return basic_page(request, conn)

    @router.get("/settings/advanced", response_class=HTMLResponse)
    def settings_advanced(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        remember_level(deps.data_dir, "advanced")
        return settings_page(request, conn)

    hardware_routes.register_routes(router, deps, presentation)

    @router.post("/settings", response_class=HTMLResponse)
    async def settings_post(request: Request) -> Response:
        """The whole form (Save, without the page's script), Reset, Undo and Redo."""
        form = await form_of(request)
        action = form.get("action")
        back = back_to(form, ADVANCED)

        def run() -> Response:
            conn = deps.connect()
            try:
                defaults = load_defaults(ctx.defaults_path)
                t = deps.translator(request, conn)
                values: dict[str, Any] = {}
                try:
                    match action:
                        case "apply":
                            values, errors = parse_settings_form(form, defaults, t)
                            if errors:
                                return settings_page(request, conn, values, errors=errors)
                            verb = "saved"
                            outcome = settings_history.save(
                                conn, values, defaults_path=ctx.defaults_path, convert=True
                            )
                        case "apply-some":
                            # A Basic page or Advanced tab without its script posts its own fields.
                            values, errors = parse_settings_changes(form, defaults, t)
                            chosen, labels, bad = posted_preset(form, defaults)
                            if errors:
                                if back == BASIC or (
                                    back == "/settings"
                                    and remembered_level(deps.data_dir) == "basic"
                                ):
                                    return basic_page(request, conn, values, errors=errors)
                                return settings_page(request, conn, values, errors=errors)
                            if bad:
                                return _redirect(back, err=t("msg.settings.check_field"))
                            verb = "saved"
                            outcome = settings_history.save(
                                conn,
                                chosen | values,
                                label=labels[0] if labels and not values else "edit",
                                preset_keys=chosen.keys() - values.keys(),
                                quality_preset=form.get("preset.quality")
                                if "groups.a.detail_size" in chosen
                                else None,
                                defaults_path=ctx.defaults_path,
                                convert=True,
                            )
                        case "defaults":
                            verb = "saved"
                            outcome = settings_history.save_defaults(
                                conn, defaults_path=ctx.defaults_path
                            )
                        case "undo":
                            through = str(form.get("through") or "")
                            verb = "undone"
                            outcome = settings_history.undo(
                                conn,
                                through=int(through) if through.isdigit() else None,
                                defaults_path=ctx.defaults_path,
                            )
                        case "redo":
                            verb = "redone"
                            outcome = settings_history.redo(conn, defaults_path=ctx.defaults_path)
                        case _:
                            raise HTTPException(400, "unknown action")
                except SettingsError as exc:
                    said = settings_error_text(str(exc), t)
                    if action == "apply":
                        return settings_page(request, conn, values, error=said)
                    return _redirect(back, err=t("msg.settings.not_done", error=said))
                if not outcome.changed:
                    nothing = {"undo": "msg.settings.no_undo", "redo": "msg.settings.no_redo"}
                    key = nothing.get(str(action), "msg.settings.nothing")
                    return _redirect(back, msg=t(key))
                wake_after_settings(outcome)
                return _redirect(back, msg=outcome_message(verb, outcome, t, ctx.defaults_path))
            finally:
                conn.close()

        return await run_in_threadpool(locked_run, run)

    @router.post("/settings/save")
    async def settings_save(request: Request) -> Response:
        """Autosave: the fields the page changed. Answers JSON for the page's script."""
        form = await form_of(request)
        view = SaveResponseView.from_headers(request.headers)
        client_selection = request.headers.get("X-Settings-Selection")
        client_history = request.headers.get("X-Settings-History")
        tracking = bool(client_selection) or client_history is not None

        def run() -> Response:
            conn = deps.connect()
            try:
                defaults = load_defaults(ctx.defaults_path)
                t = deps.translator(request, conn)
                values, errors = parse_settings_changes(form, defaults, t)
                chosen, labels, bad = posted_preset(form, defaults)
                errors |= {k: t("msg.settings.check_field") for k in bad}
                shifts, odd = posted_shifts(form)
                errors |= {k: t("msg.settings.check_field") for k in odd}
                if errors:
                    return JSONResponse(
                        {"ok": False, "errors": errors, "error": t("msg.settings.check_field")}
                    )
                # A preset alone is named in the history; with other fields it is an edit.
                label = labels[0] if len(labels) == 1 and not values else "edit"
                preset_keys = chosen.keys() - values.keys()
                values = chosen | values

                def view_stamp() -> tuple[str | None, str | None]:
                    return (
                        selection_revision(conn, db.active_career_id(conn))
                        if client_selection
                        else None,
                        history_revision(conn) if client_history is not None else None,
                    )

                before = after = (None, None)

                @contextmanager
                def observe_save():
                    nonlocal before, after
                    # Both samples describe exactly our write, even if another connection
                    # commits just before we acquire the writer lock or just after release.
                    before = view_stamp()
                    yield
                    after = view_stamp()

                version = conn.execute("PRAGMA data_version").fetchone()[0] if tracking else None
                try:
                    outcome = settings_history.save(
                        conn,
                        values,
                        label=label,
                        preset_keys=preset_keys,
                        quality_preset=form.get("preset.quality")
                        if "groups.a.detail_size" in chosen
                        else None,
                        defaults_path=ctx.defaults_path,
                        convert=True,
                        shifts=shifts,
                        observe=observe_save() if tracking else None,
                    )
                except SettingsError as exc:
                    message = str(exc)
                    # A shift's ages are not posted fields: its table's error goes to the table.
                    keys = list(values) + [f"age.{table}" for table in shifts]
                    blamed = blamed_keys(message, keys) or keys
                    said = settings_error_text(message, t)
                    return JSONResponse(
                        {
                            "ok": False,
                            "errors": {k: said for k in blamed},
                            "error": t("msg.settings.not_saved", error=said),
                        }
                    )
                # A new language or theme: the page shows it once it loads again. The texts
                # below are already in the language as saved.
                t = deps.translator(request, conn)
                wake_after_settings(outcome)
                committed = {key for entry in outcome.entries for key in entry.after}
                touched = set(values) | committed
                # Read the post-commit feedback from one snapshot. View hints only shape
                # this response; the validated save and its side effects are already complete.
                conn.execute("BEGIN")
                need = view.feedback(
                    touched, committed, moved=bool(outcome.report and outcome.report.changed_total)
                )
                external_commit = (
                    tracking and conn.execute("PRAGMA data_version").fetchone()[0] != version
                )
                latest = view_stamp() if external_commit else after
                refresh_shell = (
                    (bool(client_selection) and before[0] != client_selection)
                    or before[1] != client_history
                    or after != latest
                )
                revision_info = {}
                if client_selection:
                    revision_info["selection_rev"] = latest[0]
                    if not refresh_shell and not external_commit and not need.tiers:
                        revision_info["selection_before"] = before[0]
                texts = presentation.texts(request, outcome.settings)
                data = save_response_data(
                    presentation,
                    texts,
                    conn,
                    outcome,
                    defaults,
                    touched,
                    need,
                    view,
                    t,
                    refresh_shell=refresh_shell,
                    reload=refresh_shell or (any(reloads(k) for k in values) and outcome.changed),
                )
                return JSONResponse(
                    {
                        **data,
                        **revision_info,
                        "history_rev": latest[1]
                        if client_history is not None
                        else history_revision(conn),
                    }
                )
            finally:
                conn.close()

        return await run_in_threadpool(locked_run, run)

    return router
