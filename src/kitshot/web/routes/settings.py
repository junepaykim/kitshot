"""Settings routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import replace
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core import presets
from kitshot.core.age import PLAYER_TABLES, TABLES
from kitshot.core.settings_values import FOUND, IMAGE_MODELS, MASKED_BACKGROUNDS, Settings
from kitshot.i18n import Translator
from kitshot.persistence import db, masks, photo_index
from kitshot.persistence.jobs import load_career
from kitshot.persistence.retention_status import cleanup_status
from kitshot.persistence.settings import SettingsError, folder_not_set_message, load_defaults
from kitshot.pipeline import settings_history
from kitshot.pipeline.settings_history import Outcome
from kitshot.setup import hardware
from kitshot.setup.gpu_backend import COMPATIBILITY_URL
from kitshot.setup.models import (
    ConfiguredModelsStatus,
    cutout_download_token,
    gigabytes,
    validate_cutout_download,
)
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import (
    TABS,
    blamed_keys,
    change_lines,
    describe_key,
    editable_keys,
    form_of,
    input_text,
    look_words,
    parse_settings_changes,
    parse_settings_form,
    setting_field,
    settings_sections,
    settings_tabs,
    tab_anchors,
    value_text,
)
from kitshot.web.live import selection_revision
from kitshot.web.messages import report_summary, sentence, settings_error_text
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to
from kitshot.web.routes.storage import held_page, held_scope
from kitshot.web.settings_view import (
    ROLE_MODEL_SETTINGS,
    ROLE_MODEL_TARGETS,
    SaveFeedback,
    affected_feedback,
    age_columns,
    age_texts,
    cutoff_view,
    entry_title,
    live_parts,
    posted_preset,
    posted_shifts,
    reloads,
    remember_level,
    remembered_level,
    tier_summary,
)
from kitshot.web.storage_view import folder_origin, storage_view

OTHER_TABLES = tuple(name for name in TABLES if name not in PLAYER_TABLES)
"""Staff and media: the second age table, below the players' (Phase 17l)."""
BASIC = "/settings/basic"
ADVANCED = "/settings/advanced"


def _settings_card(card: hardware.Hardware | None, t: Translator) -> hardware.Hardware | None:
    """Include the experimental label where settings show the detected card's name."""
    if card and card.experimental and card.name:
        return replace(card, name=f"{card.name} ({t('hardware.experimental')})")
    return card


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake
    templates = presentation.templates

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

    def history_context(conn: sqlite3.Connection, t: Translator) -> dict[str, Any]:
        defaults = load_defaults(ctx.defaults_path)
        entries = settings_history.entries(conn)
        return {
            "history": [
                {
                    "entry": e,
                    "title": entry_title(e.label, t),
                    "lines": change_lines(e.display_before, e.display_after, defaults, t),
                    "summary": report_summary(e.report, t) if e.report else "",
                }
                for e in entries
            ],
            "latest_done": next((e.id for e in entries if not e.undone), None),
            "can_undo": settings_history.can_undo(conn),
            "can_redo": settings_history.can_redo(conn),
        }

    def outcome_message(verb: str, outcome: Outcome, t: Translator) -> str:
        """ "Saved: Group A · CA above 155 → 150. A 52 → 60; queue: 8 queued." and the like.
        `verb` is saved, undone or redone. A preset is named, not listed key by key."""
        defaults = load_defaults(ctx.defaults_path)
        parts: list[str] = []
        reported: set[str] = set()
        for e in outcome.entries:
            if presets.parse_label(e.label) or settings_history.parse_shift_label(e.label):
                parts.append(entry_title(e.label, t))
                continue
            after = {
                key: outcome.settings.values[key]
                for key in e.after.keys() - reported
                if key in outcome.settings.values
            }
            reported.update(after)
            parts.extend(
                f"{line.label} {line.before} → {line.after}"
                for line in change_lines(outcome.before_values, after, defaults, t)
            )
        what = "; ".join(parts)
        if any(e.label == "defaults" for e in outcome.entries):
            what = t("msg.settings.all_defaults", what=what)
        note = t(f"msg.settings.{verb}", what=what)
        if outcome.report is not None:
            note += " " + sentence(report_summary(outcome.report, t))
        if any(k.startswith("eligibility.") for e in outcome.entries for k in e.after):
            note += " " + t("msg.settings.eligibility")
        return note

    def folder_row(name: str, current: Any, t: Translator) -> dict[str, str]:
        """Present the folder and its concise origin, keeping source detail in a tooltip."""
        key = f"paths.fm_{name}_dir"
        path = getattr(current.paths, f"fm_{name}_dir")
        origin = current.paths.origins.get(key)
        if path is None:
            said = t("settings.folders.none")
        else:
            said = folder_origin(origin, t)
        return {
            "name": name,
            "path": str(path) if path is not None else "",
            "origin": said,
            "source": origin if path and origin != FOUND else "",
        }

    def folders_of(request: Request, current: Any, t: Translator) -> dict[str, Any]:
        return {
            "user": folder_row("user", current, t),
            "install": folder_row("install", current, t),
            "user_missing": current.paths.fm_user_dir is None,
            "not_set": folder_not_set_message(),
            "value": request.query_params.get("folder") or current.paths.fm_user_dir or "",
            # Open FM27's folder and our pack folder (Phase 17k): Windows only.
            "can_open": ctx.open_folder is not None and current.paths.fm_user_dir is not None,
        }

    def cutout_context(conn: sqlite3.Connection, current: Settings) -> dict[str, Any]:
        model_error = None
        try:
            status = ctx.inspect_model(masks.MODEL, current)
        except (OSError, SettingsError) as exc:
            status = None
            model_error = str(exc)
        download = ctx.download.status() if ctx.download else None
        career_id = db.active_career_id(conn)
        batch = (
            masks.batch_status(conn, career_id, masks.MODEL, deps.data_dir)
            if status and status.ready and career_id is not None
            else None
        )
        return {
            "mask_model": status,
            "mask_model_error": model_error,
            "mask_download": download,
            "mask_model_key": masks.MODEL,
            "cutout_download_token": cutout_download_token(status) if status else None,
            "mask_batch": batch,
            "mask_career": career_id,
            "download_size": gigabytes(status.missing_bytes) if status else None,
        }

    @router.get("/settings/cutout/status", response_class=HTMLResponse)
    def cutout_status(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        current = settings_now(conn)
        return presentation.fragment(
            request, "_cutout_status.html", conn, settings=current, **cutout_context(conn, current)
        )

    @router.post("/settings/cutout/{action}")
    async def cutout_action(action: str, request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, BASIC)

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

    def role_model_context(
        status: ConfiguredModelsStatus | None, model_error: str | None
    ) -> dict[str, Any]:
        if model_error is not None:
            return {"role_model_error": model_error}
        if status is None:
            return {}
        return {
            "artifact_choices": guide.artifact_choices(status),
            "role_model_status": status,
            "role_model_total": status.total_bytes,
            "missing_role_models": ", ".join(
                IMAGE_MODELS[key].name for key in status.missing_models
            ),
            "missing_role_model_size": gigabytes(status.missing_bytes),
        }

    def basic_page(
        request: Request,
        conn: sqlite3.Connection,
        changes: dict[str, Any] | None = None,
        *,
        errors: dict[str, str] | None = None,
    ) -> Response:
        """Who gets a picture, the quality preset and when to draw, on one screen (Phase 12g)."""
        if request.method == "GET" and not conn.in_transaction:
            guide.preselect_model(deps)
        defaults = load_defaults(ctx.defaults_path)
        current = settings_now(conn)
        deps.card.start()  # the recommended quality, once the card has answered
        card = deps.card.known()
        values = dict(current.values) | (changes or {})
        models = presets.effective_models(values)
        recommended = (
            hardware.recommend(card.vram_gib, models=models).name
            if card is not None and card.has_gpu
            else None
        )
        career = load_career(conn)
        t = deps.translator(request, conn)
        cutout = (
            cutout_context(conn, current)
            if values["picture.background"] in MASKED_BACKGROUNDS
            else {}
        )
        setup = ctx.setup(current)
        return page(
            request,
            "settings_basic.html",
            conn,
            settings=current,
            folders=folders_of(request, current, t),
            reach=presets.current("reach", values, defaults),
            reach_options=list(presets.REACH_STEPS),
            scope_field=setting_field(
                "cutoffs.scope", values["cutoffs.scope"], defaults["cutoffs.scope"], t
            ),
            **tier_summary(conn, career.id if career else None, current),
            quality=presets.current("quality", values, defaults, models=models),
            quality_options=list(presets.QUALITY),
            recommended=recommended,
            card=_settings_card(card, t),
            fields={
                key: setting_field(
                    key, values[key], defaults[key], t, primary_model=values["style.model"]
                )
                for key in (
                    "style.model",
                    "style.staff_model",
                    "style.journalist_model",
                    "style.palette_mode",
                    "style.face_realism",
                    "picture.background",
                    "style.framing",
                    "style.player_gender",
                    "style.staff_gender",
                )
            },
            **cutout,
            setup=setup,
            **role_model_context(setup.models, setup.model_error),
            **guide.model_context(deps, conn, current, setup=setup),
            values=values,
            errors=errors or {},
            err=t("msg.settings.check_field") if errors else request.query_params.get("err"),
            can_undo=settings_history.can_undo(conn),
            can_redo=settings_history.can_redo(conn),
        )

    def history_revision(conn: sqlite3.Connection) -> str:
        # Entries are append-only apart from Undo/Redo and dropping the redo branch.
        latest, done = conn.execute(
            "SELECT MAX(id), MAX(CASE WHEN undone=0 THEN id END) FROM settings_history"
        ).fetchone()
        return f"{latest or 0}-{done or 0}"

    def advanced_context(
        request: Request,
        conn: sqlite3.Connection,
        panel: str | None,
        values: dict[str, Any] | None = None,
        errors: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        defaults = load_defaults(ctx.defaults_path)
        current = settings_now(conn)
        t = deps.translator(request, conn)
        shown = dict(current.values) | (values or {})
        sections = settings_sections(shown, defaults, t, panel=panel)
        career = load_career(conn)
        data = dict(
            settings=current,
            career=career,
            level="advanced",
            panel=panel,
            tabs=settings_tabs(sections),
            fields={f.key: f for _, _, _, fs in sections for f in fs},
            changed_any=any(shown[k] != defaults[k] for k in editable_keys(defaults)),
            values=shown,
            errors=errors or {},
            **live_parts(conn, current, career.id if career else None, t, panel=panel),
        )
        if panel is not None:
            data["history_rev"] = history_revision(conn)
        if panel in (None, "quality", "system"):
            data["card"] = _settings_card(deps.card.known(), t)
        if panel in (None, "quality"):
            setup = ctx.setup(current)
            data["setup"] = setup
            data.update(role_model_context(setup.models, setup.model_error))
            data.update(guide.model_context(deps, conn, current, setup=setup))
            if shown["picture.background"] in MASKED_BACKGROUNDS:
                data.update(cutout_context(conn, current))
        if panel in (None, "appearance"):
            data.update(
                look_words=look_words(), player_tables=PLAYER_TABLES, other_tables=OTHER_TABLES
            )
        if panel in (None, "system"):
            selected = deps.portrait_plugin_root
            data.update(
                info={
                    "worker": ctx.worker.status() if ctx.worker else None,
                    "watching": ctx.poller is not None,
                    "photos": photo_index.status(conn),
                },
                storage=storage_view(
                    ctx, current.style, current.picture.background, current.paths, t=t
                ),
                portrait_storage=cleanup_status(
                    conn,
                    int(time.time()),
                    held_page=held_page(request.query_params.get("held_page")),
                    held_scope=held_scope(request.query_params.get("held_scope")),
                ),
                holds_open="held_page" in request.query_params,
                folders=folders_of(request, current, t),
                plugin_available=ctx.portrait_plugin is not None,
                plugin_selection=selected or "",
                plugin_folder_missing=current.paths.fm_install_dir is None,
                plugin_browse=ctx.browse is not None,
            )
        return data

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
        data = advanced_context(request, conn, panel, values, errors)
        return page(
            request,
            "settings.html",
            conn,
            **data,
            tab_anchors=tab_anchors(),
            error=error,
            **history_context(conn, deps.translator(request, conn)),
        )

    @router.get("/settings/advanced/panels/{panel}", response_class=HTMLResponse)
    def settings_panel(request: Request, panel: str, conn: sqlite3.Connection = Conn) -> Response:
        if panel not in TABS:
            raise HTTPException(status_code=404)
        guide.preselect_model(deps)
        conn.execute("BEGIN")
        data = advanced_context(request, conn, panel)
        if panel == "system":
            current = data["settings"]
            data.update(
                setup=ctx.setup(current), update=deps.update_offer(enabled=current.updates.check)
            )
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

    graphics_card = deps.card.get  # asked once per app, shared with the dashboard's guide

    @router.get("/hardware", response_class=HTMLResponse)
    async def hardware_page(request: Request) -> Response:
        found = await run_in_threadpool(graphics_card, request.query_params.get("again") == "1")

        def render() -> Response:
            guide.preselect_model(deps)
            conn = deps.connect()
            try:
                current = settings_now(conn)
                t = deps.translator(request, conn)
                defaults = load_defaults(ctx.defaults_path)
                preset = hardware.recommend(
                    found.vram_gib if found and found.has_gpu else None,
                    experimental=bool(found and found.experimental),
                    models=current.style.active_models(),
                )
                lines = [
                    {
                        "label": describe_key(c.key, t),
                        "before": value_text(c.before, t, c.key),
                        "after": value_text(c.after, t, c.key),
                        "default": value_text(defaults[c.key], t, c.key),
                    }
                    for c in hardware.changes(preset, current.values)
                ]
                setup = ctx.setup(current)
                return page(
                    request,
                    "hardware.html",
                    conn,
                    settings=current,
                    card=found,
                    setup=setup,
                    **guide.model_context(deps, conn, current, setup=setup),
                    preset=preset,
                    lines=lines,
                    vc_runtime_url=hardware.VC_RUNTIME_URL,
                    amd_url=COMPATIBILITY_URL,
                )
            finally:
                conn.close()

        return await run_in_threadpool(render)

    @router.post("/settings/auto-configure")
    async def auto_configure(request: Request) -> Response:
        """The preset for this PC's card, as one settings change that one Undo reverts. Only
        picture settings: never the group thresholds (user, 2026-11-13). From the dashboard's
        first-run guide it goes back there (`next`)."""
        form = await form_of(request)
        done = back_to(form, "/settings")
        found = await run_in_threadpool(graphics_card)
        t = await run_in_threadpool(deps.translator, request)

        def run() -> Response:
            if found is not None and found.problem == hardware.VC_RUNTIME:
                return _redirect(
                    "/hardware", err=t("msg.hardware.vc_runtime", url=hardware.VC_RUNTIME_URL)
                )
            if found is not None and found.blocked:
                why = t(f"hardware.{found.problem_key}", **found.problem_values)
                return _redirect("/hardware", err=t("msg.hardware.card_blocked", why=why))
            if found is None or not found.has_gpu:
                why = found.reason if found else t("hardware.cannot_ask")
                return _redirect("/hardware", err=t("msg.hardware.no_card", why=why))
            preset = hardware.recommend(found.vram_gib)
            conn = deps.connect()
            try:
                outcome = settings_history.save(
                    conn,
                    preset.changes,
                    label="auto-configure",
                    preset_keys=preset.changes.keys(),
                    quality_preset=preset.name if preset.name in presets.QUALITY else None,
                    defaults_path=ctx.defaults_path,
                )
            except SettingsError as exc:
                said = settings_error_text(str(exc), t)
                return _redirect("/hardware", err=t("msg.settings.not_done", error=said))
            finally:
                conn.close()
            if not outcome.changed:
                return _redirect(done, msg=t("msg.hardware.suits", card=found.name))
            wake()
            return _redirect(
                done,
                msg=t(
                    "msg.hardware.configured",
                    card=found.name,
                    preset=t(f"hardware.preset.{preset.name}.title"),
                    outcome=outcome_message("saved", outcome, t),
                ),
            )

        return await run_in_threadpool(locked_run, run)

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
                return _redirect(back, msg=outcome_message(verb, outcome, t))
            finally:
                conn.close()

        return await run_in_threadpool(locked_run, run)

    def save_parts(
        texts: dict[str, Any],
        conn: sqlite3.Connection,
        outcome: Outcome,
        need: SaveFeedback,
        panels: set[str],
        t: Translator,
    ) -> tuple[dict[str, str], dict[str, str]]:
        settings = outcome.settings
        report = outcome.report
        moved = bool(report and report.changed_total)
        parts: dict[str, str] = {}
        effective: dict[str, str] = {}
        tiers = need.tiers and not panels.isdisjoint({"cutoffs", "basic"})
        cells = need.cutoffs and "cutoffs" in panels
        ages = need.age_tables if "appearance" in panels else ()
        career_id = db.active_career_id(conn) if tiers or cells or ages else None
        if tiers:
            parts["tier-summary"] = templates.get_template("_tier_summary.html").render(
                **texts,
                **tier_summary(conn, career_id, settings),
                counts_before={g: report.before[g] for g in ("a", "b", "c")}
                if report and moved
                else None,
            )
        if cells:
            effective.update(
                cutoff_view(conn, settings, career_id, t, include_leagues=False).effective
            )
        if need.everywhere and "cutoffs" in panels:
            parts["everywhere-summary"] = templates.get_template("_everywhere_summary.html").render(
                **texts, values=settings.values
            )
        if ages:
            effective.update(age_texts(age_columns(conn, settings, career_id, tables=ages), t))
        if need.roles and not panels.isdisjoint({"quality", "basic"}):
            # The empty rendered string explicitly clears an old missing-model warning.
            role_context = role_model_context(*ctx.inspect_models(settings))
            error = role_context.get("role_model_error")
            parts["role-model-status"] = (
                presentation.cache_problem(error, t, part="roles")
                if error is not None
                else templates.get_template("_role_model_status.html").render(
                    **texts, **role_context
                )
            )
        if need.storage and "system" in panels and ctx.model_cache is not None:
            storage = storage_view(
                ctx, settings.style, settings.picture.background, settings.paths, t=t
            )
            parts["storage"] = templates.get_template("_storage.html").render(
                **texts, storage=storage
            )
            if storage is not None and storage.error is not None:
                parts["storage"] = (
                    str(presentation.cache_problem(storage.error, t, part="storage"))
                    + parts["storage"]
                )
        return parts, effective

    @router.post("/settings/save")
    async def settings_save(request: Request) -> Response:
        """Autosave: the fields the page changed. Answers JSON for the page's script."""
        form = await form_of(request)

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
                view = request.headers.get("X-Settings-View")
                basic = view == "basic"
                legacy = view not in ("basic", "advanced")
                panels = {"basic"} if basic else set(TABS)
                hinted = set(request.headers.get("X-Settings-Panels", "").split(","))
                if view == "advanced" and hinted <= panels:
                    panels = hinted
                client_selection = request.headers.get("X-Settings-Selection")
                client_history = request.headers.get("X-Settings-History")
                tracking = bool(client_selection) or client_history is not None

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
                # The values as stored (lists lower-cased, numbers tidied), for the page to show:
                # those posted, and those a mode switch or a shift changed with them.
                current = outcome.settings.values
                committed = {key for entry in outcome.entries for key in entry.after}
                touched = set(values) | committed
                model_controls = ROLE_MODEL_SETTINGS | ROLE_MODEL_TARGETS
                # Bring the coupled controls up to date after an edit in another tab.
                # The client reconciles these with edits made while the request was in flight.
                returned = touched | model_controls if touched & model_controls else touched
                fields = {
                    key: {
                        "value": current[key],
                        "text": input_text(current[key], key),
                        "changed": current[key] != defaults[key],
                    }
                    for key in sorted(returned)
                    if key in current
                }
                # Read the post-commit feedback from one snapshot. View hints only shape
                # this response; the validated save and its side effects are already complete.
                conn.execute("BEGIN")
                need = affected_feedback(
                    touched if legacy else committed,
                    moved=bool(outcome.report and outcome.report.changed_total),
                    legacy=legacy,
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
                parts, effective = save_parts(
                    texts,
                    conn,
                    outcome,
                    need,
                    panels,
                    t,
                )
                chosen_now = {
                    kind: presets.current(
                        kind, current, defaults, models=outcome.settings.style.active_models()
                    )
                    for kind in presets.KINDS
                }
                history_data = {}
                if not basic and (legacy or outcome.changed or refresh_shell):
                    history = history_context(conn, t)
                    history_data.update(
                        history_html=templates.get_template("_settings_history.html").render(
                            **texts, **history
                        ),
                        history_count=len(history["history"]),
                        can_undo=history["can_undo"],
                        can_redo=history["can_redo"],
                    )
                else:
                    history_data.update(
                        can_undo=settings_history.can_undo(conn),
                        can_redo=settings_history.can_redo(conn),
                    )
                return JSONResponse(
                    {
                        "ok": True,
                        "changed": outcome.changed,
                        "changed_any": any(
                            current[k] != defaults[k] for k in editable_keys(defaults)
                        ),
                        "reload": refresh_shell
                        or (any(reloads(k) for k in values) and outcome.changed),
                        "message": outcome_message("saved", outcome, t)
                        if outcome.changed
                        else t("msg.settings.nothing"),
                        "fields": fields,
                        "effective": effective,
                        "parts": parts,
                        "presets": chosen_now,
                        **history_data,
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
