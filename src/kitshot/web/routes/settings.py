"""Settings routes and their app-local helpers."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core import presets
from kitshot.core.age import PLAYER_TABLES, TABLES
from kitshot.core.settings_values import FOUND
from kitshot.i18n import Translator
from kitshot.persistence import db, masks, photo_index
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import SettingsError, folder_not_set_message, load_defaults
from kitshot.pipeline import settings_history
from kitshot.pipeline.settings_history import Outcome
from kitshot.setup import hardware
from kitshot.setup.models import gigabytes
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import (
    blamed_keys,
    change_lines,
    describe_key,
    form_of,
    input_text,
    is_age_mode,
    look_words,
    parse_settings_changes,
    parse_settings_form,
    setting_field,
    settings_sections,
    settings_tabs,
    tab_anchors,
    value_text,
)
from kitshot.web.messages import report_summary, sentence, settings_error_text
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to
from kitshot.web.settings_view import live_parts, tier_summary
from kitshot.web.storage_view import storage_view

LIVE_PARTS = {
    "tier-summary": "_tier_summary.html",
    "everywhere-summary": "_everywhere_summary.html",
}
"""The Advanced page's parts drawn again after each save (Phase 16e), by `data-part` name. The
age tables hold fields, so only their texts change in place (`age_texts`, Phase 17l)."""
RELOAD_PREFIXES = ("display.", "cutoffs.mode")
"""Settings whose change redraws the page: its language or theme, or which fields it shows; an
age table's mode too (`reloads`)."""
SHIFT_PREFIX = "shift.age."
"""A posted "shift.age.<table>" moves every used age of that table by its whole years (All -1 /
All +1, Phase 17l)."""
SHIFT_LIMIT = 100
OTHER_TABLES = tuple(name for name in TABLES if name not in PLAYER_TABLES)
"""Staff and media: the second age table, below the players' (Phase 17l)."""


def reloads(key: str) -> bool:
    """Whether saving this setting redraws the page."""
    return key.startswith(RELOAD_PREFIXES) or is_age_mode(key)


def posted_shifts(form: Any) -> tuple[dict[str, int], list[str]]:
    """The age tables a form shifts ("shift.age.b" = "-1") with their years, and the field
    names that are not a whole number of years."""
    shifts: dict[str, int] = {}
    bad: list[str] = []
    for name in form:
        if not name.startswith(SHIFT_PREFIX):
            continue
        text = str(form.get(name) or "").strip()
        try:
            years = int(text)
        except ValueError:
            bad.append(name)
            continue
        if abs(years) > SHIFT_LIMIT:
            bad.append(name)
            continue
        shifts[name.removeprefix(SHIFT_PREFIX)] = years
    return shifts, bad


BASIC = "/settings/basic"
ADVANCED = "/settings/advanced"
LEVEL_FILE = "settings-level"
"""A file in the data folder: the level the Settings link opens, the one last shown (Phase 12g,
user 2026-11-17). Not a setting, so it is neither on the page nor in the undo history; a file
because the desktop window keeps no browser storage between runs."""
LEVELS = ("basic", "advanced")


def remembered_level(data_dir: Path) -> str:
    try:
        level = (data_dir / LEVEL_FILE).read_text(encoding="utf-8").strip()
    except OSError:
        return "basic"
    return level if level in LEVELS else "basic"


def remember_level(data_dir: Path, level: str) -> None:
    if remembered_level(data_dir) == level:
        return
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / LEVEL_FILE).write_text(level + "\n", encoding="utf-8")
    except OSError:
        pass  # only a convenience: the page still opens


def preset_title(kind: str, name: str, t: Translator) -> str:
    """ "Players at other clubs: More", "Picture quality: Best"."""
    return t(
        "settings.basic.preset",
        kind=t(f"settings.basic.{kind}"),
        option=t(f"settings.basic.{kind}_option.{name}"),
    )


def entry_title(label: str, t: Translator) -> str:
    """What a history entry was, when it was more than an edit; empty for an edit."""
    if label == "defaults":
        return t("history.defaults")
    if label == "auto-configure":
        return t("history.auto_configure")
    shift = settings_history.parse_shift_label(label)
    if shift is not None:
        table, years = shift
        return t("history.shift", table=t(f"ages.col.{table}"), years=f"{years:+d}")
    preset = presets.parse_label(label)
    if preset is not None:
        return preset_title(*preset, t)
    return ""


def posted_preset(
    form: Any, defaults: dict[str, Any]
) -> tuple[dict[str, Any], list[str], dict[str, str]]:
    """The presets a form chose ("preset.reach" = "more"): their values, their history labels
    and errors by field name. An unknown kind is ignored; an unknown name is an error."""
    values: dict[str, Any] = {}
    labels: list[str] = []
    errors: dict[str, str] = {}
    for kind in presets.KINDS:
        name = form.get(f"preset.{kind}")
        if not isinstance(name, str) or not name:
            continue
        try:
            values |= presets.values_of(kind, name, defaults)
        except KeyError:
            errors[f"preset.{kind}"] = name
            continue
        labels.append(presets.label(kind, name))
    return values, labels, errors


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page
    wake = deps.wake
    templates = presentation.templates

    def wake_after_settings(outcome: Outcome) -> None:
        keys = {key for entry in outcome.entries for key in entry.after}
        if keys - {"picture.background"}:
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
        """One of FM27's folders and where it came from, said apart so the path is not cut
        (Phase 17k): found on this PC, from config/local.toml, or not set."""
        key = f"paths.fm_{name}_dir"
        path = getattr(current.paths, f"fm_{name}_dir")
        origin = current.paths.origins.get(key)
        if path is None:
            said = t("settings.folders.none")
        elif origin == FOUND:
            said = t("settings.folders.found")
        else:
            said = t("settings.folders.from", file=origin) if origin else ""
        return {"name": name, "path": str(path) if path is not None else "", "origin": said}

    def folders_of(request: Request, current: Any, t: Translator) -> dict[str, Any]:
        return {
            "rows": [folder_row(name, current, t) for name in ("user", "install")],
            "user_missing": current.paths.fm_user_dir is None,
            "not_set": folder_not_set_message(),
            "value": request.query_params.get("folder") or current.paths.fm_user_dir or "",
            # Open FM27's folder and our pack folder (Phase 17k): Windows only.
            "can_open": ctx.open_folder is not None and current.paths.fm_user_dir is not None,
        }

    def cutout_context(conn: sqlite3.Connection) -> dict[str, Any]:
        status = ctx.models(masks.MODEL) if ctx.models else None
        download = ctx.download.status() if ctx.download else None
        career_id = db.active_career_id(conn)
        batch = (
            masks.batch_status(conn, career_id, masks.MODEL, deps.data_dir)
            if status and status.ready and career_id is not None
            else None
        )
        return {
            "mask_model": status,
            "mask_download": download,
            "mask_model_key": masks.MODEL,
            "mask_batch": batch,
            "mask_career": career_id,
            "download_size": gigabytes(status.missing_bytes) if status else None,
        }

    @router.get("/settings/cutout/status", response_class=HTMLResponse)
    def cutout_status(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        return presentation.fragment(request, "_cutout_status.html", conn, **cutout_context(conn))

    @router.post("/settings/cutout/{action}")
    async def cutout_action(action: str, request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, BASIC)

        def apply() -> Response:
            conn = deps.connect()
            try:
                t = deps.translator(request, conn)
                if settings_now(conn).picture.background != "cutout":
                    return _redirect(back, err=t("settings.cutout.select_first"))
                if ctx.models is None:
                    return _redirect(back, err=t("msg.models.absent"))
                status = ctx.models(masks.MODEL)
                if action == "download":
                    if form.get("confirm") != "download" or ctx.download is None:
                        return _redirect(back, err=t("msg.models.confirm"))
                    if status.ready:
                        return _redirect(back, msg=t("msg.models.here"))
                    size = gigabytes(status.missing_bytes)
                    if not status.enough_space:
                        return _redirect(
                            back, err=t("msg.models.space", size=size, folder=status.cache)
                        )
                    if not ctx.download.start(masks.MODEL):
                        return _redirect(back, err=t("msg.models.running"))
                    return _redirect(back, msg=t("msg.models.started", size=size))
                if action != "batch":
                    raise HTTPException(404)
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

    def basic_page(request: Request, conn: sqlite3.Connection) -> Response:
        """Who gets a picture, the quality preset and when to draw, on one screen (Phase 12g)."""
        defaults = load_defaults(ctx.defaults_path)
        current = settings_now(conn)
        deps.card.start()  # the recommended quality, once the card has answered
        card = deps.card.known()
        recommended = (
            hardware.recommend(card.vram_gib).name if card is not None and card.has_gpu else None
        )
        values = current.values
        career = load_career(conn)
        t = deps.translator(request, conn)
        return page(
            request,
            "settings_basic.html",
            conn,
            folders=folders_of(request, current, t),
            reach=presets.current("reach", values, defaults),
            reach_options=list(presets.REACH_STEPS),
            scope_field=setting_field(
                "cutoffs.scope", values["cutoffs.scope"], defaults["cutoffs.scope"], t
            ),
            **tier_summary(conn, career.id if career else None, current),
            quality=presets.current("quality", values, defaults),
            quality_options=list(presets.QUALITY),
            recommended=recommended,
            card=card,
            fields={
                key: setting_field(key, values[key], defaults[key], t)
                for key in (
                    "style.model",
                    "picture.background",
                    "style.framing",
                    "style.player_gender",
                    "style.staff_gender",
                )
            },
            **(cutout_context(conn) if values["picture.background"] == "cutout" else {}),
            values=values,
            can_undo=settings_history.can_undo(conn),
            can_redo=settings_history.can_redo(conn),
        )

    def settings_page(
        request: Request,
        conn: sqlite3.Connection,
        values: dict[str, Any] | None = None,
        *,
        errors: dict[str, str] | None = None,
        error: str | None = None,
    ) -> Response:
        defaults = load_defaults(ctx.defaults_path)
        current = settings_now(conn)
        t = deps.translator(request, conn)
        shown = dict(current.values) | (values or {})
        sections = settings_sections(shown, defaults, t)
        fields = {f.key: f for _, _, _, fs in sections for f in fs}
        career = load_career(conn)
        return page(
            request,
            "settings.html",
            conn,
            tabs=settings_tabs(sections),
            tab_anchors=tab_anchors(),
            look_words=look_words(),
            player_tables=PLAYER_TABLES,
            other_tables=OTHER_TABLES,
            fields=fields,
            # The bar's legend for the dot shows only while a setting differs (Phase 17j).
            changed_any=any(f.changed for f in fields.values()),
            values=shown,
            **(cutout_context(conn) if shown["picture.background"] == "cutout" else {}),
            card=deps.card.known(),
            **live_parts(conn, current, career.id if career else None, t),
            info={
                # Moved here from the dashboard (Phase 12): about this run, not the pictures.
                "worker": ctx.worker.status() if ctx.worker else None,
                "watching": ctx.poller is not None,
                "photos": photo_index.status(conn),
            },
            update=deps.update_offer(),
            storage=storage_view(ctx, current.style.model, current.picture.background),
            folders=folders_of(request, current, t),
            sections=sections,
            errors=errors or {},
            error=error,
            **history_context(conn, t),
        )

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
            conn = deps.connect()
            try:
                current = settings_now(conn)
                t = deps.translator(request, conn)
                defaults = load_defaults(ctx.defaults_path)
                preset = hardware.recommend(found.vram_gib if found else None)
                lines = [
                    {
                        "label": describe_key(c.key, t),
                        "before": value_text(c.before, t, c.key),
                        "after": value_text(c.after, t, c.key),
                        "default": value_text(defaults[c.key], t, c.key),
                    }
                    for c in hardware.changes(preset, current.values)
                ]
                return page(request, "hardware.html", conn, card=found, preset=preset, lines=lines)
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
            if found is None or not found.has_gpu:
                why = found.reason if found else t("hardware.cannot_ask")
                return _redirect("/hardware", err=t("msg.hardware.no_card", why=why))
            preset = hardware.recommend(found.vram_gib)
            conn = deps.connect()
            try:
                outcome = settings_history.save(
                    conn, preset.changes, label="auto-configure", defaults_path=ctx.defaults_path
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

        return await run_in_threadpool(run)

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
                            # The Basic page without its script: only the fields it shows.
                            values, errors = parse_settings_changes(form, defaults, t)
                            chosen, labels, bad = posted_preset(form, defaults)
                            if errors or bad:
                                return _redirect(back, err=t("msg.settings.check_field"))
                            verb = "saved"
                            outcome = settings_history.save(
                                conn,
                                chosen | values,
                                label=labels[0] if labels and not values else "edit",
                                preset_keys=chosen.keys(),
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

        return await run_in_threadpool(run)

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
                values = chosen | values
                try:
                    outcome = settings_history.save(
                        conn,
                        values,
                        label=label,
                        preset_keys=chosen.keys(),
                        defaults_path=ctx.defaults_path,
                        convert=True,
                        shifts=shifts,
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
                touched = set(values) | {k for e in outcome.entries for k in e.after}
                fields = {
                    key: {
                        "value": current[key],
                        "text": input_text(current[key], key),
                        "changed": current[key] != defaults[key],
                    }
                    for key in sorted(touched)
                    if key in current
                }
                career = load_career(conn)
                report = outcome.report
                live = live_parts(
                    conn,
                    outcome.settings,
                    career.id if career else None,
                    t,
                    before=report.before if report is not None and report.changed_total else None,
                )
                texts = presentation.texts(request, outcome.settings)
                parts = {
                    name: templates.get_template(file).render(**texts, **live, values=current)
                    for name, file in LIVE_PARTS.items()
                }
                if touched & {"style.model", "picture.background"} and ctx.model_cache is not None:
                    storage = storage_view(
                        ctx, outcome.settings.style.model, outcome.settings.picture.background
                    )
                    parts["storage"] = templates.get_template("_storage.html").render(
                        **texts, storage=storage
                    )
                chosen_now = {
                    kind: presets.current(kind, current, defaults) for kind in presets.KINDS
                }
                history = history_context(conn, t)
                history_html = templates.get_template("_settings_history.html").render(
                    **texts, **history
                )
                return JSONResponse(
                    {
                        "ok": True,
                        "changed": outcome.changed,
                        "reload": any(reloads(k) for k in values) and outcome.changed,
                        "message": outcome_message("saved", outcome, t)
                        if outcome.changed
                        else t("msg.settings.nothing"),
                        "fields": fields,
                        "effective": live["cutoffs"].effective | live["age_texts"],
                        "parts": parts,
                        "presets": chosen_now,
                        "history_html": history_html,
                        "history_count": len(history["history"]),
                        "can_undo": history["can_undo"],
                        "can_redo": history["can_redo"],
                    }
                )
            finally:
                conn.close()

        return await run_in_threadpool(run)

    return router
