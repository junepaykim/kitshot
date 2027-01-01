"""Autosave response data, rendered from the committed outcome and caller's read snapshot."""

from __future__ import annotations

import sqlite3
from typing import Any

from kitshot.core import presets
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.pipeline import settings_history
from kitshot.pipeline.settings_history import Outcome
from kitshot.web.forms import editable_keys, input_text
from kitshot.web.presentation import Presentation
from kitshot.web.settings_view import (
    ROLE_MODEL_SETTINGS,
    ROLE_MODEL_TARGETS,
    SaveFeedback,
    SaveResponseView,
    age_columns,
    age_texts,
    cutoff_view,
    history_context,
    outcome_message,
    role_model_context,
    tier_summary,
)
from kitshot.web.storage_view import storage_view


def save_parts(
    presentation: Presentation,
    texts: dict[str, Any],
    conn: sqlite3.Connection,
    outcome: Outcome,
    need: SaveFeedback,
    panels: frozenset[str],
    t: Translator,
) -> tuple[dict[str, str], dict[str, str]]:
    ctx = presentation.dependencies.ctx
    templates = presentation.templates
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
        effective.update(cutoff_view(conn, settings, career_id, t, include_leagues=False).effective)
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
            else templates.get_template("_role_model_status.html").render(**texts, **role_context)
        )
    if need.storage and "system" in panels and ctx.model_cache is not None:
        storage = storage_view(
            ctx, settings.style, settings.picture.background, settings.paths, t=t
        )
        parts["storage"] = templates.get_template("_storage.html").render(**texts, storage=storage)
        if storage is not None and storage.error is not None:
            parts["storage"] = (
                str(presentation.cache_problem(storage.error, t, part="storage")) + parts["storage"]
            )
    return parts, effective


def save_response_data(
    presentation: Presentation,
    texts: dict[str, Any],
    conn: sqlite3.Connection,
    outcome: Outcome,
    defaults: dict[str, Any],
    touched: set[str],
    need: SaveFeedback,
    view: SaveResponseView,
    t: Translator,
    *,
    refresh_shell: bool,
    reload: bool,
) -> dict[str, Any]:
    """Shape fields and feedback without acquiring a lock, opening a transaction or saving."""
    ctx = presentation.dependencies.ctx
    templates = presentation.templates
    current = outcome.settings.values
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
    parts, effective = save_parts(presentation, texts, conn, outcome, need, view.panels, t)
    chosen_now = {
        kind: presets.current(
            kind, current, defaults, models=outcome.settings.style.active_models()
        )
        for kind in presets.KINDS
    }
    history_data = {}
    if view.include_history(changed=outcome.changed, refresh_shell=refresh_shell):
        history = history_context(conn, defaults, t)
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
    return {
        "ok": True,
        "changed": outcome.changed,
        "changed_any": any(current[k] != defaults[k] for k in editable_keys(defaults)),
        "reload": reload,
        "message": outcome_message("saved", outcome, t, ctx.defaults_path)
        if outcome.changed
        else t("msg.settings.nothing"),
        "fields": fields,
        "effective": effective,
        "parts": parts,
        "presets": chosen_now,
        **history_data,
    }
