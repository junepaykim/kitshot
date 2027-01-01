"""Basic and Advanced settings page context, with panel-scoped readers."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import replace
from typing import Any

from kitshot.core import presets
from kitshot.core.age import PLAYER_TABLES, TABLES
from kitshot.core.job_records import Career
from kitshot.core.settings_values import FOUND, MASKED_BACKGROUNDS, Settings
from kitshot.i18n import Translator
from kitshot.persistence import photo_index
from kitshot.persistence.retention_status import cleanup_status
from kitshot.persistence.settings import folder_not_set_message
from kitshot.pipeline import settings_history
from kitshot.setup import hardware
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import (
    editable_keys,
    look_words,
    setting_field,
    settings_sections,
    settings_tabs,
)
from kitshot.web.settings_view import (
    cutout_context,
    history_revision,
    live_parts,
    role_model_context,
    tier_summary,
)
from kitshot.web.storage_view import folder_origin, storage_view

OTHER_TABLES = tuple(name for name in TABLES if name not in PLAYER_TABLES)


def _settings_card(card: hardware.Hardware | None, t: Translator) -> hardware.Hardware | None:
    """Include the experimental label where settings show the detected card's name."""
    if card and card.experimental and card.name:
        return replace(card, name=f"{card.name} ({t('hardware.experimental')})")
    return card


def folder_row(name: str, current: Settings, t: Translator) -> dict[str, str]:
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


def folders_of(
    current: Settings, t: Translator, *, folder: str | None, can_open: bool
) -> dict[str, Any]:
    return {
        "user": folder_row("user", current, t),
        "install": folder_row("install", current, t),
        "user_missing": current.paths.fm_user_dir is None,
        "not_set": folder_not_set_message(),
        "value": folder or current.paths.fm_user_dir or "",
        # Open FM27's folder and our pack folder (Phase 17k): Windows only.
        "can_open": can_open and current.paths.fm_user_dir is not None,
    }


def basic_context(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    current: Settings,
    defaults: dict[str, Any],
    career: Career | None,
    t: Translator,
    card: hardware.Hardware | None,
    changes: dict[str, Any] | None,
    errors: dict[str, str] | None,
    *,
    folder: str | None,
    err: str | None,
) -> dict[str, Any]:
    """Compose Basic from the current settings and any invalid posted values."""
    ctx = deps.ctx
    values = dict(current.values) | (changes or {})
    models = presets.effective_models(values)
    recommended = (
        hardware.recommend(card.vram_gib, models=models).name
        if card is not None and card.has_gpu
        else None
    )
    cutout = (
        cutout_context(deps, conn, current)
        if values["picture.background"] in MASKED_BACKGROUNDS
        else {}
    )
    setup = ctx.setup(current)
    return dict(
        settings=current,
        folders=folders_of(current, t, folder=folder, can_open=ctx.open_folder is not None),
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
        err=t("msg.settings.check_field") if errors else err,
        can_undo=settings_history.can_undo(conn),
        can_redo=settings_history.can_redo(conn),
    )


def advanced_context(
    deps: AppDependencies,
    conn: sqlite3.Connection,
    current: Settings,
    defaults: dict[str, Any],
    career: Career | None,
    t: Translator,
    panel: str | None,
    values: dict[str, Any] | None = None,
    errors: dict[str, str] | None = None,
    *,
    folder: str | None = None,
    held_page: int = 1,
    held_scope: str = "all",
    holds_open: bool = False,
) -> dict[str, Any]:
    """Read only the requested panel's providers, using the caller's read snapshot."""
    ctx = deps.ctx
    shown = dict(current.values) | (values or {})
    sections = settings_sections(shown, defaults, t, panel=panel)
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
            data.update(cutout_context(deps, conn, current))
    if panel in (None, "appearance"):
        data.update(look_words=look_words(), player_tables=PLAYER_TABLES, other_tables=OTHER_TABLES)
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
                held_page=held_page,
                held_scope=held_scope,
            ),
            holds_open=holds_open,
            folders=folders_of(current, t, folder=folder, can_open=ctx.open_folder is not None),
            plugin_available=ctx.portrait_plugin is not None,
            plugin_selection=selected or "",
            plugin_folder_missing=current.paths.fm_install_dir is None,
            plugin_browse=ctx.browse is not None,
        )
    if panel == "system":
        data.update(
            setup=ctx.setup(current), update=deps.update_offer(enabled=current.updates.check)
        )
    return data
