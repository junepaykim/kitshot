"""Read models for the Advanced settings page's live parts (Phase 16e, 16f, 17l): what each
cutoff cell gives in the latest save, each group's count, the leagues found, and each age
table's looks with their ages and, for staff and media, how many people have each. Shared
settings context and feedback builders also use the history and role-model presentation here.
This module handles settings forms and the remembered settings level."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kitshot.core import presets
from kitshot.core.age import TABLES, WORDINGS, age_wording, band_ages
from kitshot.core.cutoffs import (
    CELL_SCOPE,
    LEAGUE_CELLS,
    OTHER_CELLS,
    Histogram,
    ScopeStats,
    cut_for_share,
    share_at_or_above,
    share_text,
    split_cell,
)
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.i18n import Translator
from kitshot.persistence import db, league_stats, masks
from kitshot.persistence.league_stats import FoundLeague
from kitshot.persistence.settings import SettingsError, load_defaults
from kitshot.pipeline import settings_history
from kitshot.pipeline.reclassification import scope_tier_counts
from kitshot.setup.models import ConfiguredModelsStatus, cutout_download_token, gigabytes
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import TABS, change_lines, is_age_mode
from kitshot.web.live import selection_revision
from kitshot.web.messages import report_summary, sentence

RELOAD_PREFIXES = ("display.", "cutoffs.mode")
"""Settings whose change redraws the page: its language or theme, or which fields it shows; an
age table's mode too (`reloads`)."""
SHIFT_PREFIX = "shift.age."
"""A posted "shift.age.<table>" moves every used age of that table by its whole years (All -1 /
All +1, Phase 17l)."""
SHIFT_LIMIT = 100
LEVEL_FILE = "settings-level"
"""A file in the data folder: the level the Settings link opens, the one last shown (Phase 12g,
user 2026-11-17). Not a setting, so it is neither on the page nor in the undo history; a file
because the desktop window keeps no browser storage between runs."""
LEVELS = ("basic", "advanced")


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


OFF_SCOPES = ("league", "above", "below")
"""The scopes whose cells are shown turned off when the latest sync did not find them: my league
(unknown, or its seasons conflict) and the leagues above and below it."""
NONE = "–"
"""What a live value shows before any save is synced, or beside a cell switched off."""


@dataclass(frozen=True, slots=True)
class CutoffView:
    effective: dict[str, str]
    """Setting key to its value in the latest save, in grey beside the field: a share's cut
    ("≈ CA 84+", "CA/PA hidden" while they are hidden), a number's share ("≈ top 12%"), "No
    players" where its scope has no candidates; NONE before a sync or for a cell switched off."""
    leagues: list[FoundLeague] = field(default_factory=list)
    synced: bool = False
    off: tuple[str, ...] = ()
    """The scopes of OFF_SCOPES the latest sync did not find: their cells (and Light switch) are
    shown turned off, as their rules pick nobody."""


def tier_summary(
    conn: sqlite3.Connection, career_id: int | None, settings: Settings
) -> dict[str, Any]:
    """Saved counts and the alternatives shown immediately when the user picks a scope."""
    revision = selection_revision(conn, career_id)
    estimates = scope_tier_counts(conn, career_id, settings) if career_id is not None else {}
    return {
        "counts": estimates.get(settings.cutoffs.scope),
        "scope_counts": estimates,
        "selection_rev": revision,
    }


def effective_texts(
    settings: Settings, stats: dict[str, ScopeStats], t: Translator
) -> dict[str, str]:
    """Every cutoff cell's live value as text, by setting key. A cell switched off shows NONE;
    one whose scope has no candidates in the latest save says so. A share's cut is a CA or PA:
    while they are hidden (display.hide_abilities) the cell says they are hidden instead."""
    no_photo = settings.existing_candidates
    hide = settings.display.hide_abilities
    out: dict[str, str] = {}

    def candidates(scope: str, cell: str) -> Histogram | None:
        """The cell's candidates in the latest save; None if its scope has none."""
        if scope not in stats:
            return None
        _, attribute = split_cell(cell)
        found = stats[scope].candidates(attribute, no_photo)
        return found if found.total else None

    def cut_text(scope: str, cell: str, share: float | None) -> str:
        if share is None:
            return NONE
        found = candidates(scope, cell)
        if found is None:
            return t("cutoffs.effective.no_players")
        if hide:
            return t("cutoffs.effective.hidden")
        cut = cut_for_share(found, share)
        if cut is None:
            return NONE
        _, attribute = split_cell(cell)
        return t("cutoffs.effective.value", name=attribute.upper(), value=cut)

    def share_of(cell: str, number: int | None) -> str:
        """A Manual number's share of my league: a typed number, so shown with CA/PA hidden."""
        if number is None:
            return NONE
        found = candidates("league", cell)
        if found is None:
            return t("cutoffs.effective.no_players")
        share = share_at_or_above(found, number)
        return NONE if share is None else t("cutoffs.effective.share", share=share_text(share))

    for cell in LEAGUE_CELLS:
        out[f"cutoffs.share.{cell}"] = cut_text("league", cell, settings.cutoffs.share.get(cell))
        out[f"cutoffs.manual.{cell}"] = share_of(cell, settings.cutoffs.manual.get(cell))
    for cell in OTHER_CELLS:
        out[f"cutoffs.share.{cell}"] = cut_text(
            CELL_SCOPE[cell], cell, settings.cutoffs.share.get(cell)
        )
    return out


def cutoff_view(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int | None,
    t: Translator,
    *,
    include_leagues: bool = True,
) -> CutoffView:
    if career_id is None:
        keys = [f"cutoffs.{k}.{c}" for k in ("share", "manual") for c in LEAGUE_CELLS]
        keys += [f"cutoffs.share.{c}" for c in OTHER_CELLS]
        return CutoffView(dict.fromkeys(keys, NONE))
    stats = league_stats.load_for_cutoffs(conn, career_id, settings)
    return CutoffView(
        effective_texts(settings, stats, t),
        league_stats.found_leagues(conn, career_id) if include_leagues else [],
        synced=True,
        off=tuple(scope for scope in OFF_SCOPES if scope not in stats),
    )


COUNTED_TABLES = ("staff", "media")
"""The tables whose looks show how many people have each now (staff since Phase 16f)."""


@dataclass(frozen=True, slots=True)
class LookCell:
    """One look in one age table."""

    look: str
    used: bool
    first: int | None
    """The first age; None: "and under" (or not used)."""
    last: int | None
    """The last age; None: "and over" (or not used)."""
    count: int | None
    """People with this look now: staff and media only, None before any sync."""


@dataclass(frozen=True, slots=True)
class AgeColumn:
    """An age table as the Appearance tab shows it: every look W01-W12, in order."""

    table: str
    auto: bool
    """Its looks are the spread (Auto); greyed, with the spread's inputs above them."""
    cells: dict[str, LookCell]
    counted: bool


def _counts(
    conn: sqlite3.Connection, settings: Settings, career_id: int, table: str
) -> dict[str, int]:
    """How many people of a counted table have each look now: my club's staff, or the
    media, club contacts, agents and intermediaries who get a picture (in a group)."""
    if table == "staff":
        rows = conn.execute(
            "SELECT age, 'a' AS grp, 1 AS mine FROM players INDEXED BY players_present_staff"
            " WHERE career_id = ? AND present = 1"
            " AND is_staff = 1 AND at_my_club = 1",
            (career_id,),
        )
    else:
        rows = conn.execute(
            "SELECT age, group_name AS grp, at_my_club AS mine FROM players WHERE career_id = ?"
            " AND present = 1 AND media_role IS NOT NULL AND group_name IS NOT NULL",
            (career_id,),
        )
    counts: dict[str, int] = {}
    for age, group, mine in rows:
        look = age_wording(
            age, group, bool(mine), settings.age, staff=table == "staff", media=table == "media"
        )
        if look is not None:
            counts[look] = counts.get(look, 0) + 1
    return counts


def age_columns(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int | None,
    *,
    tables: tuple[str, ...] = TABLES,
) -> dict[str, AgeColumn]:
    """Every age table by name, each look with its ages; staff and media with their counts."""
    out = {}
    for table in tables:
        counted = table in COUNTED_TABLES
        counts = _counts(conn, settings, career_id, table) if counted and career_id else None
        ages = {look: (first, last) for look, first, last in band_ages(settings.age.table(table))}
        cells = {}
        for look in WORDINGS:
            first, last = ages.get(look, (None, None))
            cells[look] = LookCell(
                look,
                look in ages,
                first,
                last,
                None if counts is None else counts.get(look, 0),
            )
        out[table] = AgeColumn(table, table in settings.age.spreads, cells, counted)
    return out


def range_text(cell: LookCell, t: Translator) -> str:
    """A look's ages for people: "29–33", "28 and under", "Not used"."""
    if not cell.used:
        return t("ages.not_used")
    if cell.first is None and cell.last is None:
        return t("ages.any")
    if cell.first is None:
        return t("ages.and_under", age=cell.last)
    if cell.last is None:
        return t("ages.and_over", age=cell.first)
    if cell.first == cell.last:
        return str(cell.first)
    return f"{cell.first}–{cell.last}"


def age_texts(columns: dict[str, AgeColumn], t: Translator) -> dict[str, str]:
    """The live texts of the age tables, by the `data-effective` name the page gives them: each
    look's ages ("ages.b.W04") and, for staff and media, its count ("ages.staff.W04.n")."""
    out = {}
    for table, column in columns.items():
        for look, cell in column.cells.items():
            out[f"ages.{table}.{look}"] = range_text(cell, t)
            if column.counted:
                count = cell.count
                out[f"ages.{table}.{look}.n"] = (
                    NONE if count is None else t("ages.count", count=count)
                )
    return out


ROLE_MODEL_SETTINGS = frozenset({"style.model", "style.staff_model", "style.journalist_model"})
ROLE_MODEL_TARGETS = frozenset(
    {"staff.enabled", "media.press_officers", "media.journalists", "media.agents"}
)
_SELECTION = ("cutoffs.", "staff.", "no_photo.", "facepacks.", "media.")
# Families read by generation, the desktop or the next sync, outside the feedback readers.
_DISPLAY_INDEPENDENT = (
    "body.",
    "database_ids.",
    "eligibility.",
    "groups.",
    "my_club.",
    "newgen.",
    "notifications.",
    "outfits.",
    "personality.",
    "picture.",
    "reference.",
    "render.",
    "schedule.",
    "style.",
    "updates.",
)


@dataclass(frozen=True, slots=True)
class SaveFeedback:
    tiers: bool
    cutoffs: bool
    everywhere: bool
    age_tables: tuple[str, ...]
    roles: bool
    storage: bool


def affected_feedback(keys: set[str], *, moved: bool, force_refresh: bool = False) -> SaveFeedback:
    """Dependencies of the displayed values. Unknown families take the full refresh path."""
    all_parts = "display.language" in keys or any(
        not key.startswith((*_DISPLAY_INDEPENDENT, *_SELECTION, "age."))
        and key not in {"display.theme", "display.hide_abilities", "display.language"}
        for key in keys
    )
    storage = all_parts or not keys.isdisjoint(ROLE_MODEL_SETTINGS | {"picture.background"})
    all_parts = all_parts or force_refresh
    selection = any(key.startswith(_SELECTION) for key in keys)
    tiers = all_parts or selection or moved
    cutoffs = (
        all_parts
        or "display.hide_abilities" in keys
        or any(
            key.startswith(("cutoffs.share.", "cutoffs.manual.", "facepacks.", "no_photo."))
            or key in {"cutoffs.mode", "cutoffs.league_max_age"}
            for key in keys
        )
    )
    return SaveFeedback(
        tiers=tiers,
        cutoffs=cutoffs,
        everywhere=all_parts or any(k.startswith("cutoffs.everywhere.") for k in keys),
        age_tables=tuple(
            table
            for table in TABLES
            if all_parts
            or (moved and table == "media")
            or any(k.startswith(f"age.{table}.") for k in keys)
        ),
        roles=all_parts or not keys.isdisjoint(ROLE_MODEL_SETTINGS | ROLE_MODEL_TARGETS),
        storage=storage,
    )


@dataclass(frozen=True, slots=True)
class SaveResponseView:
    """Response negotiation for current and headerless settings clients."""

    basic: bool
    legacy: bool
    panels: frozenset[str]

    @classmethod
    def from_headers(cls, headers: Mapping[str, str]) -> SaveResponseView:
        view = headers.get("X-Settings-View")
        basic = view == "basic"
        panels = frozenset({"basic"} if basic else TABS)
        hinted = frozenset(headers.get("X-Settings-Panels", "").split(","))
        if view == "advanced" and hinted <= panels:
            panels = hinted
        return cls(basic, view not in ("basic", "advanced"), panels)

    def feedback(self, touched: set[str], committed: set[str], *, moved: bool) -> SaveFeedback:
        # Older scripts discard previews on every edit except the appearance modes.
        # Keep their full refresh even when the posted values were already committed.
        force_refresh = self.legacy and not (
            touched and touched <= {"style.palette_mode", "style.face_realism"}
        )
        return affected_feedback(
            touched if self.legacy else committed, moved=moved, force_refresh=force_refresh
        )

    def include_history(self, *, changed: bool, refresh_shell: bool) -> bool:
        return not self.basic and (self.legacy or changed or refresh_shell)


def live_parts(
    conn: sqlite3.Connection,
    settings: Settings,
    career_id: int | None,
    t: Translator,
    before: dict[str, int] | None = None,
    *,
    panel: str | None = None,
) -> dict[str, Any]:
    """Build the views used by this panel, or both sets for a full page."""
    data: dict[str, Any] = {}
    if panel in (None, "cutoffs"):
        data.update(
            cutoffs=cutoff_view(conn, settings, career_id, t),
            **tier_summary(conn, career_id, settings),
            counts_before={g: before[g] for g in ("a", "b", "c")} if before else None,
        )
    if panel in (None, "appearance"):
        ages = age_columns(conn, settings, career_id)
        data.update(ages=ages, age_texts=age_texts(ages, t))
    return data


def cutout_context(
    deps: AppDependencies, conn: sqlite3.Connection, current: Settings
) -> dict[str, Any]:
    ctx = deps.ctx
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


def outcome_message(
    verb: str, outcome: settings_history.Outcome, t: Translator, defaults_path: Path | None
) -> str:
    """ "Saved: Group A · CA above 155 → 150. A 52 → 60; queue: 8 queued." and the like.
    `verb` is saved, undone or redone. A preset is named, not listed key by key."""
    defaults = load_defaults(defaults_path)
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


def history_context(
    conn: sqlite3.Connection, defaults: dict[str, Any], t: Translator
) -> dict[str, Any]:
    """Format history from the caller's snapshot and native defaults."""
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


def history_revision(conn: sqlite3.Connection) -> str:
    # Entries are append-only apart from Undo/Redo and dropping the redo branch.
    latest, done = conn.execute(
        "SELECT MAX(id), MAX(CASE WHEN undone=0 THEN id END) FROM settings_history"
    ).fetchone()
    return f"{latest or 0}-{done or 0}"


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
        "missing_role_models": ", ".join(IMAGE_MODELS[key].name for key in status.missing_models),
        "missing_role_model_size": gigabytes(status.missing_bytes),
    }
