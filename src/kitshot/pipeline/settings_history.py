"""Saving settings from the UI, with undo and redo (docs/spec/app-ui.md#user-interface).

The settings page saves each change as soon as it is made; there is no Apply step. Every save
is one entry in `settings_history`: for each key it touched, the stored override before and
after (None: no override). A companion row records the values inherited at save time for
display. Undo restores the raw `before` overrides, redo the raw `after` overrides. Both
re-classify at once, as the change itself did. Pictures are never deleted by any of them.

The history is a stack. A new change drops the entries that were undone (no redo past a new
change), and only the latest HISTORY_LIMIT entries are kept.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection, Mapping
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from kitshot.core import presets
from kitshot.core.age import TABLES, WORDINGS, shift_table
from kitshot.core.cutoffs import convert_mode
from kitshot.core.settings_values import Settings
from kitshot.persistence import league_stats, publication
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import (
    SettingsError,
    SettingsInputs,
    finish_model_onboarding,
    load_settings,
    load_settings_values,
    read_model_onboarding,
    read_overrides,
    read_settings_inputs,
)
from kitshot.persistence.settings_store import write_overrides
from kitshot.pipeline.manual import CareerChanged
from kitshot.pipeline.reclassification import (
    ChangeReport,
    classify_and_plan,
    reclassify_with_report,
)

HISTORY_LIMIT = 20
_TAGGER = "render.tagger_keep_on_gpu"
_SELECT_ENTRIES = (
    "SELECT h.*, v.inherited_before, v.inherited_after FROM settings_history h "
    "LEFT JOIN settings_history_values v USING (id)"
)

_RECLASSIFY_PREFIXES = (
    "cutoffs.",
    "age.",
    "staff.",
    "no_photo.",
    "facepacks.",
    "media.",
    "outfits.",
)
_CLUB_PART_KEYS = {f"cutoffs.my_club.{part}" for part in ("first_team", "youth", "loans")}
"""Club part tiers whose Manual only option changes publication as well as classification."""


@dataclass(frozen=True, slots=True)
class Entry:
    id: int
    at: str
    label: str
    """'edit' (a field on the page), 'defaults' (every setting back to its default),
    'auto-configure' (the preset for the graphics card, hardware.py), a preset's label
    (core/presets.py) or a shift's (`shift_label`: every age of a table one year up or down)."""
    before: dict[str, Any]
    """Key to its stored override before the change; None for no override."""
    after: dict[str, Any]
    display_before: dict[str, Any]
    display_after: dict[str, Any]
    """Effective values for display. None uses the TOML default for older history entries."""
    undone: bool
    report: ChangeReport | None
    """What the change did to the groups and the queue; None when it re-classified nothing."""

    @property
    def keys(self) -> list[str]:
        return sorted(self.after)


@dataclass(frozen=True, slots=True)
class Outcome:
    """The result of a save, an undo or a redo."""

    settings: Settings
    before_values: Mapping[str, Any]
    """Effective settings at the start of the write transaction."""
    entries: tuple[Entry, ...] = ()
    """The entries saved, undone or redone; empty when nothing changed."""
    report: ChangeReport | None = None
    """What re-classifying did; None with no career yet or nothing to re-classify."""

    @property
    def changed(self) -> bool:
        return bool(self.entries)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _display_values(
    raw: dict[str, Any], inherited_json: str | None, opposite: dict[str, Any], label: str
) -> dict[str, Any]:
    inherited = json.loads(inherited_json) if inherited_json else {}
    if inherited_json is None and label == "edit" and len(raw) == len(opposite) == 1:
        # A lone boolean edit that predates snapshots passed the no-op filter in save().
        inherited = {key: not value for key, value in opposite.items() if isinstance(value, bool)}
    return {key: inherited.get(key) if value is None else value for key, value in raw.items()}


def _entry(r: sqlite3.Row) -> Entry:
    report = json.loads(r["report"]) if r["report"] else None
    before, after = json.loads(r["before"]), json.loads(r["after"])
    return Entry(
        id=r["id"],
        at=r["at"],
        label=r["label"],
        before=before,
        after=after,
        display_before=_display_values(before, r["inherited_before"], after, r["label"]),
        display_after=_display_values(after, r["inherited_after"], before, r["label"]),
        undone=bool(r["undone"]),
        report=ChangeReport.from_json(report) if report else None,
    )


def entries(conn: sqlite3.Connection, limit: int = HISTORY_LIMIT) -> list[Entry]:
    """The latest entries, newest first, undone ones included (they can be redone)."""
    rows = conn.execute(f"{_SELECT_ENTRIES} ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [_entry(r) for r in rows]


def can_undo(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM settings_history WHERE undone = 0 LIMIT 1").fetchone()
        is not None
    )


def can_redo(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute("SELECT 1 FROM settings_history WHERE undone = 1 LIMIT 1").fetchone()
        is not None
    )


def _write(conn: sqlite3.Connection, state: Mapping[str, Any]) -> None:
    """Store each key's override, or remove it where the state is None."""
    now = datetime.now(UTC).isoformat()
    write_overrides(conn, state, updated_at=now)


def changes_publication(keys: Collection[str]) -> bool:
    """Whether a settings edit, undo or redo can change the active FM pack."""
    return (
        "picture.background" in keys
        or not _CLUB_PART_KEYS.isdisjoint(keys)
        or any(k.startswith("facepacks.") for k in keys)
    )


def _reclassify(
    conn: sqlite3.Connection, settings: Settings, keys: list[str], undo: bool = False
) -> ChangeReport | None:
    reclassify = any(k.startswith(_RECLASSIFY_PREFIXES) for k in keys)
    publish = changes_publication(keys)
    if not (reclassify or publish):
        return None
    career = load_career(conn)
    if career is None:
        return None
    if publish:
        publication.mark_pending(conn)
    if not reclassify:
        return None
    if any(k.startswith("facepacks.") for k in keys):
        league_stats.refresh_photo_candidates(conn, career.id, settings.facepacks)
    # Enabling starts with the existing picture. Undoing a disable restores the pending look.
    start_outfits = "outfits.seasonal" in keys and settings.outfits.seasonal and not undo
    if any(k in keys for k in ("cutoffs.scope", "outfits.seasonal", "media.agents")):
        # A named career can be drawn from the CLI before its next save sync.
        for (other_id,) in conn.execute("SELECT id FROM careers WHERE id != ?", (career.id,)):
            classify_and_plan(conn, other_id, settings, start_outfits=start_outfits)
    return reclassify_with_report(conn, career.id, settings, start_outfits=start_outfits)


AGE_MODE_KEYS = tuple(f"age.{name}.mode" for name in TABLES)


def shift_label(table: str, delta: int) -> str:
    """How the history names a shift of a table's ages: "shift.b.-1"."""
    return f"shift.{table}.{delta:+d}"


def parse_shift_label(label: str) -> tuple[str, int] | None:
    """(table, years) from a history label, or None for any other label."""
    kind, _, rest = label.partition(".")
    table, _, delta = rest.rpartition(".")
    if kind != "shift" or table not in TABLES:
        return None
    try:
        return table, int(delta)
    except ValueError:
        return None


def shifted_ages(values: Mapping[str, Any], shifts: Mapping[str, int]) -> dict[str, Any]:
    """Every used age of each custom table in `shifts` moved by its years (All -1 / All +1,
    Phase 17l). A table in auto mode is left as it is: its ages are the spread's."""
    out: dict[str, Any] = {}
    for table, delta in shifts.items():
        if table not in TABLES:
            raise SettingsError(f"unknown age table {table!r}")
        if not delta or values.get(f"age.{table}.mode") == "auto":
            continue
        keys = {look: f"age.{table}.{look}" for look in WORDINGS}
        moved = shift_table({look: values[key] for look, key in keys.items()}, delta)
        out |= {keys[look]: age for look, age in moved.items()}
    return out


def mode_changes(
    conn: sqlite3.Connection,
    changes: Mapping[str, Any],
    current: Settings,
    inputs: SettingsInputs,
) -> dict[str, Any]:
    """The changes with each mode switch carried out (Phase 16): my league's cutoffs switched
    between Auto and Manual convert each cell from the latest save (core/cutoffs.py
    `convert_mode`); an age table switched from Auto to Custom ("manual") copies its spread
    into the looks, so the switch alone moves nobody (my club's staff since Phase 16f, every
    table since 17l). Values the changes set themselves are kept, and the other values they
    set count: a share edited in the same save is the one converted, not the share before it."""
    out = dict(changes)
    mode = changes.get("cutoffs.mode")
    switching = mode is not None and mode != current.cutoffs.mode
    to_custom = [key for key in AGE_MODE_KEYS if changes.get(key) == "manual"]
    if not switching and not to_custom:
        return out
    edits = {k: v for k, v in changes.items() if k != "cutoffs.mode" and k not in AGE_MODE_KEYS}
    basis = current
    if edits:
        try:
            basis, _ = inputs.plan_overrides(edits, current=current)
        except SettingsError:
            pass  # refused by name when the changes are stored
    if switching:
        career = load_career(conn)
        stats = league_stats.load_for_cutoffs(conn, career.id, basis) if career else {}
        converted = convert_mode(basis.cutoffs, mode, stats, no_photo=basis.existing_candidates)
        out = converted | out
    for key in to_custom:
        table = key.split(".")[1]
        if table not in basis.age.spreads:
            continue
        firsts = {wording: first for first, wording in basis.age.table(table)}
        copied = {f"age.{table}.{w}": firsts.get(w, "-") for w in WORDINGS}
        out = copied | out
    return out


def save(
    conn: sqlite3.Connection,
    changes: Mapping[str, Any],
    *,
    label: str = "edit",
    preset_keys: Collection[str] = (),
    quality_preset: str | None = None,
    defaults_path: Path | None = None,
    convert: bool = False,
    shifts: Mapping[str, int] | None = None,
    expected_career_id: int | None = None,
    observe: AbstractContextManager[None] | None = None,
) -> Outcome:
    """Store changes, re-classify, and record them as one undoable entry.

    The changes are checked together and nothing is stored unless all
    are valid: SettingsError otherwise. Values equal to the current ones are left out; a value
    equal to its default removes the override. `preset_keys` identifies settings supplied by
    a preset even when other edits share its entry. A quality_preset resolves these
    keys against the effective role models inside the write transaction. With `convert` (an edit on the page), a mode
    switch also converts the values it switches between (`mode_changes`), in the same entry.
    `shifts` moves every used age of the named custom tables by its years (`shifted_ages`),
    after the changes, in the same entry; one table's shift alone is named in the history.
    Club forms supply the career they displayed: validate it after acquiring the write lock.
    An optional observer samples state on either side of the edit under that same lock.
    """
    with transaction(conn), observe if observe is not None else nullcontext():
        if expected_career_id is not None and active_career_id(conn) != expected_career_id:
            raise CareerChanged()
        inputs = read_settings_inputs(conn, defaults_path)
        current = inputs.build()
        if quality_preset is not None:
            models = presets.effective_models(dict(current.values) | dict(changes))
            tuned = presets.quality_values(quality_preset, models=models)
            changes = dict(changes) | {k: v for k, v in tuned.items() if k in preset_keys}
        if convert:
            changes = mode_changes(conn, changes, current, inputs)
        shifts = {table: delta for table, delta in (shifts or {}).items() if delta}
        if shifts:
            if not changes and len(shifts) == 1:
                label = shift_label(*next(iter(shifts.items())))
            changes = dict(changes) | shifted_ages(dict(current.values) | dict(changes), shifts)
        keep_keys: frozenset[str] = frozenset()
        # A full Settings form also posts the unchanged player model. Only a
        # deliberate model edit (including a single-key default) settles onboarding.
        model_edit = "style.model" in changes and (
            len(changes) == 1 or changes["style.model"] != current.style.model
        )
        if model_edit:
            state = read_model_onboarding(conn)
            if state.origin == "new" and state.pending:
                keep_keys = frozenset({"style.model"})
        outcome = _record_save(
            conn, current, changes, label, inputs, preset_keys=preset_keys, keep_keys=keep_keys
        )
        if model_edit:
            finish_model_onboarding(conn, accepted=False)
        return outcome


def decide_model_onboarding(
    conn: sqlite3.Connection, model: str | None, *, defaults_path: Path | None = None
) -> Outcome:
    """Record a one-time model choice or dismissal atomically with settings history.

    Fresh installs can select any concrete model; established installs can accept
    Z-Image-Turbo only while the player model is RealVisXL. None dismisses the offer.
    The caller checks hardware before preselecting on a fresh install, and checks
    download readiness before accepting an upgrade.
    A repeated or superseded decision returns the current settings without a new entry.
    """
    with transaction(conn):
        inputs = read_settings_inputs(conn, defaults_path)
        current = inputs.build()
        state = read_model_onboarding(conn)
        if not state.pending:
            return Outcome(current, current.values)
        if model is None:
            finish_model_onboarding(conn, accepted=False)
            return Outcome(current, current.values)
        if state.origin == "upgrade" and (
            current.style.model != "realvis" or model != "zimage_turbo"
        ):
            return Outcome(current, current.values)
        outcome = _record_save(
            conn,
            current,
            {"style.model": model},
            "edit",
            inputs,
            keep_keys=frozenset({"style.model"}),
        )
        finish_model_onboarding(conn, accepted=True)
        return outcome


def save_defaults(conn: sqlite3.Connection, *, defaults_path: Path | None = None) -> Outcome:
    """Every setting the UI can change back to its default, as one undoable entry."""
    with transaction(conn):
        inputs = read_settings_inputs(conn, defaults_path)
        current = inputs.build()
        changes = {k: inputs.defaults[k] for k in current.overridden | {_TAGGER}}
        outcome = _record_save(conn, current, changes, "defaults", inputs)
        if "style.model" in changes:
            finish_model_onboarding(conn, accepted=False)
        return outcome


def _record_save(
    conn: sqlite3.Connection,
    current: Settings,
    changes: Mapping[str, Any],
    label: str,
    inputs: SettingsInputs,
    *,
    preset_keys: Collection[str] = (),
    keep_keys: frozenset[str] = frozenset(),
) -> Outcome:
    """Apply changes and record their effects inside the caller's write transaction."""
    inherit_tagger = (
        _TAGGER in preset_keys
        or label == "auto-configure"
        or presets.parse_label(label) is not None
    )
    # An unknown key is kept, so override validation refuses it by name.
    changes = {
        k: v
        for k, v in changes.items()
        if k not in current.values
        or v != current.values[k]
        or (k in keep_keys and k not in current.overridden)
        # A preset can return an explicit residency choice to inheritance even
        # when both show the same value.
        or (k in current.overridden and (label == "defaults" or (k == _TAGGER and inherit_tagger)))
    }
    if not changes:
        return Outcome(current, current.values)
    applied, writes = inputs.plan_overrides(changes, current=current, keep_keys=keep_keys)
    changed_values = {k for k in changes if current.values[k] != applied.values[k]}
    if not changed_values and current.overridden == applied.overridden:
        return Outcome(applied, current.values)
    before = inputs.raw_overrides
    _write(conn, writes)
    after = read_overrides(conn)
    # Crossing an old quality preset can also materialize the visible tagger
    # setting as a new override. Undo must remove it along with the edit.
    keys = sorted(changed_values | (before.keys() ^ after.keys()))
    if not keys:
        return Outcome(applied, current.values)
    report = _reclassify(conn, applied, keys)
    conn.execute("DELETE FROM settings_history WHERE undone = 1")
    cur = conn.execute(
        "INSERT INTO settings_history (at, label, before, after, report) VALUES (?, ?, ?, ?, ?)",
        (
            _now(),
            label,
            json.dumps({k: before.get(k) for k in keys}),
            json.dumps({k: after.get(k) for k in keys}),
            json.dumps(report.to_json()) if report else None,
        ),
    )
    inherited_before = {k: current.values[k] for k in keys if k not in before}
    inherited_after = {k: applied.values[k] for k in keys if k not in after}
    if inherited_before or inherited_after:
        conn.execute(
            "INSERT INTO settings_history_values (id, inherited_before, inherited_after)"
            " VALUES (?, ?, ?)",
            (cur.lastrowid, json.dumps(inherited_before), json.dumps(inherited_after)),
        )
    conn.execute(
        "DELETE FROM settings_history WHERE id NOT IN"
        " (SELECT id FROM settings_history ORDER BY id DESC LIMIT ?)",
        (HISTORY_LIMIT,),
    )
    row = conn.execute(f"{_SELECT_ENTRIES} WHERE id = ?", (cur.lastrowid,)).fetchone()
    return Outcome(applied, current.values, (_entry(row),), report)


def _step(
    conn: sqlite3.Connection, targets: list[sqlite3.Row], *, undo: bool, defaults_path: Path | None
) -> Outcome:
    """Put back `before` (undo) or `after` (redo) of each target, in the order given.

    Runs in the caller's transaction. The result is checked as a whole: SettingsError (and
    nothing kept) if it no longer makes valid settings, say after the defaults file changed.
    """
    if not targets:
        current = load_settings(conn, defaults_path)
        return Outcome(current, current.values)
    before_values, _, _ = load_settings_values(conn, defaults_path)
    for r in targets:
        _write(conn, json.loads(r["before"] if undo else r["after"]))
        conn.execute("UPDATE settings_history SET undone = ? WHERE id = ?", (int(undo), r["id"]))
    settings = load_settings(conn, defaults_path)
    keys = sorted({k for r in targets for k in json.loads(r["after"])})
    if "style.model" in keys:
        finish_model_onboarding(conn, accepted=False)
    report = _reclassify(conn, settings, keys, undo)
    ids = [r["id"] for r in targets]
    rows = conn.execute(
        f"{_SELECT_ENTRIES} WHERE id IN ({', '.join('?' * len(ids))})", ids
    ).fetchall()
    by_id = {r["id"]: r for r in rows}
    return Outcome(settings, before_values, tuple(_entry(by_id[i]) for i in ids), report)


def undo(
    conn: sqlite3.Connection, *, through: int | None = None, defaults_path: Path | None = None
) -> Outcome:
    """Undo the latest change; with `through`, every change back to and including that entry.

    Changes are undone newest first, so the settings return exactly to what they were before
    entry `through` was saved.
    """
    with transaction(conn):
        if through is None:
            targets = conn.execute(
                "SELECT * FROM settings_history WHERE undone = 0 ORDER BY id DESC LIMIT 1"
            ).fetchall()
        else:
            targets = conn.execute(
                "SELECT * FROM settings_history WHERE undone = 0 AND id >= ? ORDER BY id DESC",
                (through,),
            ).fetchall()
        return _step(conn, targets, undo=True, defaults_path=defaults_path)


def redo(conn: sqlite3.Connection, *, defaults_path: Path | None = None) -> Outcome:
    """Redo the change undone last (the oldest undone entry)."""
    with transaction(conn):
        targets = conn.execute(
            "SELECT * FROM settings_history WHERE undone = 1 ORDER BY id LIMIT 1"
        ).fetchall()
        return _step(conn, targets, undo=False, defaults_path=defaults_path)
