"""Settings saved from the UI as they are made, with undo and redo (settings_history.py)."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from io import StringIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import MANUAL, MY_CLUB, NEWGEN, RIVAL, media_person, player, snapshot, staff_member
from support.config import write_config as write_test_config

from kitshot.cli import main
from kitshot.core.job_records import JobFilter
from kitshot.core.presets import QUALITY
from kitshot.core.records import Snapshot
from kitshot.persistence import db, jobs, publication, settings, sheet_store
from kitshot.persistence.settings import (
    SettingsError,
    load_settings,
    local_path,
    read_overrides,
    set_override,
    set_overrides,
)
from kitshot.pipeline import manual
from kitshot.pipeline import settings_history as history
from kitshot.pipeline.publish import config_xml, pack_dir, write_config
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.sync_operation import execute_sync
from kitshot.runtime.contracts import SYNCED, SyncRequest
from kitshot.setup.folder_setup import write_local_path
from kitshot.setup.model_catalog import files_for

RIVAL_C = NEWGEN + 3  # my league, CA 120: group C until C's bar passes 120


def a_bar(conn: sqlite3.Connection) -> int:
    return load_settings(conn).cutoffs.everywhere["a_ca"]


def test_a_save_is_stored_and_recorded(conn: sqlite3.Connection) -> None:
    out = history.save(conn, {"cutoffs.everywhere.a_ca": 150})
    assert out.changed and a_bar(conn) == 150
    (entry,) = out.entries
    assert entry.before == {"cutoffs.everywhere.a_ca": None}  # no override: the default applied
    assert entry.after == {"cutoffs.everywhere.a_ca": 150}
    assert entry.label == "edit" and not entry.undone
    assert history.entries(conn) == [entry]
    assert out.report is None  # no career yet: nothing to re-classify


def test_theme_save_reads_one_locked_configuration_and_preserves_stale_rows(
    conn: sqlite3.Connection, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = tmp_path / "defaults.toml"
    config.write_bytes(settings.DEFAULTS_PATH.read_bytes())
    conn.execute(
        "INSERT INTO settings (key, value, updated_at) VALUES ('legacy.key', 'true', 'old')"
    )
    detected: list[str] = []

    def detect(key: str) -> None:
        assert conn.in_transaction
        detected.append(key)

    load = Mock(wraps=settings._load_defaults)
    build = Mock(wraps=settings.build_settings)
    monkeypatch.setattr(settings, "_load_defaults", load)
    monkeypatch.setattr(settings, "build_settings", build)
    monkeypatch.setattr(settings, "detect_folder", detect)
    sql: list[str] = []
    conn.set_trace_callback(sql.append)
    with pytest.warns(
        UserWarning, match=r"ignoring stored setting: unknown setting 'legacy.key'"
    ) as warnings:
        out = history.save(conn, {"display.theme": "dark"}, defaults_path=config)
    conn.set_trace_callback(None)

    assert len(warnings) == 1
    assert load.call_count == 1 and build.call_count == 2
    assert detected == list(settings.DETECTED_KEYS)
    assert sql.count("SELECT key, value FROM settings") == 2
    assert out.entries[0].before == {"display.theme": None}
    assert out.entries[0].display_before == {"display.theme": "auto"}
    assert out.entries[0].after == {"display.theme": "dark"}
    assert read_overrides(conn) == {"legacy.key": True, "display.theme": "dark"}


@pytest.mark.parametrize(
    "old,new,shown_before", [(None, True, False), (True, None, True), (False, None, False)]
)
def test_a_legacy_single_toggle_recovers_its_missing_display_value(
    conn: sqlite3.Connection, old: bool | None, new: bool | None, shown_before: bool
) -> None:
    key = "render.tagger_keep_on_gpu"
    conn.execute(
        "INSERT INTO settings_history (at, label, before, after) VALUES ('then', 'edit', ?, ?)",
        (json.dumps({key: old}), json.dumps({key: new})),
    )
    (entry,) = history.entries(conn)
    assert entry.before == {key: old} and entry.after == {key: new}
    assert entry.display_before == {key: shown_before}
    assert entry.display_after == {key: not shown_before}


def test_values_already_in_force_are_not_a_change(conn: sqlite3.Connection) -> None:
    out = history.save(conn, {"cutoffs.everywhere.a_ca": 165})  # the default
    assert not out.changed and history.entries(conn) == []
    assert read_overrides(conn) == {}


def test_unchanged_quality_edit_preserves_explicit_tagger_and_redo(
    conn: sqlite3.Connection,
) -> None:
    tagger = "render.tagger_keep_on_gpu"
    low = QUALITY["low"]
    set_overrides(conn, low)
    set_override(conn, tagger, False)
    history.save(conn, {tagger: True})
    undone = history.undo(conn)
    assert read_overrides(conn)[tagger] is False
    raw = list(conn.execute("SELECT * FROM settings ORDER BY key"))

    saved = history.save(conn, low, label="edit")

    assert not saved.changed
    assert list(conn.execute("SELECT * FROM settings ORDER BY key")) == raw
    assert history.entries(conn) == list(undone.entries)
    assert history.redo(conn).settings.render.tagger_keep_on_gpu is True


def test_reapplying_preset_that_requires_an_explicit_tagger_keeps_redo(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    config_file.write_text(
        config_file.read_text(encoding="utf-8").replace(
            "tagger_keep_on_gpu = true", "tagger_keep_on_gpu = false"
        ),
        encoding="utf-8",
    )
    options = {"label": "preset.quality.high", "defaults_path": config_file}
    history.save(conn, QUALITY["high"], **options)
    assert read_overrides(conn)["render.tagger_keep_on_gpu"] is True
    history.save(conn, {"display.theme": "dark"}, defaults_path=config_file)
    undone = history.undo(conn, defaults_path=config_file)
    raw = list(conn.execute("SELECT * FROM settings ORDER BY key"))
    recent = history.entries(conn)

    assert not history.save(conn, QUALITY["high"], **options).changed
    assert list(conn.execute("SELECT * FROM settings ORDER BY key")) == raw
    assert history.entries(conn) == recent and history.can_redo(conn)
    assert history.redo(conn, defaults_path=config_file).entries[0].id == undone.entries[0].id


def test_an_invalid_change_stores_nothing(conn: sqlite3.Connection) -> None:
    with pytest.raises(SettingsError):
        history.save(conn, {"cutoffs.everywhere.a_ca": 150, "groups.b.candidates": 0})
    with pytest.raises(SettingsError, match="unknown setting"):
        history.save(conn, {"groups.d.ca_above": 1})
    assert read_overrides(conn) == {} and history.entries(conn) == []


def test_undo_and_redo_walk_the_history(conn: sqlite3.Connection) -> None:
    history.save(conn, {"cutoffs.everywhere.a_ca": 150})
    history.save(conn, {"cutoffs.everywhere.a_ca": 140, "cutoffs.everywhere.a_pa": 160})
    assert history.can_undo(conn) and not history.can_redo(conn)

    out = history.undo(conn)
    assert out.before_values["cutoffs.everywhere.a_ca"] == 140
    assert [e.after for e in out.entries] == [
        {"cutoffs.everywhere.a_ca": 140, "cutoffs.everywhere.a_pa": 160}
    ]
    assert a_bar(conn) == 150 and load_settings(conn).cutoffs.everywhere["a_pa"] == 180
    assert "cutoffs.everywhere.a_pa" not in read_overrides(
        conn
    )  # back to the default, not 180 stored
    assert history.can_redo(conn)

    history.undo(conn)
    assert read_overrides(conn) == {} and not history.can_undo(conn)
    assert not history.undo(conn).changed  # nothing left to undo

    assert history.redo(conn).before_values["cutoffs.everywhere.a_ca"] == 165
    assert a_bar(conn) == 150
    history.redo(conn)
    assert a_bar(conn) == 140 and not history.can_redo(conn)
    assert not history.redo(conn).changed


def test_history_restores_explicit_overrides_even_when_defaults_change(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    key = "cutoffs.everywhere.a_ca"
    set_override(conn, key, 165, config_file)
    history.save(conn, {key: 150}, defaults_path=config_file)

    history.undo(conn, defaults_path=config_file)
    assert read_overrides(conn) == {key: 165}  # Keep an explicitly stored default.

    text = config_file.read_text(encoding="utf-8")
    assert text.count("a_ca = 165") == 1
    config_file.write_text(text.replace("a_ca = 165", "a_ca = 150"), encoding="utf-8")
    history.redo(conn, defaults_path=config_file)
    assert read_overrides(conn) == {key: 150}  # Redo must not normalize through new defaults.
    history.undo(conn, defaults_path=config_file)
    assert read_overrides(conn) == {key: 165}


def test_undo_repairs_an_override_invalidated_by_changed_defaults(
    conn: sqlite3.Connection, config_file: Path
) -> None:
    short, tall = "body.short_below_cm", "body.tall_from_cm"
    history.save(conn, {short: 188}, defaults_path=config_file)
    text = config_file.read_text(encoding="utf-8")
    config_file.write_text(
        text.replace("tall_from_cm = 191", "tall_from_cm = 185"), encoding="utf-8"
    )
    with pytest.raises(SettingsError, match="short_below_cm"):
        load_settings(conn, config_file)

    undone = history.undo(conn, defaults_path=config_file)
    assert (undone.before_values[short], undone.before_values[tall]) == (188, 185)
    assert (undone.settings.values[short], undone.settings.values[tall]) == (174, 185)
    assert undone.entries[0].undone and read_overrides(conn) == {}

    with pytest.raises(SettingsError, match="short_below_cm"):
        history.redo(conn, defaults_path=config_file)
    assert history.can_redo(conn) and read_overrides(conn) == {}


@pytest.mark.parametrize("action", ["save", "undo"])
def test_failed_reclassification_rolls_back_override_writes_and_history(
    conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch, action: str
) -> None:
    history.save(conn, {"cutoffs.everywhere.a_ca": 150})
    history.save(conn, {"cutoffs.everywhere.a_ca": 140, "cutoffs.everywhere.a_pa": 160})
    before = list(conn.execute("SELECT * FROM settings ORDER BY key"))
    entries = history.entries(conn)

    def fail(*args: object) -> None:
        raise RuntimeError("reclassification failed")

    monkeypatch.setattr(history, "_reclassify", fail)
    with pytest.raises(RuntimeError, match="reclassification failed"):
        if action == "save":
            history.save(conn, {"cutoffs.everywhere.a_ca": 145})
        else:
            history.undo(conn)

    assert list(conn.execute("SELECT * FROM settings ORDER BY key")) == before
    assert history.entries(conn) == entries


def test_undo_back_to_an_entry_undoes_every_later_change(conn: sqlite3.Connection) -> None:
    first = history.save(conn, {"cutoffs.everywhere.a_ca": 150}).entries[0]
    history.save(conn, {"cutoffs.everywhere.b_ca": 135})
    history.save(conn, {"cutoffs.everywhere.a_ca": 145})
    out = history.undo(conn, through=first.id)
    assert len(out.entries) == 3 and all(e.undone for e in history.entries(conn))
    assert read_overrides(conn) == {}
    # Redo brings them back one at a time, oldest first.
    history.redo(conn)
    assert read_overrides(conn) == {"cutoffs.everywhere.a_ca": 150}


def test_a_new_change_drops_what_was_undone(conn: sqlite3.Connection) -> None:
    history.save(conn, {"cutoffs.everywhere.a_ca": 150})
    history.save(conn, {"cutoffs.everywhere.a_ca": 140})
    history.undo(conn)
    history.save(conn, {"cutoffs.everywhere.a_pa": 165})
    assert not history.can_redo(conn)
    assert [e.after for e in history.entries(conn)] == [
        {"cutoffs.everywhere.a_pa": 165},
        {"cutoffs.everywhere.a_ca": 150},
    ]


def test_only_the_latest_entries_are_kept(conn: sqlite3.Connection) -> None:
    for n in range(history.HISTORY_LIMIT + 5):
        history.save(conn, {"cutoffs.everywhere.a_ca": 100 + n})
    entries = history.entries(conn, limit=100)
    assert len(entries) == history.HISTORY_LIMIT
    assert entries[0].after == {"cutoffs.everywhere.a_ca": 100 + history.HISTORY_LIMIT + 4}


def test_reset_to_defaults_is_one_undoable_change(conn: sqlite3.Connection) -> None:
    history.save(conn, {"cutoffs.everywhere.a_ca": 150})
    history.save(conn, {"personality.weight": 1, "staff.enabled": False})
    out = history.save_defaults(conn)
    (entry,) = out.entries
    assert entry.label == "defaults" and read_overrides(conn) == {}
    assert set(entry.keys) == {"cutoffs.everywhere.a_ca", "personality.weight", "staff.enabled"}
    history.undo(conn)
    assert read_overrides(conn) == {
        "cutoffs.everywhere.a_ca": 150,
        "personality.weight": 1,
        "staff.enabled": False,
    }
    history.redo(conn)
    assert read_overrides(conn) == {}
    assert not history.save_defaults(conn).changed  # already all defaults


def test_reset_includes_preset_committed_before_write_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "settings.db"
    preset = QUALITY["low"]
    tagger = "render.tagger_keep_on_gpu"
    load_defaults = settings._load_defaults

    @contextmanager
    def transaction_after_preset(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
        with closing(db.connect(path)) as editor, monkeypatch.context() as editor_patch:
            editor_patch.setattr(settings, "_load_defaults", load_defaults)
            set_overrides(editor, preset)
        with db.transaction(conn) as locked:
            yield locked

    with closing(db.connect(path)) as conn:

        def load_locked_defaults(path: Path | None) -> object:
            assert conn.in_transaction
            return load_defaults(path)

        tracked_load = Mock(side_effect=load_locked_defaults)
        with monkeypatch.context() as patch:
            patch.setattr(history, "transaction", transaction_after_preset)
            patch.setattr(settings, "_load_defaults", tracked_load)
            reset = history.save_defaults(conn)
        tracked_load.assert_called_once_with(None)
        assert read_overrides(conn) == {}
        assert reset.entries[0].label == "defaults"
        assert reset.settings.render.tagger_keep_on_gpu is True
        assert tagger not in reset.settings.overridden
        restored = history.undo(conn).settings
        assert {key: restored.values[key] for key in preset} == preset
        assert tagger not in restored.overridden


def test_changes_reclassify_and_say_what_they_did(conn: sqlite3.Connection) -> None:
    set_overrides(conn, MANUAL)  # my league's cutoffs as numbers, not shares
    settings = load_settings(conn)
    run_sync(conn, snapshot([player(RIVAL_C, ca=120, pa=125, club_id=RIVAL)]), settings,
             save_file="career.fm")  # fmt: skip
    queued = "SELECT COUNT(*) FROM jobs WHERE status = 'queued' AND unique_id = ?"
    assert conn.execute(queued, (RIVAL_C,)).fetchone()[0] == 1

    out = history.save(conn, {"cutoffs.manual.c_ca": 126})
    assert out.report is not None and out.report.summary() == "C 1 → 0; queue: 1 cancelled"
    assert conn.execute(queued, (RIVAL_C,)).fetchone()[0] == 0
    assert history.entries(conn)[0].report == out.report  # kept with the entry

    undone = history.undo(conn)
    assert undone.report is not None and undone.report.summary() == "C 0 → 1; queue: 1 queued"
    assert conn.execute(queued, (RIVAL_C,)).fetchone()[0] == 1


def test_history_reads_a_report_written_before_the_reclassification_move(
    conn: sqlite3.Connection,
) -> None:
    stored = """{
        "before": {"a": 0, "b": 0, "c": 0, "tracked": 0},
        "after": {"a": 0, "b": 1, "c": 0, "tracked": 0},
        "enqueue": [["initial", "b", 1]], "updated": 0, "cancelled": 0, "changed_total": 1,
        "changes": [{"unique_id": 123, "name": "Player 123", "club": null, "ca": 135, "pa": null,
                     "before": null, "after": "b", "tracked_before": false, "tracked_after": false,
                     "reasons": ["CA 135 > 130"]}]
    }"""
    conn.execute(
        "INSERT INTO settings_history (at, label, before, after, report)"
        " VALUES ('now', 'edit', ?, ?, ?)",
        ('{"cutoffs.everywhere.b_ca":null}', '{"cutoffs.everywhere.b_ca":130}', stored),
    )

    (entry,) = history.entries(conn)
    assert entry.report is not None
    assert entry.report.enqueue == {("initial", "b"): 1}
    assert entry.report.changes[0].reasons == ("CA 135 > 130",)
    assert entry.report.to_json() == json.loads(stored)


def test_settings_the_rules_do_not_read_are_saved_without_reclassifying(
    conn: sqlite3.Connection,
) -> None:
    run_sync(conn, snapshot([]), load_settings(conn), save_file="career.fm")
    out = history.save(conn, {"schedule.poll_seconds": 30})
    assert out.changed and out.report is None
    assert history.save(conn, {"staff.enabled": False}).report is not None
    assert history.save(conn, {"staff.include_human_manager": False}).report is not None
    assert history.save(conn, {"no_photo.enabled": True}).report is not None


def test_palette_mode_defaults_and_survives_restart(tmp_path: Path, config_file: Path) -> None:
    key = "style.palette_mode"
    path = tmp_path / "settings.db"
    with closing(db.connect(path)) as conn:
        assert load_settings(conn, config_file).style.palette_mode == "faithful"
        set_override(conn, "style.model", "realvis", config_file)

    # A customized defaults file and an existing settings store can both predate this choice.
    old = config_file.read_text(encoding="utf-8").replace('palette_mode = "faithful"\n', "")
    config_file.write_text(old, encoding="utf-8")
    with closing(db.connect(path)) as conn:
        assert read_overrides(conn) == {"style.model": "realvis"}
        assert load_settings(conn, config_file).style.palette_mode == "faithful"
        history.save(conn, {key: "free"}, defaults_path=config_file)
    with closing(db.connect(path)) as conn:
        assert load_settings(conn, config_file).style.palette_mode == "free"
        assert (
            history.undo(conn, defaults_path=config_file).settings.style.palette_mode == "faithful"
        )


@pytest.mark.parametrize("invalid", ["unknown", 1, None])
def test_invalid_palette_mode_is_rejected_on_write_and_load(
    conn: sqlite3.Connection, invalid: object
) -> None:
    key = "style.palette_mode"
    with pytest.raises(SettingsError, match=key):
        history.save(conn, {key: invalid})
    assert read_overrides(conn) == {} and history.entries(conn) == []

    conn.execute(
        "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, 'now')",
        (key, json.dumps(invalid)),
    )
    with pytest.raises(SettingsError, match=key):
        load_settings(conn)


def test_palette_mode_changes_only_settings_and_their_history(conn: sqlite3.Connection) -> None:
    run_sync(conn, snapshot([player(NEWGEN)]), load_settings(conn), save_file="career.fm")
    key = "style.palette_mode"
    tables: set[str] = set()
    accesses = (
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_INSERT,
        sqlite3.SQLITE_UPDATE,
        sqlite3.SQLITE_DELETE,
    )

    def track_access(action: int, table: str | None, *unused: object) -> int:
        if action in accesses and table:
            tables.add(table)
        return sqlite3.SQLITE_OK

    conn.set_authorizer(track_access)
    try:
        saved = history.save(conn, {key: "stylized"}, convert=True)
        (entry,) = saved.entries
        assert saved.report is None
        assert entry.display_before == {key: "faithful"}
        assert entry.display_after == {key: "stylized"}
        assert history.undo(conn).settings.style.palette_mode == "faithful"
        assert history.redo(conn).settings.style.palette_mode == "stylized"
        reset = history.save_defaults(conn)
        assert reset.settings.style.palette_mode == "faithful" and key not in read_overrides(conn)
        assert history.undo(conn).settings.style.palette_mode == "stylized"
    finally:
        conn.set_authorizer(None)

    # Any roster scan, job/identity change or publication request would access another table.
    assert tables == {"settings", "settings_history", "settings_history_values"}


def test_legacy_animagine_override_gender_history_and_prompt_survive(tmp_path: Path) -> None:
    path = tmp_path / "settings.db"
    old_settings = {"style.model": "animagine", "style.gender": "woman"}
    with closing(db.connect(path)) as conn:
        drawn_at(conn, 17, "W02")
        conn.execute(
            "UPDATE images SET model = 'cagliostrolab/animagine-xl-4.0',"
            " prompt = '1girl, solo, sportswear', negative_prompt = '1boy', seed = 521"
        )
        image = tuple(conn.execute("SELECT * FROM images WHERE is_current = 1").fetchone())
        conn.executemany(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, 'then')",
            [(key, json.dumps(value)) for key, value in old_settings.items()],
        )
        conn.execute(
            "INSERT INTO settings_history (at, label, before, after) VALUES ('then', 'edit', ?, ?)",
            (json.dumps({"style.gender": "man"}), json.dumps({"style.gender": "woman"})),
        )

    # Load the legacy database with current RealVis defaults.
    config_file = write_test_config(tmp_path, style=True)
    with closing(db.connect(path)) as conn:
        style = load_settings(conn, config_file).style
        assert style.role_models() == ("animagine", "animagine", "animagine")
        assert (style.staff_model, style.journalist_model) == ("same", "same")
        assert {file.repo for key in style.active_models() for file in files_for(key)} == {
            "cagliostrolab/animagine-xl-4.0",
            "h94/IP-Adapter",
            "SmilingWolf/wd-eva02-large-tagger-v3",
        }
        assert (style.player_gender, style.staff_gender) == ("female", "female")

        undone = history.undo(conn, defaults_path=config_file).settings.style
        assert (undone.player_gender, undone.staff_gender) == ("male", "male")
        redone = history.redo(conn, defaults_path=config_file).settings.style
        assert redone == style
        assert read_overrides(conn) == {
            "style.model": "animagine",
            "style.player_gender": "female",
            "style.staff_gender": "female",
        }
        assert tuple(conn.execute("SELECT * FROM images WHERE is_current = 1").fetchone()) == image


@pytest.mark.parametrize("actual_defaults", [False, True], ids=["fixture", "actual"])
def test_role_model_history_preserves_raw_values_and_portrait_state(
    conn: sqlite3.Connection, tmp_path: Path, actual_defaults: bool
) -> None:
    config_file = write_test_config(tmp_path, style=actual_defaults)
    start = load_settings(conn, config_file)
    primary = "realvis" if actual_defaults else "animagine"
    next_model = "animagine" if actual_defaults else "realvis"
    assert start.style.model == primary
    drawn_at(conn, 17, "W02")
    run_sync(conn, snapshot([player(MINE, age=17), player(NEWGEN)]), start, save_file="career.fm")
    career = jobs.load_career(conn)
    assert career is not None
    (queued,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert queued.unique_id == NEWGEN and queued.traits_version is None
    claimed = jobs.claim(conn, career.id, queued)
    version, _ = jobs.allocate_sheet(
        conn, career, claimed, start.body, start.personality.weight, settings=start
    )
    jobs.release(conn, claimed.id, "interrupted", revision=claimed.revision)
    (queued,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert queued.traits_version == version
    current_version, _ = sheet_store.sheet_for(
        conn, career.id, career.key, MINE, height_cm=None, strength=None
    )
    conn.execute(
        "UPDATE images SET traits_version = ? WHERE unique_id = ?", (current_version, MINE)
    )
    publication.mark_pending(conn)
    publication.mark_worker_due(conn, career.id)

    def portrait_state() -> dict[str, list[tuple]]:
        tables = ("players", "jobs", "traits", "images", "pending_publication", "worker_pack_due")
        return {
            table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY rowid")]
            for table in tables
        }

    before = portrait_state()
    model_key = "style.model"
    staff_key = "style.staff_model"
    journalist_key = "style.journalist_model"

    def expect(out: history.Outcome, raw: tuple[str, str, str]) -> None:
        assert out.changed and out.report is None
        style = out.settings.style
        assert (style.model, style.staff_model, style.journalist_model) == raw
        assert load_settings(conn, config_file).style == style
        assert portrait_state() == before

    pin = history.save(conn, {journalist_key: primary}, defaults_path=config_file, convert=True)
    expect(pin, (primary, "same", primary))
    (entry,) = pin.entries
    assert entry.before == {journalist_key: None}
    assert entry.display_before == {journalist_key: "same"}
    assert entry.after == entry.display_after == {journalist_key: primary}
    assert pin.settings.style.role_models() == (primary, primary, primary)

    switched = history.save(conn, {model_key: next_model}, defaults_path=config_file)
    expect(switched, (next_model, "same", primary))
    assert switched.settings.style.role_models() == (next_model, next_model, primary)

    explicit = {model_key: next_model, staff_key: "zimage_turbo", journalist_key: primary}
    expect(
        history.save(conn, {staff_key: "zimage_turbo"}, defaults_path=config_file),
        (next_model, "zimage_turbo", primary),
    )
    assert read_overrides(conn) == explicit

    expect(history.undo(conn, defaults_path=config_file), (next_model, "same", primary))
    assert read_overrides(conn) == {model_key: next_model, journalist_key: primary}
    expect(history.redo(conn, defaults_path=config_file), (next_model, "zimage_turbo", primary))
    assert read_overrides(conn) == explicit

    reset = history.save_defaults(conn, defaults_path=config_file)
    expect(reset, (primary, "same", "same"))
    (entry,) = reset.entries
    assert entry.before == explicit and entry.after == dict.fromkeys(explicit)
    assert entry.display_after == {model_key: primary, staff_key: "same", journalist_key: "same"}
    assert read_overrides(conn) == {}

    expect(history.undo(conn, defaults_path=config_file), (next_model, "zimage_turbo", primary))
    assert read_overrides(conn) == explicit
    expect(history.redo(conn, defaults_path=config_file), (primary, "same", "same"))
    assert read_overrides(conn) == {}


def test_invalid_role_model_save_preserves_overrides_and_undo_redo(
    conn: sqlite3.Connection,
) -> None:
    history.save(conn, {"style.staff_model": "animagine"})
    history.save(conn, {"style.journalist_model": "zimage_turbo"})
    history.undo(conn)
    before = history.entries(conn)

    with pytest.raises(SettingsError, match="style.journalist_model"):
        history.save(conn, {"style.staff_model": "same", "style.journalist_model": "bad"})
    assert read_overrides(conn) == {"style.staff_model": "animagine"}
    assert history.entries(conn) == before
    assert history.redo(conn).settings.style.journalist_model == "zimage_turbo"


def test_queued_manual_and_automatic_draws_resolve_the_new_model(conn: sqlite3.Connection) -> None:
    drawn_at(conn, 17, "W02")
    assistant, manager, journalist = NEWGEN + 1, NEWGEN + 2, NEWGEN + 3
    staff = [staff_member(manager, job="manager", human=True)]
    media = [
        media_person(assistant, role="personal assistant", club_id=MY_CLUB),
        media_person(journalist),
    ]
    start = load_settings(conn)
    run_sync(
        conn,
        snapshot([player(MINE, age=17)], staff=staff, media=media),
        start,
        save_file="career.fm",
    )
    career = jobs.load_career(conn)
    assert career is not None
    queued = jobs.queued_jobs(conn, career.id, JobFilter())
    assert {job.unique_id: job.staff for job in queued} == {
        assistant: False,
        manager: True,
        journalist: False,
    }
    assert all(job.portrait_model(start.style) == "realvis" for job in queued)

    result = history.save(
        conn,
        {
            "style.model": "animagine",
            "style.staff_model": "zimage_turbo",
            "style.journalist_model": "realvis",
        },
    )
    assert jobs.queued_jobs(conn, career.id, JobFilter()) == queued
    expected = {assistant: "zimage_turbo", manager: "zimage_turbo", journalist: "realvis"}
    for selected in queued:
        claimed = jobs.claim(conn, career.id, selected)
        assert claimed.portrait_model(result.settings.style) == expected[claimed.unique_id]

    assert manual.new_picture(conn, career.id, MINE, result.settings).queued == [MINE]
    (redraw,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert redraw.kind == "redraw" and redraw.manual
    redraw = jobs.claim(conn, career.id, redraw)
    assert redraw.portrait_model(result.settings.style) == "animagine"
    jobs.finish(conn, redraw.id, "done", 1)

    run_sync(
        conn,
        snapshot([player(MINE, age=25)], staff=staff, media=media),
        load_settings(conn),
        save_file="career.fm",
    )
    (redraw,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert redraw.kind == "age" and not redraw.manual
    assert (
        jobs.claim(conn, career.id, redraw).portrait_model(load_settings(conn).style) == "animagine"
    )


def test_youth_and_media_edits_undo_and_redo_keep_groups_and_queue_in_sync(
    conn: sqlite3.Connection,
) -> None:
    youth, journalist, press, prospect = 1010, 1011, 1012, 1013
    people = snapshot(
        [player(youth, team_slot=2), player(prospect, team_slot=2, pa=130)],
        media=[
            media_person(journalist),
            media_person(press, role="press officer", club_id=MY_CLUB),
        ],
    )
    run_sync(conn, people, load_settings(conn), save_file="career.fm")

    def assert_groups(expected: dict[int, str | None]) -> None:
        people = dict(conn.execute("SELECT unique_id, group_name FROM players"))
        assert {uid: people[uid] for uid in expected} == expected
        queued = conn.execute(
            "SELECT unique_id, group_name FROM jobs WHERE status = 'queued' ORDER BY unique_id"
        )
        assert [tuple(row) for row in queued] == sorted(
            (uid, group) for uid, group in expected.items() if group is not None
        )

    groups = {youth: "b", journalist: "b", press: "b", prospect: "b"}
    assert_groups(groups)
    for key, value, ordered_ids, disabled_group in (
        ("cutoffs.my_club.youth", "a", [prospect, youth], "a"),
        ("media.journalists", False, [journalist], None),
        ("media.press_officers", False, [press], None),
    ):
        disabled = {**groups, **dict.fromkeys(ordered_ids, disabled_group)}
        edited = history.save(conn, {key: value}).report
        assert edited is not None
        assert [(c.unique_id, c.before, c.after) for c in edited.changes] == [
            (uid, "b", disabled_group) for uid in ordered_ids
        ]
        assert_groups(disabled)
        undone = history.undo(conn).report
        assert undone is not None
        assert [(c.unique_id, c.before, c.after) for c in undone.changes] == [
            (uid, disabled_group, "b") for uid in ordered_ids
        ]
        assert_groups(groups)
        assert history.redo(conn).report == edited
        assert_groups(disabled)
        groups = disabled


@pytest.mark.parametrize("entrypoint", ["desktop", "cli"])
def test_save_sync_keeps_a_settings_edit_made_while_reading_the_snapshot(
    config_file: Path,
    entrypoint: str,
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = settings.paths.snapshots_dir / "career.fm"
    save.parent.mkdir(parents=True)
    save.write_bytes(b"synthetic save")
    coach = 1122
    people = snapshot(staff=[staff_member(coach)])
    new_fm_folder = config_file.parent / "other-fm-folder"
    obsolete_pack = pack_dir(new_fm_folder, "previous-career")
    write_config(obsolete_pack, [coach], new_fm_folder)
    active_jobs = "SELECT COUNT(*) FROM jobs WHERE unique_id = ? AND status = 'queued'"
    with closing(db.connect(settings.paths.db_path)) as editor:
        run_sync(editor, people, settings, save_file=save.name)
        assert editor.execute(active_jobs, (coach,)).fetchone()[0] == 1

        class Source:
            def load(self, path: Path) -> Snapshot:
                history.save(editor, {"staff.enabled": False}, defaults_path=config_file)
                write_local_path(local_path(config_file), "fm_user_dir", str(new_fm_folder))
                assert editor.execute(active_jobs, (coach,)).fetchone()[0] == 0
                return people

        if entrypoint == "desktop":
            request = SyncRequest(str(settings.paths.db_path), str(config_file), str(save))
            assert execute_sync(request, Source).outcome == SYNCED
        else:
            out = StringIO()
            assert (
                main(
                    ["--config", str(config_file), "sync", "--save", str(save)],
                    source_factory=Source,
                    out=out,
                )
                == 0
            ), out.getvalue()
        assert not load_settings(editor, config_file).staff.enabled
        assert (
            editor.execute(
                "SELECT group_name FROM players WHERE unique_id = ?", (coach,)
            ).fetchone()[0]
            is None
        )
        assert editor.execute(active_jobs, (coach,)).fetchone()[0] == 0
        assert (obsolete_pack / "config.xml").read_text(encoding="utf-8") == config_xml([])


def test_a_converted_setting_change_can_be_undone_after_rename(conn: sqlite3.Connection) -> None:
    """Converted keys are updated in the overrides and in the history together:
    undoing an old `eligibility.mens_football_only = false` restores the default `"men"`."""
    import json as _json

    from kitshot.persistence.db import rename_settings

    conn.execute(
        "INSERT INTO settings (key, value, updated_at)"
        " VALUES ('eligibility.mens_football_only', 'false', 'then')"
    )
    conn.execute(
        "INSERT INTO settings_history (at, label, before, after) VALUES ('then', 'edit', ?, ?)",
        (
            _json.dumps({"eligibility.mens_football_only": None}),
            _json.dumps({"eligibility.mens_football_only": False}),
        ),
    )
    assert rename_settings(conn) == 1
    assert load_settings(conn).eligibility.football == "all"
    out = history.undo(conn)
    assert [e.after for e in out.entries] == [{"eligibility.football": "all"}]
    assert read_overrides(conn) == {}
    assert load_settings(conn).eligibility.football == "men"
    history.redo(conn)
    assert read_overrides(conn) == {"eligibility.football": "all"}


# --- age tables: Auto for every table, All -1 / All +1 (Phase 17l) -----------------------------

MINE = 1020  # at my club: my club's table, tracked


def drawn_at(conn: sqlite3.Connection, age: int, band: str) -> None:
    """A synced career with one player at my club of `age`, whose picture is at `band`."""
    run_sync(conn, snapshot([player(MINE, age=age)]), load_settings(conn), save_file="career.fm")
    conn.execute(
        "INSERT INTO images (career_id, unique_id, version, reason, group_name, club_id, age_band,"
        " model, prompt, negative_prompt, seed, is_current, created_at)"
        " VALUES (1, ?, 1, 'initial', 'a', ?, ?, 'm', 'p', 'n', 1, 1, 'now')",
        (MINE, MY_CLUB, band),
    )
    conn.execute("UPDATE jobs SET status = 'done' WHERE unique_id = ?", (MINE,))


def queued_for(conn: sqlite3.Connection) -> list[tuple[str, str]]:
    return [
        tuple(row)
        for row in conn.execute(
            "SELECT kind, target_band FROM jobs WHERE unique_id = ? AND status = 'queued'", (MINE,)
        )
    ]


def ages_of(conn: sqlite3.Connection, table: str) -> dict[str, object]:
    values = load_settings(conn).values
    return {k.rpartition(".")[2]: v for k, v in values.items() if k.startswith(f"age.{table}.W")}


def test_a_shift_is_one_change_that_one_undo_takes_back(conn: sqlite3.Connection) -> None:
    drawn_at(conn, 17, "W02")  # my club's W02 is 17-18
    before = ages_of(conn, "a_my_club")
    out = history.save(conn, {}, shifts={"a_my_club": 1})
    (entry,) = out.entries
    assert entry.label == "shift.a_my_club.+1"
    assert history.parse_shift_label(entry.label) == ("a_my_club", 1)
    assert sorted(entry.after) == [f"age.a_my_club.W{n:02d}" for n in range(1, 11)]
    assert ages_of(conn, "a_my_club") == {
        look: age if age == "-" else age + 1 for look, age in before.items()
    }
    # 17 is now the youngest look: re-drawn for it, and the report says so.
    assert queued_for(conn) == [("age", "W01")]
    assert out.report is not None and out.report.age_queued == 1
    assert out.report.summary().endswith("queue: 1 queued")

    undone = history.undo(conn)
    assert len(undone.entries) == 1 and ages_of(conn, "a_my_club") == before
    assert queued_for(conn) == []
    assert history.redo(conn).changed and ages_of(conn, "a_my_club")["W01"] == 16


def test_a_shift_keeps_unused_looks_and_leaves_an_auto_table_alone(
    conn: sqlite3.Connection,
) -> None:
    out = history.save(conn, {}, shifts={"b": -1})
    assert out.entries[0].label == "shift.b.-1"
    assert ages_of(conn, "b") == {
        "W01": "-", "W02": 14, "W03": "-", "W04": 18, "W05": "-", "W06": "-",
        "W07": 24, "W08": "-", "W09": 28, "W10": "-", "W11": "-", "W12": "-",
    }  # fmt: skip
    # The media table is spread by default: its looks are the spread's, nothing to move.
    assert not history.save(conn, {}, shifts={"media": 1}).changed
    assert not history.save(conn, {}, shifts={"c": 0}).changed
    with pytest.raises(SettingsError, match="unknown age table"):
        history.save(conn, {}, shifts={"d": 1})
    # With an edit in the same save: the shift moves the edited value too, as one edit.
    out = history.save(conn, {"age.c.W04": 18}, shifts={"c": 1})
    (entry,) = out.entries
    assert entry.label == "edit"
    assert ages_of(conn, "c") == {
        "W01": "-", "W02": "-", "W03": 16, "W04": 19, "W05": "-", "W06": 23,
        "W07": "-", "W08": 29, "W09": "-", "W10": "-", "W11": "-", "W12": "-",
    }  # fmt: skip
    # Pushed against 0, two ages stop rising: refused by the table's name, nothing stored.
    history.save(conn, {"age.c.W03": 0, "age.c.W04": 1})
    with pytest.raises(SettingsError, match=r"age\.c: "):
        history.save(conn, {}, shifts={"c": -1})


def test_switching_a_players_table_to_auto_and_back(conn: sqlite3.Connection) -> None:
    """Auto (W01-W10 over 16-34 at my club) moves a player of 19 from W03 to W02: re-drawn,
    said in the report. Custom again copies the spread, so the switch alone moves nobody."""
    drawn_at(conn, 19, "W03")
    out = history.save(conn, {"age.a_my_club.mode": "auto"}, convert=True)
    assert out.report is not None and out.report.age_queued == 1
    assert queued_for(conn) == [("age", "W02")]
    assert load_settings(conn).age.spreads["a_my_club"].start == 16

    out = history.save(conn, {"age.a_my_club.mode": "manual"}, convert=True)
    assert len(out.entries) == 1  # the switch and the copied looks: one change
    assert ages_of(conn, "a_my_club") == {
        "W01": 0, "W02": 17, "W03": 20, "W04": 22, "W05": 24, "W06": 26,
        "W07": 28, "W08": 30, "W09": 32, "W10": 34, "W11": "-", "W12": "-",
    }  # fmt: skip
    assert out.report is not None and out.report.age_queued == 0
    assert queued_for(conn) == [("age", "W02")]
    # Each switch is one change: two Undos give the table and the picture back.
    history.undo(conn)
    history.undo(conn)
    assert load_settings(conn).values["age.a_my_club.W03"] == 19
    assert "a_my_club" not in load_settings(conn).age.spreads
    assert queued_for(conn) == []


def test_preset_and_age_conversion_with_shift_share_one_history_entry(
    conn: sqlite3.Connection,
) -> None:
    tagger = "render.tagger_keep_on_gpu"
    set_override(conn, tagger, True)
    before = load_settings(conn)
    low = QUALITY["low"]

    out = history.save(
        conn,
        low | {"age.media.mode": "manual", "age.media.end": 68},
        preset_keys=low,
        convert=True,
        shifts={"media": 1},
    )

    (entry,) = out.entries
    assert entry.before[tagger] is True and entry.after[tagger] is None
    assert entry.display_after[tagger] is False
    assert entry.after["age.media.end"] == 68
    assert out.settings.values["age.media.W04"] == 1
    assert out.settings.values["age.media.W12"] == 69
    assert out.before_values == before.values
    assert history.undo(conn).settings == before
