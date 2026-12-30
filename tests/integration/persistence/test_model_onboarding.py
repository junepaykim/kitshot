"""Durable model onboarding decisions on synthetic databases."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from threading import Barrier

import pytest
from fixtures.db import bridge
from fixtures.db.supported import finish_fixture, install_supported, populate_fixture
from fixtures.db.v18 import install_interrupted_v18
from support.config import write_config

from kitshot.persistence import db
from kitshot.persistence.settings import (
    SettingsError,
    load_settings,
    read_model_onboarding,
    read_overrides,
    set_override,
)
from kitshot.pipeline import settings_history as history


@pytest.fixture
def defaults(tmp_path: Path) -> Path:
    return write_config(tmp_path, style=True)


def legacy_database(path: Path, *, portraits: bool = False, **overrides: str) -> None:
    with closing(sqlite3.connect(path)) as conn:
        install_supported(conn)
        if portraits:
            populate_fixture(conn)
        conn.executemany(
            "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, 'fixture')",
            [(key, json.dumps(value)) for key, value in overrides.items()],
        )
        finish_fixture(conn)
        conn.commit()


@pytest.mark.parametrize("model", ["realvis", "zimage_turbo", "animagine"])
def test_fresh_choice_is_concrete_and_survives_restart(
    tmp_path: Path, defaults: Path, model: str
) -> None:
    path = tmp_path / "fresh.db"
    with closing(db.connect(path)) as conn:
        state = read_model_onboarding(conn)
        assert state.origin == "new" and state.pending
        assert read_overrides(conn) == {}
        # Quality-only auto-configuration cannot decide the model.
        history.save(
            conn, {"groups.a.candidates": 1}, label="auto-configure", defaults_path=defaults
        )
        assert read_model_onboarding(conn) == state
        outcome = history.decide_model_onboarding(conn, model, defaults_path=defaults)
        assert outcome.changed
        assert read_overrides(conn)["style.model"] == model
        assert read_model_onboarding(conn).decision == "accepted"
    with closing(db.connect(path)) as conn:
        assert load_settings(conn, defaults).style.role_models() == (model,) * 3
        assert not history.decide_model_onboarding(
            conn, "zimage_turbo", defaults_path=defaults
        ).changed
        history.undo(conn, defaults_path=defaults)
        assert "style.model" not in read_overrides(conn)
        assert not read_model_onboarding(conn).pending
        history.redo(conn, defaults_path=defaults)
        assert read_overrides(conn)["style.model"] == model
        history.save_defaults(conn, defaults_path=defaults)
        assert "style.model" not in read_overrides(conn)
        assert not read_model_onboarding(conn).pending


@pytest.mark.parametrize("explicit", [False, True])
def test_empty_older_database_is_upgrade_and_dismissal_is_durable(
    tmp_path: Path, defaults: Path, explicit: bool
) -> None:
    path = tmp_path / "old.db"
    legacy_database(path, **({"style.model": "realvis"} if explicit else {}))
    with closing(db.connect(path)) as conn:
        state = read_model_onboarding(conn)
        assert state.origin == "upgrade" and state.pending
        before = read_overrides(conn)
        assert before == ({"style.model": "realvis"} if explicit else {})
        assert not history.decide_model_onboarding(conn, None, defaults_path=defaults).changed
        assert read_overrides(conn) == before
        assert not history.entries(conn)
    with closing(db.connect(path)) as conn:
        conn.execute(
            "INSERT INTO careers (key, display_name, fingerprint, created_at, updated_at)"
            " VALUES ('other', 'Other career', '[]', 'now', 'now')"
        )
        assert read_model_onboarding(conn).decision == "dismissed"
        assert not history.decide_model_onboarding(
            conn, "zimage_turbo", defaults_path=defaults
        ).changed
        assert read_overrides(conn) == before


@pytest.mark.parametrize("explicit", [False, True])
def test_upgrade_accept_preserves_portraits_queue_overrides_paths_and_history(
    tmp_path: Path, defaults: Path, explicit: bool
) -> None:
    path = tmp_path / "old.db"
    overrides = {"style.staff_model": "animagine"}
    if explicit:
        overrides["style.model"] = "realvis"
    legacy_database(path, portraits=True, **overrides)
    custom_cache = tmp_path / "models"
    defaults.with_name("local.toml").write_text(
        f'[paths]\nmodel_cache_dir = "{custom_cache.as_posix()}"\n', encoding="utf-8"
    )
    with closing(db.connect(path)) as conn:
        tables = ("images", "jobs", "traits", "players")
        before = {table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables}
        settings_before = read_overrides(conn)
        entries_before = history.entries(conn)
        assert load_settings(conn, defaults).style.role_models() == (
            "realvis",
            "animagine",
            "realvis",
        )
        outcome = history.decide_model_onboarding(conn, "zimage_turbo", defaults_path=defaults)
        assert outcome.settings.style.role_models() == ("zimage_turbo", "animagine", "zimage_turbo")
        assert outcome.settings.paths.model_cache_dir == custom_cache
        assert read_overrides(conn) == settings_before | {"style.model": "zimage_turbo"}
        assert history.entries(conn)[1:] == entries_before
        assert outcome.entries[0].before == {"style.model": "realvis" if explicit else None}
        assert outcome.entries[0].display_before == {"style.model": "realvis"}
        assert {
            table: conn.execute(f"SELECT * FROM {table}").fetchall() for table in tables
        } == before
        history.undo(conn, defaults_path=defaults)
        assert read_overrides(conn) == settings_before
    with closing(db.connect(path)) as conn:
        assert read_model_onboarding(conn).decision == "accepted"
        assert not history.decide_model_onboarding(
            conn, "zimage_turbo", defaults_path=defaults
        ).changed
        history.redo(conn, defaults_path=defaults)
        assert read_overrides(conn) == settings_before | {"style.model": "zimage_turbo"}


@pytest.mark.parametrize("model", ["animagine", "zimage_turbo"])
def test_upgrade_other_model_cannot_be_replaced(tmp_path: Path, defaults: Path, model: str) -> None:
    path = tmp_path / "other.db"
    legacy_database(path, **{"style.model": model})
    with closing(db.connect(path)) as conn:
        outcome = history.decide_model_onboarding(conn, "zimage_turbo", defaults_path=defaults)
        assert not outcome.changed
        assert read_overrides(conn) == {"style.model": model}


@pytest.mark.parametrize("model", ["realvis", "animagine"])
def test_manual_choice_wins_over_late_probe(
    conn: sqlite3.Connection, defaults: Path, model: str
) -> None:
    history.save(conn, {"style.model": model}, defaults_path=defaults)
    assert read_overrides(conn) == {"style.model": model}
    assert not read_model_onboarding(conn).pending
    assert not history.decide_model_onboarding(conn, "zimage_turbo", defaults_path=defaults).changed
    assert load_settings(conn, defaults).style.model == model


def test_invalid_decision_rolls_back_and_cli_selection_wins(
    conn: sqlite3.Connection, defaults: Path
) -> None:
    with pytest.raises(SettingsError, match="style.model"):
        history.decide_model_onboarding(conn, "same", defaults_path=defaults)
    assert read_model_onboarding(conn).pending
    assert read_overrides(conn) == {}
    set_override(conn, "style.model", "realvis", defaults)
    assert not history.decide_model_onboarding(conn, "zimage_turbo", defaults_path=defaults).changed
    assert read_overrides(conn) == {"style.model": "realvis"}


def test_fresh_origin_survives_interrupted_initial_migration(tmp_path: Path) -> None:
    path = tmp_path / "interrupted.db"
    with closing(sqlite3.connect(path)) as conn:
        install_interrupted_v18(conn)
        assert db.schema_version(conn) == 18
    bridge.convert(path)
    with closing(db.connect(path)) as conn:
        state = read_model_onboarding(conn)
        assert state.origin == "new" and state.pending


@pytest.mark.parametrize("version", [40, 41, 42])
@pytest.mark.parametrize("decision", ["pending", "accepted", "dismissed"])
def test_supported_upgrade_preserves_existing_onboarding_origin(tmp_path, version, decision):
    path = tmp_path / "previously-interrupted.db"
    with closing(sqlite3.connect(path)) as conn:
        install_supported(conn, version)
        finish_fixture(conn)
        # An older interrupted initial installation can have carried its origin
        # through the numbered migrations into a supported schema.
        conn.executescript("""
            CREATE TABLE model_onboarding (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
                decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
            );
        """)
        conn.execute("INSERT INTO model_onboarding VALUES (1,'new',?)", (decision,))
        conn.commit()
    with closing(db.connect(path)) as conn:
        state = read_model_onboarding(conn)
        assert (state.origin, state.decision) == ("new", decision)


def test_schema_42_without_rows_is_still_an_upgrade(tmp_path: Path) -> None:
    path = tmp_path / "old-v42.db"
    with closing(sqlite3.connect(path)) as conn:
        install_supported(conn, 42)
        conn.execute("INSERT INTO portrait_retention_backfill VALUES (1, 'done', NULL, '{}')")
        conn.execute("PRAGMA user_version=42")
        conn.commit()
    with closing(db.connect(path)) as conn:
        assert read_model_onboarding(conn).origin == "upgrade"
        assert read_model_onboarding(conn).pending


def test_concurrent_decisions_commit_only_once(tmp_path: Path, defaults: Path) -> None:
    path = tmp_path / "concurrent.db"
    with closing(db.connect(path)):
        pass
    barrier = Barrier(2)

    def choose(model: str) -> bool:
        with closing(db.connect(path)) as conn:
            barrier.wait(timeout=5)
            return history.decide_model_onboarding(conn, model, defaults_path=defaults).changed

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(choose, ("zimage_turbo", "animagine")))
    assert sorted(results) == [False, True]
    with closing(db.connect(path)) as conn:
        assert read_model_onboarding(conn).decision == "accepted"
        (entry,) = history.entries(conn)
        assert read_overrides(conn) == entry.after
        assert entry.after["style.model"] in ("zimage_turbo", "animagine")


def test_posting_unchanged_model_with_other_settings_preserves_offer(
    tmp_path: Path, defaults: Path
) -> None:
    with closing(db.connect(tmp_path / "new.db")) as conn:
        history.save(
            conn,
            {"style.model": "realvis", "cutoffs.everywhere.a_ca": 85},
            defaults_path=defaults,
        )
        assert read_model_onboarding(conn).pending
        assert "style.model" not in read_overrides(conn)
