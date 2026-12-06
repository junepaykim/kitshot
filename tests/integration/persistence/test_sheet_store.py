"""Persisted character sheets retain their identity and sampling inputs."""

from __future__ import annotations

import sqlite3
from dataclasses import replace

from factories import PLAIN_PERSONALITY

from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.traits import sample_sheet
from kitshot.persistence.settings import set_override
from kitshot.persistence.sheet_store import load_sheet, man_sheet_for, sheet_for, store_sheet


def test_sheet_for_samples_once_and_stores(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'k', 'K', '[]', '', '')"
    )
    v1, s1 = sheet_for(conn, 1, "k", 42, height_cm=180, strength=10)
    v2, s2 = sheet_for(conn, 1, "k", 42, height_cm=150, strength=1)  # facts changed: kept
    assert (v1, v2) == (1, 1) and s1 == s2
    assert load_sheet(conn, 1, 42) == (1, s1)
    v3, s3 = sheet_for(conn, 1, "k", 42, height_cm=180, strength=10, new_face=True)
    assert v3 == 2 and s3.base_seed != s1.base_seed
    assert load_sheet(conn, 1, 42) == (2, s3)
    assert conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 2


def test_sheet_for_weights_a_new_sheet_by_personality(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'k', 'K', '[]', '', '')"
    )
    p = replace(PLAIN_PERSONALITY, pressure=20, ambition=20, controversy=20)
    _, sheet = sheet_for(conn, 1, "k", 42, height_cm=180, strength=10, personality=p)
    assert sheet == sample_sheet(
        "k", 42, 1, height_cm=180, strength=10, personality=p, palette_mode="faithful"
    )


def test_late_male_companion_uses_its_own_versions_inputs(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'k', 'K', '[]', '', '')"
    )
    old = sample_sheet("k", 42, 1, palette_mode=None)
    store_sheet(conn, 1, 42, 1, old)
    set_override(conn, "style.palette_mode", "stylized")
    facts = {
        "personality": PLAIN_PERSONALITY,
        "nation": 5,
        "fm_skin_tone": 0,
        "fm_hair_colour": 17,
        "personality_weight": 0,
        "banned_traits": frozenset({"glasses", "clip"}),
        "round_eyes": 1.0,
    }
    version, parent = sheet_for(
        conn, 1, "k", 42, new_face=True, height_cm=None, strength=None, **facts
    )
    assert version == 2 and parent.appearance_schema == 2 and parent.palette_mode == "stylized"
    set_override(conn, "style.palette_mode", "free")
    changed = {"nation": None, "fm_hair_colour": 2, "fm_skin_tone": 18}
    man = man_sheet_for(conn, 1, "k", 42, version, **changed)
    assert man == sample_man_sheet("k", 42, version, palette_mode="stylized", **facts)
    assert man.source_skin_code == 0 and man.palette_revision == parent.palette_revision
    assert man_sheet_for(conn, 1, "k", 42, version, nation=12) == man
    assert man_sheet_for(conn, 1, "k", 42, 1, **changed) == sample_man_sheet(
        "k", 42, 1, palette_mode=None, **changed
    )
    assert load_sheet(conn, 1, 42, 1) == (1, old)
