"""Build a v0.1.8 database from frozen SQL for migration tests."""

import sqlite3
from pathlib import Path


def install_v18(conn: sqlite3.Connection) -> None:
    """Install the historical schema on an empty test connection."""
    conn.executescript(Path(__file__).with_suffix(".sql").read_text(encoding="utf-8"))


def install_interrupted_v18(conn: sqlite3.Connection) -> None:
    """The previously committed first step of a fresh installation before v19."""
    install_v18(conn)
    conn.executescript("""
        CREATE TABLE model_onboarding (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
            decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
        );
        INSERT INTO model_onboarding VALUES (1, 'new', 'pending');
    """)


def populate_v18(conn: sqlite3.Connection) -> None:
    """Give one fictional player a selected sheet, current portrait and queued redraw."""
    conn.executescript(
        """
        BEGIN;
        INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)
        VALUES (1, 'fixture-career', 'Fixture Career', '[]', '2026-01-01', '2026-01-01');

        INSERT INTO players (
            career_id, unique_id, name, ca, is_newgen, in_scope, at_my_club,
            in_my_league, in_continental, academy, group_name, tracked, active_traits_version
        ) VALUES (1, 2000000101, 'Fixture Player', 140, 1, 1, 0, 1, 0, 0, 'b', 1, 1);

        INSERT INTO traits (career_id, unique_id, version, base_seed, sheet, created_at)
        VALUES (
            1, 2000000101, 1, 2736129175,
            '{"accessory":"hairband","build":"average","expression":"confident",'
            || '"eye_colour":"brown","eye_shape":"round","fringe":"swept","hair_colour":"pink",'
            || '"hair_style":"ponytail","height":"average","mark":"none","skin":"fair"}',
            '2026-01-01'
        );

        INSERT INTO images (
            id, career_id, unique_id, version, reason, group_name, traits_version, model, prompt,
            negative_prompt, seed, master_path, check_result, is_current, created_at
        ) VALUES (
            1, 1, 2000000101, 1, 'initial', 'b', 1, 'animagine', 'player in a football jersey',
            '', 2736129175, 'masters/fixture-career/2000000101/v001.png', '{"passed":true}',
            1, '2026-01-01'
        );

        INSERT INTO jobs (
            id, career_id, unique_id, kind, group_name, tier, rank, status, reason, manual,
            traits_version, created_at, updated_at
        ) VALUES (
            1, 1, 2000000101, 'redraw', 'b', 1, 0, 'queued', 'Manual redraw', 1, 1,
            '2026-01-02', '2026-01-02'
        );

        INSERT INTO settings (key, value, updated_at)
        VALUES ('picture.aspect', '"3:4"', '2026-01-01');
        INSERT INTO settings_history (id, at, label, before, after)
        VALUES (1, '2026-01-01', 'edit', '{"picture.aspect":null}', '{"picture.aspect":"3:4"}');
        COMMIT;
        """
    )
