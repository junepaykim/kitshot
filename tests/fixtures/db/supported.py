"""Independent supported database snapshots and synthetic historical rows."""

import sqlite3
from pathlib import Path

GOLDEN_SCHEMA = Path(__file__).with_name("v43.sql").read_text(encoding="utf-8")


def install_supported(conn: sqlite3.Connection, version: int = 40) -> None:
    if version not in (40, 41, 42):
        raise ValueError("expected supported historical schema 40–42")
    conn.executescript(Path(__file__).with_name(f"v{version}.sql").read_text(encoding="utf-8"))
    conn.execute(f"PRAGMA user_version={version}")


def capture_retention_bounds(conn: sqlite3.Connection) -> None:
    """Represent a supported database with a historical backfill still pending."""
    conn.execute("""
        INSERT INTO portrait_retention_backfill VALUES (1,'owners',NULL,json_object(
            'players',(SELECT COALESCE(MAX(rowid),0) FROM players),
            'images',(SELECT COALESCE(MAX(id),0) FROM images),
            'career_images',(SELECT json_group_object(career_id,json_array(last_id,last_version)) FROM
                (SELECT career_id,MAX(id) AS last_id,MAX(version) AS last_version
                 FROM images GROUP BY career_id)),
            'imports',(SELECT COALESCE(MAX(rowid),0) FROM manager_import_history),
            'custom',(SELECT COALESCE(MAX(rowid),0) FROM custom_portraits)
        ))
    """)


def finish_fixture(conn: sqlite3.Connection) -> None:
    """Capture pre-backfill bounds and historical dashboard state."""
    capture_retention_bounds(conn)
    conn.execute("DELETE FROM dashboard_revisions")
    conn.execute("""
        UPDATE images SET applied_at=COALESCE(restored_at,created_at)
        WHERE is_current=1 OR restored_at IS NOT NULL OR (held IS NULL AND
            CASE WHEN json_valid(check_result) THEN json_type(check_result,'$.passed') END='true')
    """)


def populate_fixture(conn: sqlite3.Connection) -> None:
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
