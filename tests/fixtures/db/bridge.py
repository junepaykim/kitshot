"""Frozen Standard numbered migrations from v1.3.0 (a7f0a1db9a62c788ed4793102575ce837dddb673).

Only the existing-database DDL path is copied here, unchanged. This test-only
module can run in an isolated interpreter in shallow CI without importing Kitshot.
The shipped bridge uses the actual pinned release, never this fixture.
"""

import sqlite3
import sys
from collections.abc import Callable
from contextlib import closing
from pathlib import Path

_MODEL_ONBOARDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_onboarding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
    decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
);
"""

_V19 = """
ALTER TABLE images ADD COLUMN published_background TEXT NOT NULL DEFAULT 'studio';
CREATE TABLE image_masks (
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    master_path TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed')),
    revision INTEGER NOT NULL DEFAULT 0,
    source_sha256 TEXT,
    source_size INTEGER,
    source_mtime_ns INTEGER,
    mask_path TEXT,
    error TEXT,
    PRIMARY KEY (image_id, master_path, model)
);
CREATE INDEX image_masks_queue ON image_masks(status, image_id);
-- An obsolete queued task must not spring back to life when a previous master is restored.
-- Completed masks follow the exact master and remain reusable.
CREATE TRIGGER cancel_replaced_mask AFTER UPDATE OF is_current, master_path ON images
WHEN OLD.is_current=1 AND (NEW.is_current=0 OR NEW.master_path IS NOT OLD.master_path)
BEGIN
    DELETE FROM image_masks WHERE image_id=OLD.id AND master_path=OLD.master_path
        AND status IN ('queued','running');
END;
"""


def _fm_colour_columns(existing: set[str]) -> str:
    # Some databases already have these nullable columns from a pre-release build.
    return "\n".join(
        f"ALTER TABLE players ADD COLUMN {name} INTEGER CHECK ({name} BETWEEN {low} AND {high});"
        for name, low, high in (("fm_skin_tone", 0, 19), ("fm_hair_colour", 1, 18))
        if name not in existing
    )


def _upgrade_20(conn: sqlite3.Connection) -> str:
    return _fm_colour_columns({r[1] for r in conn.execute("PRAGMA table_info(players)")})


_V21 = """
CREATE TABLE IF NOT EXISTS custom_portraits (
    career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
    unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
    digest TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT '',
    published INTEGER NOT NULL DEFAULT 0,
    png BLOB NOT NULL,
    PRIMARY KEY (career_id, unique_id)
);

CREATE TABLE IF NOT EXISTS settings_history_values (
    id INTEGER PRIMARY KEY REFERENCES settings_history(id) ON DELETE CASCADE,
    inherited_before TEXT NOT NULL,
    inherited_after TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS worker_pack_due (
    career_id INTEGER PRIMARY KEY REFERENCES careers(id) ON DELETE CASCADE,
    generation INTEGER NOT NULL
);
"""

_V22 = """
CREATE INDEX players_my_club ON players (career_id, unique_id)
    WHERE present = 1 AND in_scope = 1
        AND (at_my_club = 1 OR academy = 1 OR media_role = 'press officer');
"""

_PLAYERS_V23 = """
CREATE TABLE players_v23 (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    unique_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    birth_date TEXT,
    age INTEGER,
    height_cm INTEGER,
    ca INTEGER NOT NULL,
    pa INTEGER,
    is_goalkeeper INTEGER NOT NULL DEFAULT 0,
    strength INTEGER,
    club_id INTEGER,
    loan_parent_club_id INTEGER,
    home_grown_club_ids TEXT NOT NULL DEFAULT '[]',
    club_since TEXT,
    is_newgen INTEGER NOT NULL,
    in_scope INTEGER NOT NULL,
    at_my_club INTEGER NOT NULL,
    in_my_league INTEGER NOT NULL,
    in_continental INTEGER NOT NULL,
    first_club_id INTEGER,
    academy INTEGER NOT NULL,
    present INTEGER NOT NULL DEFAULT 1,
    first_seen_sync INTEGER,
    last_seen_sync INTEGER,
    group_name TEXT CHECK (group_name IN ('a', 'b', 'c')),
    tracked INTEGER NOT NULL DEFAULT 0,
    reasons TEXT NOT NULL DEFAULT '[]',
    pin TEXT CHECK (pin IN ('a', 'b', 'c', 'never')),
    active_traits_version INTEGER,
    personality TEXT,
    is_staff INTEGER NOT NULL DEFAULT 0,
    staff_job TEXT,
    youth_team INTEGER NOT NULL DEFAULT 0,
    media_role TEXT CHECK (media_role IN ('journalist', 'press officer', 'personal assistant')),
    local_media INTEGER NOT NULL DEFAULT 0,
    female INTEGER,
    nation INTEGER,
    why TEXT,
    fm_skin_tone INTEGER CHECK (fm_skin_tone BETWEEN 0 AND 19),
    fm_hair_colour INTEGER CHECK (fm_hair_colour BETWEEN 1 AND 18),
    PRIMARY KEY (career_id, unique_id)
);
"""


def _upgrade_23(conn: sqlite3.Connection) -> str:
    # No foreign key, external trigger or view in v22 references players. Leave foreign
    # keys enabled throughout the rebuild. Copy by name for older FM-colour column orders.
    columns = ", ".join(r[1] for r in conn.execute("PRAGMA table_info(players)"))
    objects = [
        row[0] + ";"
        for row in conn.execute(
            "SELECT sql FROM sqlite_schema WHERE tbl_name = 'players'"
            " AND type IN ('index', 'trigger') AND sql IS NOT NULL AND name != 'players_my_club'"
            " ORDER BY rowid"
        )
    ]
    return "\n".join(
        (
            _PLAYERS_V23,
            f"INSERT INTO players_v23 ({columns}) SELECT {columns} FROM players;",
            "DROP TABLE players;",
            "ALTER TABLE players_v23 RENAME TO players;",
            *objects,
            """CREATE INDEX players_my_club ON players (career_id, unique_id)
               WHERE present = 1 AND in_scope = 1
                 AND (at_my_club = 1 OR academy = 1 OR media_role IN ('press officer', 'personal assistant'));""",
        )
    )


def _upgrade_40(conn: sqlite3.Connection) -> str:
    # No foreign key or external trigger/view references players. Rebuild with the same
    # columns and rowids, including gaps used by the resumable retention backfill.
    old_roles = "'journalist', 'press officer', 'personal assistant'"
    contact_roles = "'player liaison officer', 'supporter spokesperson'"
    table_sql = conn.execute(
        "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'players'"
    ).fetchone()[0]
    if f"media_role IN ({old_roles})" not in table_sql:
        raise RuntimeError("database schema 39 is missing the players media role constraint")
    definition = table_sql.split("(", 1)[1]
    expanded_roles = definition.replace(old_roles, f"{old_roles}, {contact_roles}", 1)
    table_sql = f"CREATE TABLE players_v40 ({expanded_roles}"
    columns = ", ".join(
        ("rowid", *(f'"{row[1]}"' for row in conn.execute("PRAGMA table_info(players)")))
    )
    objects = []
    for name, sql in conn.execute(
        "SELECT name, sql FROM sqlite_schema WHERE tbl_name = 'players'"
        " AND type IN ('index', 'trigger') AND sql IS NOT NULL ORDER BY rowid"
    ):
        if name == "players_my_club":
            sql = sql.replace(
                "'press officer', 'personal assistant'",
                f"'press officer', 'personal assistant', {contact_roles}",
            )
        objects.append(sql + ";")
    return "\n".join(
        (
            table_sql + ";",
            f"INSERT INTO players_v40 ({columns}) SELECT {columns} FROM players;",
            "DROP TABLE players;",
            "ALTER TABLE players_v40 RENAME TO players;",
            *objects,
        )
    )


def _upgrade_41(conn: sqlite3.Connection) -> str:
    # Keep the existing rowids and schema objects during the role-constraint rebuild.
    old_roles = (
        "'journalist', 'press officer', 'personal assistant',"
        " 'player liaison officer', 'supporter spokesperson'"
    )
    table_sql = conn.execute(
        "SELECT sql FROM sqlite_schema WHERE type = 'table' AND name = 'players'"
    ).fetchone()[0]
    if f"media_role IN ({old_roles})" not in table_sql:
        raise RuntimeError("database schema 40 is missing the players media role constraint")
    definition = table_sql.split("(", 1)[1].replace(
        old_roles, f"{old_roles}, 'agent', 'intermediary'", 1
    )
    columns = ", ".join(
        ("rowid", *(f'"{row[1]}"' for row in conn.execute("PRAGMA table_info(players)")))
    )
    objects = []
    for name, sql in conn.execute(
        "SELECT name, sql FROM sqlite_schema WHERE tbl_name = 'players'"
        " AND type IN ('index', 'trigger') AND sql IS NOT NULL ORDER BY rowid"
    ):
        if name == "dashboard_player_update":
            sql = sql.replace(
                "media_role, in_scope, is_newgen ON players",
                "media_role, in_scope, is_newgen, agent_status, agent_elite_client_count ON players",
            ).replace(
                "OLD.is_newgen IS NOT NEW.is_newgen",
                "OLD.is_newgen IS NOT NEW.is_newgen OR\n"
                "            OLD.agent_status IS NOT NEW.agent_status OR\n"
                "            OLD.agent_elite_client_count IS NOT NEW.agent_elite_client_count",
            )
        objects.append(sql + ";")
    return "\n".join(
        (
            f"CREATE TABLE players_v41 ({definition};",
            f"INSERT INTO players_v41 ({columns}) SELECT {columns} FROM players;",
            "DROP TABLE players;",
            "ALTER TABLE players_v41 RENAME TO players;",
            """
            ALTER TABLE players ADD COLUMN agent_status INTEGER
                CHECK (agent_status BETWEEN 0 AND 255);
            ALTER TABLE players ADD COLUMN agent_client_count INTEGER NOT NULL DEFAULT 0
                CHECK (agent_client_count >= 0);
            ALTER TABLE players ADD COLUMN agent_elite_client_count INTEGER NOT NULL DEFAULT 0
                CHECK (agent_elite_client_count >= 0);
            ALTER TABLE players ADD COLUMN agent_priority_client_count INTEGER NOT NULL DEFAULT 0
                CHECK (agent_priority_client_count >= 0);
            ALTER TABLE players ADD COLUMN agent_max_client_ca INTEGER NOT NULL DEFAULT 0
                CHECK (agent_max_client_ca BETWEEN 0 AND 200);
            ALTER TABLE players ADD COLUMN agent_my_club_client_count INTEGER NOT NULL DEFAULT 0
                CHECK (agent_my_club_client_count >= 0);
            ALTER TABLE players ADD COLUMN agent_my_league_client_count INTEGER NOT NULL DEFAULT 0
                CHECK (agent_my_league_client_count >= 0);
            """,
            *objects,
            # Tier 4 is now reserved for Group B agents, before the former Group C tier.
            "UPDATE jobs SET tier = 5 WHERE tier = 4 AND group_name = 'c';",
        )
    )


UPGRADES: dict[int, str | Callable[[sqlite3.Connection], str]] = {
    19: _V19,
    20: _upgrade_20,
    21: _V21,
    22: _V22,
    23: _upgrade_23,
    24: """
        ALTER TABLE players ADD COLUMN outfit_cadence INTEGER NOT NULL DEFAULT 0
            CHECK (outfit_cadence IN (0, 2, 3));
        ALTER TABLE players ADD COLUMN staff_team_slot INTEGER;
        ALTER TABLE careers ADD COLUMN season_year INTEGER;
        ALTER TABLE careers ADD COLUMN season_first TEXT;
        ALTER TABLE careers ADD COLUMN season_last TEXT;
    """,
    25: """
        ALTER TABLE players ADD COLUMN regular_journalist INTEGER NOT NULL DEFAULT 0
            CHECK (regular_journalist IN (0, 1));
    """,
    26: """
        ALTER TABLE images ADD COLUMN outfit_period TEXT;
        ALTER TABLE jobs ADD COLUMN target_outfit TEXT;
    """,
    27: """
        ALTER TABLE players ADD COLUMN conference_regular INTEGER NOT NULL DEFAULT 0
            CHECK (conference_regular IN (0, 1));
    """,
    28: """
        ALTER TABLE players ADD COLUMN youth_coach_only INTEGER NOT NULL DEFAULT 0
            CHECK (youth_coach_only IN (0, 1));
        ALTER TABLE players ADD COLUMN outfit_requires_youth_squad INTEGER NOT NULL DEFAULT 0
            CHECK (outfit_requires_youth_squad IN (0, 1));
    """,
    29: """
        ALTER TABLE images ADD COLUMN held TEXT;
        CREATE TABLE portrait_locks (
            career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
            unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
            image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
            locked_at TEXT NOT NULL,
            PRIMARY KEY (career_id, unique_id)
        );
    """,
    30: """
        ALTER TABLE jobs ADD COLUMN drafts INTEGER CHECK (drafts IN (2, 3, 4));
        ALTER TABLE images ADD COLUMN applied_at TEXT;
        UPDATE images SET applied_at = COALESCE(restored_at, created_at)
         WHERE is_current = 1 OR restored_at IS NOT NULL OR (held IS NULL AND
               CASE WHEN json_valid(check_result)
                    THEN json_type(check_result, '$.passed') END = 'true');
        CREATE TABLE manager_studio (
            career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
            unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
            gender TEXT CHECK (gender IN ('man', 'woman')),
            prompt TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY (career_id, unique_id)
        );
        CREATE TABLE studio_presets (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL COLLATE NOCASE UNIQUE,
            prompt TEXT NOT NULL,
            created_at TEXT NOT NULL
        );
    """,
    31: """
        ALTER TABLE manager_studio RENAME COLUMN prompt TO outfit_prompt;
        ALTER TABLE manager_studio ADD COLUMN appearance_prompt TEXT;
        CREATE TABLE manager_import_history (
            career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
            unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
            digest TEXT NOT NULL,
            png BLOB NOT NULL,
            applied_at TEXT NOT NULL,
            PRIMARY KEY (career_id, unique_id, digest)
        );
    """,
    32: """
        CREATE TABLE portrait_retention_owners (
            id INTEGER PRIMARY KEY,
            career_id INTEGER NOT NULL REFERENCES careers(id),
            unique_id INTEGER NOT NULL,
            current_identity INTEGER NOT NULL DEFAULT 1 CHECK (current_identity IN (0,1)),
            is_archive_tier INTEGER NOT NULL DEFAULT 0 CHECK (is_archive_tier IN (0,1)),
            was_human_manager INTEGER NOT NULL DEFAULT 0 CHECK (was_human_manager IN (0,1)),
            identity_evidence TEXT,             -- compact DOB/name/source facts for this lifetime
            last_apply_seq INTEGER NOT NULL DEFAULT 0
        );
        CREATE UNIQUE INDEX retention_live_uid ON portrait_retention_owners(career_id,unique_id)
            WHERE current_identity=1;

        ALTER TABLE images ADD COLUMN retention_owner INTEGER REFERENCES portrait_retention_owners(id);
        ALTER TABLE images ADD COLUMN apply_seq INTEGER;
        ALTER TABLE images ADD COLUMN storage_state TEXT NOT NULL DEFAULT 'full'
            CHECK (storage_state IN ('full','archived','purged'));
        ALTER TABLE images ADD COLUMN archive_path TEXT;
        ALTER TABLE images ADD COLUMN legacy_hold INTEGER NOT NULL DEFAULT 0 CHECK (legacy_hold IN (0,1));
        CREATE INDEX retention_full_history ON images(retention_owner,apply_seq DESC,id DESC)
            WHERE storage_state='full' AND retention_owner IS NOT NULL;
        CREATE INDEX retention_latest_failure ON images(retention_owner,version DESC)
            WHERE storage_state='full' AND master_path GLOB '*-rejected.png';
        ALTER TABLE manager_import_history ADD COLUMN apply_seq INTEGER;
        CREATE INDEX retention_mask_path ON image_masks(mask_path) WHERE mask_path IS NOT NULL;

        CREATE TABLE portrait_cleanup (
            image_id INTEGER PRIMARY KEY REFERENCES images(id),
            action TEXT NOT NULL CHECK (action IN ('delete_version','archive_version')),
            phase TEXT NOT NULL CHECK (phase IN ('waiting','preparing','sweeping')),
            eligible_at INTEGER NOT NULL,
            scheduled_at INTEGER NOT NULL,       -- grace end, retry time or lease expiry
            token TEXT,
            attempts INTEGER NOT NULL DEFAULT 0,
            manifest TEXT,                      -- JSON, only while work is in flight
            last_error TEXT
        );
        CREATE INDEX portrait_cleanup_due ON portrait_cleanup(scheduled_at,image_id);

        CREATE TABLE portrait_version_floor (
            career_id INTEGER NOT NULL REFERENCES careers(id),
            folder_uid INTEGER NOT NULL,
            last_version INTEGER NOT NULL,
            PRIMARY KEY(career_id,folder_uid)
        ) WITHOUT ROWID;
        ALTER TABLE jobs ADD COLUMN reserved_portrait_version INTEGER;

        CREATE TABLE portrait_retention_backfill (
            singleton INTEGER PRIMARY KEY CHECK (singleton=1),
            pass TEXT NOT NULL,                 -- owners, versions, classify, done
            cursor_key TEXT,                    -- JSON keyset cursor for this pass
            upper_bounds TEXT NOT NULL          -- captured once; new writes use the new hooks
        );
        INSERT INTO portrait_retention_backfill VALUES (1,'owners',NULL,json_object(
            'players',(SELECT COALESCE(MAX(rowid),0) FROM players),
            'images',(SELECT COALESCE(MAX(id),0) FROM images),
            'career_images',(SELECT json_group_object(career_id,json_array(last_id,last_version)) FROM
                (SELECT career_id,MAX(id) AS last_id,MAX(version) AS last_version
                 FROM images GROUP BY career_id)),
            'imports',(SELECT COALESCE(MAX(rowid),0) FROM manager_import_history),
            'custom',(SELECT COALESCE(MAX(rowid),0) FROM custom_portraits)
        ));
    """,
    33: """
        CREATE INDEX retention_master_namespace ON images(lower(replace(master_path,char(92),'/')))
            WHERE storage_state='full';
        CREATE INDEX retention_auto_namespace ON images(
            lower(replace(CASE WHEN json_valid(check_result) THEN json_extract(check_result,'$.auto.master') END,char(92),'/'))
        ) WHERE storage_state='full' AND
            CASE WHEN json_valid(check_result) THEN json_extract(check_result,'$.auto.master') END IS NOT NULL;
        CREATE INDEX retention_archive_path ON images(lower(replace(archive_path,char(92),'/')))
            WHERE archive_path IS NOT NULL;
        CREATE INDEX retention_mask_alias ON image_masks(lower(replace(mask_path,char(92),'/')))
            WHERE mask_path IS NOT NULL AND mask_path!=lower(replace(mask_path,char(92),'/'));
        CREATE INDEX retention_recipe_mask ON images(
            lower(replace(CASE WHEN json_valid(render) THEN json_extract(render,'$.appearance.mask_path') END,char(92),'/'))
        ) WHERE storage_state IN ('full','archived') AND
            CASE WHEN json_valid(render) THEN json_extract(render,'$.appearance.mask_path') END IS NOT NULL;
        CREATE INDEX retention_locked_image ON portrait_locks(image_id);
        CREATE INDEX retention_uid_image ON images(career_id,unique_id,id);
        CREATE INDEX retention_uid_purged ON images(career_id,unique_id,id)
            WHERE storage_state='purged';
        CREATE TABLE portrait_cleanup_totals (
            singleton INTEGER PRIMARY KEY CHECK(singleton=1),
            deleted_versions INTEGER NOT NULL
        );
        INSERT INTO portrait_cleanup_totals VALUES(1,0);
    """,
    34: """
        CREATE INDEX retention_selected_mask ON images(
            lower(replace(CASE WHEN json_valid(render) THEN json_extract(render,'$.selected_appearance.mask_path') END,char(92),'/'))
        ) WHERE storage_state IN ('full','archived') AND
            CASE WHEN json_valid(render) THEN json_extract(render,'$.selected_appearance.mask_path') END IS NOT NULL;
    """,
    35: """
        CREATE TABLE closed_manager_imports (
            retention_owner INTEGER NOT NULL REFERENCES portrait_retention_owners(id),
            career_id INTEGER NOT NULL,
            unique_id INTEGER NOT NULL,
            digest TEXT NOT NULL,
            applied_at TEXT NOT NULL,
            apply_seq INTEGER,
            PRIMARY KEY (retention_owner,digest),
            FOREIGN KEY (career_id,unique_id,digest)
                REFERENCES manager_import_history(career_id,unique_id,digest) ON UPDATE CASCADE
        ) WITHOUT ROWID;
        CREATE INDEX closed_manager_import_asset ON closed_manager_imports(career_id,unique_id,digest);
        CREATE INDEX retention_closed_uid ON portrait_retention_owners(career_id,unique_id,last_apply_seq)
            WHERE current_identity=0;
        CREATE TRIGGER preserve_closed_manager_import BEFORE UPDATE OF apply_seq ON manager_import_history
        WHEN NEW.apply_seq>0 AND NEW.apply_seq IS NOT OLD.apply_seq
        BEGIN
            INSERT INTO closed_manager_imports(retention_owner,career_id,unique_id,digest,applied_at,apply_seq)
            SELECT id,OLD.career_id,OLD.unique_id,OLD.digest,OLD.applied_at,OLD.apply_seq
            FROM portrait_retention_owners
            WHERE career_id=OLD.career_id AND unique_id=OLD.unique_id AND current_identity=0
              AND last_apply_seq<NEW.apply_seq
              AND (OLD.apply_seq IS NULL OR OLD.apply_seq<=last_apply_seq)
              AND (json_extract(identity_evidence,'$.import_after_seq') IS NULL
                   OR OLD.apply_seq>json_extract(identity_evidence,'$.import_after_seq'));
        END;
    """,
    # FEAT-013 step 5: committed outcome counters for Settings' Storage card. Bytes are
    # counted only after a sweep removed them; archive bytes are what the album added.
    36: """
        ALTER TABLE portrait_cleanup_totals ADD COLUMN archived_versions INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE portrait_cleanup_totals ADD COLUMN freed_bytes INTEGER NOT NULL DEFAULT 0;
        ALTER TABLE portrait_cleanup_totals ADD COLUMN archive_bytes INTEGER NOT NULL DEFAULT 0;
        CREATE INDEX retention_legacy_hold ON images(retention_owner)
            WHERE legacy_hold=1 AND storage_state='full';
    """,
    # These narrow partial indexes support live reads even before the first sync has statistics.
    37: """
        CREATE INDEX players_present_staff ON players(career_id,staff_job,unique_id)
            WHERE present=1 AND is_staff=1;
        CREATE INDEX images_visible_current ON images(id)
            WHERE is_current=1 AND storage_state!='purged';
    """,
    # Numeric career IDs and the global photos scope survive deletion/reuse of a career.
    38: """
        CREATE TABLE dashboard_revisions (
            scope TEXT PRIMARY KEY,
            revision INTEGER NOT NULL,
            batch_start INTEGER
        ) WITHOUT ROWID;
        CREATE TRIGGER dashboard_player_insert AFTER INSERT ON players
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES (NEW.career_id, 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_player_delete AFTER DELETE ON players
        WHEN OLD.present = 1
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES (OLD.career_id, 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_player_update AFTER UPDATE OF present, unique_id, career_id, group_name, at_my_club, is_staff, tracked, pin, youth_team, media_role, in_scope, is_newgen ON players
        WHEN (OLD.present = 1 OR NEW.present = 1) AND (
            OLD.present IS NOT NEW.present OR
            OLD.unique_id IS NOT NEW.unique_id OR
            OLD.career_id IS NOT NEW.career_id OR
            OLD.group_name IS NOT NEW.group_name OR
            OLD.at_my_club IS NOT NEW.at_my_club OR
            OLD.is_staff IS NOT NEW.is_staff OR
            OLD.tracked IS NOT NEW.tracked OR
            OLD.pin IS NOT NEW.pin OR
            OLD.youth_team IS NOT NEW.youth_team OR
            OLD.media_role IS NOT NEW.media_role OR
            OLD.in_scope IS NOT NEW.in_scope OR
            OLD.is_newgen IS NOT NEW.is_newgen
        )
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES (NEW.career_id, 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_player_moved AFTER UPDATE OF career_id ON players
        WHEN OLD.career_id != NEW.career_id AND OLD.present = 1
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES (OLD.career_id, 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_photo_insert AFTER INSERT ON photos
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_photo_delete AFTER DELETE ON photos
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_photo_identity AFTER UPDATE OF unique_id ON photos
        WHEN OLD.unique_id != NEW.unique_id
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_scan_insert AFTER INSERT ON photo_scan
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_scan_delete AFTER DELETE ON photo_scan
        WHEN (OLD.game_known != 0 AND NOT coalesce(json_extract(OLD.state, '$.facepack_incomplete'), 0)
            AND NOT (coalesce(json_extract(OLD.state, '$.retry'), 0) AND EXISTS (
                SELECT 1 FROM json_each(OLD.warnings) WHERE value GLOB 'Could not scan external facepacks*'
            )))
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
        CREATE TRIGGER dashboard_scan_coverage AFTER UPDATE OF game_known, state, warnings ON photo_scan
        WHEN (OLD.game_known != 0 AND NOT coalesce(json_extract(OLD.state, '$.facepack_incomplete'), 0)
            AND NOT (coalesce(json_extract(OLD.state, '$.retry'), 0) AND EXISTS (
                SELECT 1 FROM json_each(OLD.warnings) WHERE value GLOB 'Could not scan external facepacks*'
            ))) IS NOT
        (NEW.game_known != 0 AND NOT coalesce(json_extract(NEW.state, '$.facepack_incomplete'), 0)
            AND NOT (coalesce(json_extract(NEW.state, '$.retry'), 0) AND EXISTS (
                SELECT 1 FROM json_each(NEW.warnings) WHERE value GLOB 'Could not scan external facepacks*'
            )))
        BEGIN
            INSERT INTO dashboard_revisions(scope, revision) VALUES ('photos', 1)
            ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
            WHERE batch_start IS NULL OR revision = batch_start;
        END;
    """,
    # Keep legacy three-draft jobs runnable while extending the persisted counts.
    39: """
        ALTER TABLE jobs RENAME COLUMN drafts TO legacy_drafts;
        ALTER TABLE jobs ADD COLUMN drafts INTEGER CHECK (drafts IN (1, 2, 3, 4, 8));
        UPDATE jobs SET drafts = legacy_drafts WHERE legacy_drafts IS NOT NULL;
        ALTER TABLE jobs DROP COLUMN legacy_drafts;
    """,
    40: _upgrade_40,
    41: _upgrade_41,
    42: """
        ALTER TABLE players ADD COLUMN agent_adjacent_client_count INTEGER NOT NULL DEFAULT 0
            CHECK (agent_adjacent_client_count >= 0);
        ALTER TABLE players ADD COLUMN agent_continental_client_count INTEGER NOT NULL DEFAULT 0
            CHECK (agent_continental_client_count >= 0);
        ALTER TABLE players ADD COLUMN agent_in_my_continent INTEGER NOT NULL DEFAULT 0
            CHECK (agent_in_my_continent IN (0, 1));
    """,
    43: _MODEL_ONBOARDING_SCHEMA
    + """
        INSERT OR IGNORE INTO model_onboarding VALUES (1, 'upgrade', 'pending');
    """,
}


def convert(path: Path, target: int = 43) -> None:
    """Run the pinned migrate loop on an existing disposable database."""
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True)) as conn:
        convert_connection(conn, target)


def convert_connection(conn: sqlite3.Connection, target: int = 43) -> int:
    """Exercise pinned historical migration SQL on a disposable fixture."""
    conn.execute("PRAGMA foreign_keys=ON")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if not 18 <= version <= target <= 43:
        raise ValueError("expected existing Standard schema 18–43")
    for number in range(version + 1, target + 1):
        upgrade = UPGRADES[number]
        script = upgrade(conn) if callable(upgrade) else upgrade
        conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
    assert [tuple(row) for row in conn.execute("PRAGMA integrity_check")] == [("ok",)]
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    return target


if __name__ == "__main__":
    convert(Path(sys.argv[1]).resolve())
