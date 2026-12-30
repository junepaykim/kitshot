"""SQLite state database, schema upgrades and transactions.

Connections use autocommit. Group writes with `transaction`. PRAGMA user_version
records the last schema version installed. Setting conversions run at every connect.
"""

from __future__ import annotations

import json
import sqlite3
import struct
import time
from collections.abc import Callable
from contextlib import closing, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path, PurePath, PureWindowsPath
from typing import Any

from kitshot.persistence.media_repairs import MEDIA_ID_REPAIRS
from kitshot.persistence.publication import mark_pending
from kitshot.persistence.transactions import transaction
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import file_lock

BASELINE_VERSION = 18
LATEST_VERSION = 43
WAL_SIZE_LIMIT_BYTES = 16 * 1024 * 1024

# Record fresh origin in the baseline transaction so an interrupted initial migration
# cannot be mistaken for an established installation when it resumes.
_MODEL_ONBOARDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_onboarding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
    decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
);
"""

_BASELINE_V18 = """
CREATE TABLE careers (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    display_name TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    newgen_min_id INTEGER,
    newgen_id_source TEXT,
    managed_club_id INTEGER,
    last_game_date TEXT,
    last_save_file TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_save_mtime REAL
);

CREATE TABLE clubs (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    club_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    gender TEXT NOT NULL,
    nation_id INTEGER,
    in_my_league INTEGER NOT NULL DEFAULT 0,
    continental INTEGER NOT NULL DEFAULT 0,
    reputation INTEGER,
    league_id INTEGER,
    league_offset INTEGER,
    PRIMARY KEY (career_id, club_id)
);

CREATE TABLE images (
    id INTEGER PRIMARY KEY,
    career_id INTEGER NOT NULL REFERENCES careers(id),
    unique_id INTEGER NOT NULL,
    version INTEGER NOT NULL,
    reason TEXT NOT NULL CHECK (reason IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    club_id INTEGER,
    age_band TEXT,
    traits_version INTEGER,
    model TEXT NOT NULL,
    prompt TEXT NOT NULL,
    negative_prompt TEXT NOT NULL,
    seed INTEGER NOT NULL,
    master_path TEXT,
    published_path TEXT,
    check_result TEXT,
    is_current INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    render TEXT,
    restored_at TEXT,
    restored_group TEXT CHECK (restored_group IN ('a', 'b', 'c')),
    restored_club_id INTEGER,
    restored_band TEXT,
    gender TEXT NOT NULL DEFAULT 'woman' CHECK (gender IN ('woman', 'man')),
    aspect TEXT NOT NULL DEFAULT '3:4' CHECK (aspect IN ('3:4', '1:1')),
    flagged_at TEXT,
    UNIQUE (career_id, unique_id, version)
);

CREATE TABLE jobs (
    id INTEGER PRIMARY KEY,
    career_id INTEGER NOT NULL REFERENCES careers(id),
    unique_id INTEGER NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    manual INTEGER NOT NULL DEFAULT 0,
    tier INTEGER NOT NULL,
    rank REAL NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    target_club_id INTEGER,
    target_band TEXT,
    reason TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    traits_version INTEGER,
    revision INTEGER NOT NULL DEFAULT 0,
    skipped INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE league_stats (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    scope TEXT NOT NULL CHECK (scope IN ('league', 'above', 'below', 'continental')),
    competitions TEXT NOT NULL,
    newgen_ca TEXT NOT NULL,
    newgen_pa TEXT NOT NULL,
    no_photo_ca TEXT NOT NULL,
    no_photo_pa TEXT NOT NULL,
    game_date TEXT,
    PRIMARY KEY (career_id, scope)
);

CREATE TABLE photo_scan (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    state TEXT NOT NULL,
    game_known INTEGER NOT NULL,
    game INTEGER NOT NULL,
    facepack INTEGER NOT NULL,
    facepack_files INTEGER NOT NULL,
    warnings TEXT NOT NULL DEFAULT '[]',
    scanned_at TEXT NOT NULL,
    changed_at TEXT NOT NULL
);

CREATE TABLE photos (
    unique_id INTEGER PRIMARY KEY,
    game INTEGER NOT NULL DEFAULT 0,
    facepack INTEGER NOT NULL DEFAULT 0
) WITHOUT ROWID;

CREATE TABLE players (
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
    media_role TEXT CHECK (media_role IN ('journalist', 'press officer')),
    local_media INTEGER NOT NULL DEFAULT 0,
    female INTEGER,
    nation INTEGER,
    why TEXT,
    PRIMARY KEY (career_id, unique_id)
);

CREATE TABLE settings (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE settings_history (
    id INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    label TEXT NOT NULL,
    before TEXT NOT NULL,
    after TEXT NOT NULL,
    report TEXT,
    undone INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE sync_runs (
    id INTEGER PRIMARY KEY,
    career_id INTEGER REFERENCES careers(id),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    save_file TEXT NOT NULL,
    save_mtime REAL,
    build TEXT,
    game_date TEXT,
    counts TEXT,
    error TEXT,
    trigger TEXT,
    unsupported INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE traits (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    unique_id INTEGER NOT NULL,
    version INTEGER NOT NULL,
    base_seed INTEGER NOT NULL,
    sheet TEXT NOT NULL,
    created_at TEXT NOT NULL,
    man_sheet TEXT,
    PRIMARY KEY (career_id, unique_id, version)
);

CREATE INDEX players_by_group ON players (career_id, group_name);

CREATE UNIQUE INDEX images_one_current ON images (career_id, unique_id)
    WHERE is_current = 1;

CREATE UNIQUE INDEX jobs_one_active ON jobs (career_id, unique_id)
    WHERE status IN ('queued', 'running');

CREATE INDEX jobs_by_player ON jobs (career_id, unique_id, id);

CREATE INDEX sync_runs_by_save ON sync_runs (save_file, save_mtime);

CREATE INDEX players_pinned ON players (career_id, unique_id)
    WHERE pin IS NOT NULL;

-- images_flagged must follow images_one_current so flagged reads win equal-cost index ties.
CREATE INDEX images_flagged ON images (career_id, unique_id)
    WHERE flagged_at IS NOT NULL;

CREATE INDEX jobs_queue ON jobs (status, skipped, tier, rank, id);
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

# The active career: the one whose save was written last (spec section 8). A career synced
# without a save time (tests, old rows) falls back to when it was synced.
ACTIVE_CAREER_ORDER = "last_save_mtime IS NULL, last_save_mtime DESC, updated_at DESC, id DESC"


def active_career_id(conn: sqlite3.Connection) -> int | None:
    row = conn.execute(f"SELECT id FROM careers ORDER BY {ACTIVE_CAREER_ORDER} LIMIT 1").fetchone()
    return row[0] if row else None


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _supported_version(conn: sqlite3.Connection) -> int:
    """Validate the effective schema before making any persistent changes."""
    version = schema_version(conn)
    _check_version(version)
    if version == 0 and conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is not None:
        raise RuntimeError("unversioned database already contains tables")
    return version


def _check_version(version: int) -> None:
    if version > LATEST_VERSION:
        raise RuntimeError(
            f"database schema {version} is newer than this code knows ({LATEST_VERSION})"
        )
    if version != 0 and version < BASELINE_VERSION:
        raise RuntimeError(
            f"database schema {version} is older than the minimum supported version ({BASELINE_VERSION})"
        )


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations, each in its own transaction. Returns the new version.

    It reads the version first and does not lock it: `connect` holds `migration_lock` for a
    database that other connections may be opening at the same time."""
    version = _supported_version(conn)
    if version == 0:
        conn.executescript(
            f"BEGIN;\n{_BASELINE_V18}\n{_MODEL_ONBOARDING_SCHEMA}"
            "INSERT INTO model_onboarding VALUES (1, 'new', 'pending');\n"
            f"PRAGMA user_version = {BASELINE_VERSION};\nCOMMIT;"
        )
        version = BASELINE_VERSION
    for number in range(version + 1, LATEST_VERSION + 1):
        upgrade = UPGRADES[number]
        script = upgrade(conn) if callable(upgrade) else upgrade
        conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
    return schema_version(conn)


# Rename or convert settings at every connect without raising the schema version: older
# installations may share this database. They warn and skip unknown keys but reject newer schemas.


@dataclass(frozen=True, slots=True)
class Conversion:
    """An old setting and the key and value it becomes."""

    new_key: str
    convert: Callable[[Any], Any]
    extra_keys: tuple[str, ...] = ()
    """Other settings that inherited the same value when the old control was split."""


CONVERTED_SETTINGS: dict[str, Conversion] = {
    "style.gender": Conversion(
        "style.player_gender",
        lambda v: {"man": "male", "woman": "female"}.get(v) if isinstance(v, str) else None,
        extra_keys=("style.staff_gender",),
    ),
    "eligibility.mens_football_only": Conversion(
        "eligibility.football", lambda v: {True: "men", False: "all"}.get(v)
    ),
}
"""Old setting keys and their conversions."""


def _history_marks() -> tuple[str, list[str]]:
    """A WHERE clause finding history entries that hold an old key."""
    likes = [f'%"{key}"%' for key in CONVERTED_SETTINGS]
    clause = " OR ".join("before LIKE ? OR after LIKE ?" for _ in likes)
    return clause, [x for like in likes for x in (like, like)]


def rename_settings(conn: sqlite3.Connection) -> int:
    """Rename or convert old settings in the overrides and in the settings history; return
    how many overrides changed. A quick read first: with nothing to convert, nothing is written,
    so a connection takes no write lock for it. An old key written again later (by an older
    Kitshot) replaces the new one, as the later change. History entries are converted the same
    way, so Undo still works across the change."""
    old_keys = list(CONVERTED_SETTINGS)
    marks, likes = _history_marks()
    stale = conn.execute(
        f"SELECT 1 FROM settings WHERE key IN ({', '.join('?' * len(old_keys))}) LIMIT 1",
        old_keys,
    ).fetchone()
    history = conn.execute(
        f"SELECT 1 FROM settings_history WHERE {marks} LIMIT 1", likes
    ).fetchone()
    if stale is None and history is None:
        return 0
    changed = 0
    with transaction(conn):
        for old_key, c in CONVERTED_SETTINGS.items():
            row = conn.execute(
                "SELECT value, updated_at FROM settings WHERE key = ?", (old_key,)
            ).fetchone()
            if row is not None:
                new_value = c.convert(json.loads(row[0]))
                conn.execute("DELETE FROM settings WHERE key = ?", (old_key,))
                if new_value is not None:
                    conn.executemany(
                        "INSERT INTO settings (key, value, updated_at) VALUES (?, ?, ?)"
                        " ON CONFLICT (key) DO UPDATE SET value = excluded.value,"
                        " updated_at = excluded.updated_at"
                        + (
                            " WHERE settings.updated_at <= excluded.updated_at"
                            if c.extra_keys
                            else ""
                        ),
                        [
                            (key, json.dumps(new_value), row[1])
                            for key in (c.new_key, *c.extra_keys)
                        ],
                    )
                changed += 1
        rows = conn.execute(f"SELECT id, before, after FROM settings_history WHERE {marks}", likes)
        for entry in rows.fetchall():
            sides = []
            for text in (entry[1], entry[2]):
                side = json.loads(text)
                for old_key, c in CONVERTED_SETTINGS.items():
                    if old_key in side:
                        value = side.pop(old_key)
                        for key in (c.new_key, *c.extra_keys):
                            side.setdefault(key, None if value is None else c.convert(value))
                sides.append(json.dumps(side))
            conn.execute(
                "UPDATE settings_history SET before = ?, after = ? WHERE id = ?",
                (*sides, entry[0]),
            )
    return changed


_HISTORY_TABLES = ("players", "traits", "images", "jobs", "portrait_locks", "manager_studio")


def _unapplied_media_repairs(conn: sqlite3.Connection) -> dict[str, str]:
    return {
        repair.role: repair.table
        for repair in MEDIA_ID_REPAIRS
        if conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?", (repair.table,)
        ).fetchone()
        is None
    }


def _repair_media_ids(conn: sqlite3.Connection) -> None:
    """Move legacy media history to the IDs used in FM27's portraits."""
    from kitshot.persistence.portrait_mutation import portrait_mutation
    from kitshot.persistence.portrait_versions import move_logical_floor
    from kitshot.persistence.retention_owners import move_owner, vacated_limits

    # Another process may have finished the repair before we acquired the write lock.
    pending = _unapplied_media_repairs(conn)
    if not pending:
        return
    for table in pending.values():
        conn.execute(
            f"CREATE TABLE {table} (career_id INTEGER NOT NULL REFERENCES careers(id),"
            " old_uid INTEGER NOT NULL, new_uid INTEGER, image_id INTEGER NOT NULL,"
            " PRIMARY KEY (career_id, old_uid))"
        )
    # Free each destination first, including when adjacent people have different roles.
    placeholders = ", ".join("?" for _ in pending)
    people = conn.execute(
        f"SELECT career_id, unique_id, media_role FROM players WHERE media_role IN ({placeholders})"
        " ORDER BY career_id, unique_id DESC",
        tuple(pending),
    ).fetchall()
    pack_changes = 0
    for career_id, old_uid, role in people:
        new_uid = old_uid + 1
        key = (career_id, old_uid)
        occupied = any(
            conn.execute(
                f"SELECT 1 FROM {table} WHERE career_id = ? AND unique_id = ? LIMIT 1",
                (career_id, new_uid),
            ).fetchone()
            for table in (*_HISTORY_TABLES, "custom_portraits", "manager_import_history")
        )
        occupied = (
            occupied
            or conn.execute(
                "SELECT 1 FROM portrait_retention_owners WHERE career_id=? AND unique_id=?"
                " AND current_identity=1",
                (career_id, new_uid),
            ).fetchone()
            is not None
        )
        # A retirement may have committed before the old slot was withdrawn. Preserve
        # its last witness (possibly a compact tombstone) before moving the history.
        pack_changes += conn.execute(
            f"INSERT INTO {pending[role]} (career_id, old_uid, new_uid, image_id)"
            " SELECT career_id, unique_id, ?, id FROM images"
            " WHERE career_id = ? AND unique_id = ? ORDER BY is_current DESC,id DESC LIMIT 1",
            (None if occupied else new_uid, *key),
        ).rowcount
        if occupied:
            with portrait_mutation(conn, career_id, old_uid):
                conn.execute(
                    "DELETE FROM portrait_locks WHERE career_id = ? AND unique_id = ?", key
                )
                conn.execute(
                    "DELETE FROM manager_studio WHERE career_id = ? AND unique_id = ?", key
                )
                # Preserve both histories. A different person already owns the game's portrait slot.
                conn.execute(
                    "UPDATE players SET present = 0, in_scope = 0, group_name = NULL, tracked = 0"
                    " WHERE career_id = ? AND unique_id = ?",
                    key,
                )
                conn.execute(
                    "UPDATE images SET is_current = 0 WHERE career_id = ? AND unique_id = ?", key
                )
                conn.execute(
                    "UPDATE jobs SET status = 'cancelled', error = ?"
                    " WHERE career_id = ? AND unique_id = ? AND status IN ('queued', 'running')",
                    (f"{role} ID already in use", *key),
                )
            continue
        # The stored master and candidate paths still point to the original files.
        move_logical_floor(conn, career_id, old_uid, new_uid)
        lifetime = conn.execute(
            "SELECT id,identity_evidence FROM portrait_retention_owners"
            " WHERE career_id=? AND unique_id=? AND current_identity=1",
            key,
        ).fetchone()
        evidence = (
            json.loads(lifetime[1] or "{}")
            if lifetime
            else vacated_limits(conn, career_id, old_uid)
        )
        # A vacated slot can have only a closed lifetime. Its assigned images
        # stay with it even when the newly observed occupant has no owner yet.
        limits = {
            "images": (
                " AND (retention_owner IS NULL OR retention_owner=?)",
                (lifetime[0] if lifetime else None,),
            )
        }
        for table, column, boundary in (
            ("jobs", "id", "job_after_id"),
            ("traits", "version", "traits_after_version"),
            ("manager_import_history", "apply_seq", "import_after_seq"),
        ):
            if evidence.get(boundary) is not None:
                limits[table] = (f" AND {column}>?", (evidence[boundary],))
        if lifetime is None and evidence:
            # Missing legacy cutoffs can leave terminal work or sheets ambiguous. A
            # closed person's jobs were cancelled, so a live request can still move.
            limits["jobs"] = (
                " AND (id>? OR status IN ('queued','running'))",
                (evidence["job_after_id"],),
            )
            conn.execute(
                "UPDATE jobs SET traits_version=NULL WHERE career_id=? AND unique_id=?"
                " AND status IN ('queued','running') AND traits_version<=?",
                (*key, evidence["traits_after_version"]),
            )
            conn.execute(
                "UPDATE players SET active_traits_version=NULL WHERE career_id=? AND unique_id=?"
                " AND active_traits_version<=?",
                (*key, evidence["traits_after_version"]),
            )
        for table in (*_HISTORY_TABLES, "manager_import_history"):
            predicate, extra = limits.get(table, ("", ()))
            conn.execute(
                f"UPDATE {table} SET unique_id=? WHERE career_id=? AND unique_id=?" + predicate,
                (new_uid, *key, *extra),
            )
        # The custom pack names the PNG by UID and digest even when there is no AI image.
        pack_changes += conn.execute(
            "UPDATE custom_portraits SET unique_id = ?, published = 0"
            " WHERE career_id = ? AND unique_id = ?",
            (new_uid, *key),
        ).rowcount
        move_owner(conn, career_id, old_uid, new_uid)
    if pack_changes:
        mark_pending(conn)


def migration_lock(path: Path) -> Path:
    """The file `connect` locks while it migrates the database at `path`."""
    return path.with_name(path.name + ".migrate.lock")


def uses_database(conn: sqlite3.Connection, path: Path) -> bool:
    """Whether this connection's main database is the file at path."""
    filename = conn.execute("PRAGMA database_list").fetchone()["file"]
    return bool(
        filename and path.is_file() and Path(filename).is_file() and path.samefile(filename)
    )


def check_database_path(path: Path, fm_user_dir: Path | None, *other_outputs: Path) -> None:
    """Check SQLite's parent, lock and sidecars together with any other output paths."""
    if fm_user_dir is None:
        return
    if str(path) == ":memory:":
        if other_outputs:
            require_outside_fm(fm_user_dir, *other_outputs)
        return

    def sidecars(base: Path) -> tuple[Path, ...]:
        return tuple(Path(f"{base}{suffix}") for suffix in ("-journal", "-wal", "-shm"))

    require_outside_fm(
        fm_user_dir, path.parent, path, migration_lock(path), *sidecars(path), *other_outputs
    )
    if path.is_symlink():  # SQLite may use the resolved DB name for its sidecars.
        require_outside_fm(fm_user_dir, *sidecars(path.resolve()))


def _file_signature(path: Path) -> tuple[int, ...] | None:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _wal_checksum(data: bytes, order: str, first: int, second: int) -> tuple[int, int]:
    # SQLite's rolling checksum uses pairs of 32-bit words in the byte order
    # specified by the WAL magic, regardless of the frame header byte order.
    for left, right in struct.iter_unpack(order + "II", data):
        first = (first + left + second) & 0xFFFFFFFF
        second = (second + right + first) & 0xFFFFFFFF
    return first, second


def _wal_page_one(path: Path) -> bytes | None:
    """Return page one from the last valid committed WAL transaction, if present.

    WAL locks live in the SHM file. Reading only the WAL leaves reader marks
    untouched, including when SQLite would have to reconstruct missing SHM.
    """
    try:
        stream = path.open("rb")
    except FileNotFoundError:
        return None
    with stream:
        header = stream.read(32)
        if len(header) != 32:
            return None
        magic, format_version, page_size = struct.unpack_from(">III", header)
        if (
            magic not in (0x377F0682, 0x377F0683)
            or format_version != 3007000
            or not 512 <= page_size <= 65536
            or page_size & (page_size - 1)
        ):
            return None
        order = "<" if magic == 0x377F0682 else ">"
        checksum = _wal_checksum(header[:24], order, 0, 0)
        if checksum != struct.unpack_from(">II", header, 24):
            return None

        # Ordinary writes rarely include page one. Find the last candidate
        # commit containing it, skipping all data pages in this first pass.
        # Later commits cannot change the version, so need no checksum work.
        page_one_pending = False
        candidate_end = 32
        while len(frame := stream.read(24)) == 24 and frame[8:16] == header[16:24]:
            page_number, database_size = struct.unpack_from(">II", frame)
            stream.seek(page_size, 1)
            if page_number == 1:
                page_one_pending = True
            if database_size and page_one_pending:
                candidate_end = stream.tell()
                page_one_pending = False

        stream.seek(32)
        pending = committed = None
        while (
            stream.tell() < candidate_end
            and len(frame := stream.read(24)) == 24
            and frame[8:16] == header[16:24]
        ):
            page_number, database_size = struct.unpack_from(">II", frame)
            page = stream.read(page_size)
            if not page_number or len(page) != page_size:
                break
            checksum = _wal_checksum(frame[:8], order, *checksum)
            checksum = _wal_checksum(page, order, *checksum)
            if checksum != struct.unpack_from(">II", frame, 16):
                break
            if page_number == 1:
                pending = page
            if database_size:
                committed = pending
        return committed


def _immutable_uri(path: PurePath) -> str:
    if isinstance(path, PureWindowsPath):
        name = str(path)
        if name.startswith("\\\\?\\"):
            tail = name[4:]
            if tail[:4].upper() == "UNC\\":
                tail = "\\\\" + tail[4:]
            path = PureWindowsPath(tail)
    uri = path.as_uri()
    # SQLite requires an empty URI authority, even for Windows UNC paths.
    if not uri.startswith("file:///"):
        uri = "file:////" + uri.removeprefix("file://")
    return uri + "?mode=ro&immutable=1"


def _preflight(path: Path, busy_timeout_ms: int) -> int:
    """Classify a stable main/WAL snapshot without touching the live journals."""
    resolved = path.resolve()
    wal = Path(f"{resolved}-wal")
    deadline = time.monotonic() + max(0, busy_timeout_ms) / 1000
    while True:
        before = _file_signature(resolved), _file_signature(wal)
        try:
            page = _wal_page_one(wal)
            if page is not None:
                if page[:16] != b"SQLite format 3\x00":
                    raise sqlite3.DatabaseError("invalid database header in WAL")
                version = int.from_bytes(page[60:64], "big", signed=True)
                _check_version(version)
                # Page one is the root of sqlite_schema. An interior root or
                # a leaf with cells means this is an existing unversioned DB.
                if version == 0 and (page[100] != 13 or page[103:105] != b"\x00\x00"):
                    raise RuntimeError("unversioned database already contains tables")
            elif before[0] is None:
                version = 0
            else:
                # SQLite owns the main-file descriptor, so its VFS can preserve
                # other SQLite connections' process locks. Immutable reads avoid
                # creating or changing WAL/SHM even on the final close.
                with closing(sqlite3.connect(_immutable_uri(resolved), uri=True)) as probe:
                    version = _supported_version(probe)
        except (RuntimeError, sqlite3.Error):
            if before == (_file_signature(resolved), _file_signature(wal)):
                raise
        else:
            if before == (_file_signature(resolved), _file_signature(wal)):
                return version
        if time.monotonic() >= deadline:
            raise sqlite3.OperationalError("database changed during schema preflight")
        time.sleep(0.005)


def connect(path: Path | str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the state database.

    `kitshot serve` uses a longer busy timeout: its worker, its syncs and the web pages
    share the database, and a sync holds the write lock for a second or two.
    """
    on_disk = str(path) != ":memory:"
    lock = nullcontext()
    if on_disk:
        path = Path(path)
        version = _preflight(path, busy_timeout_ms)
        if version < LATEST_VERSION:
            lock = file_lock(migration_lock(path))

    conn = None
    try:
        with lock:
            if on_disk and version < LATEST_VERSION:
                # A different opener may have migrated or created this file while
                # we waited. Recheck before opening it for writes.
                _preflight(path, busy_timeout_ms)
            conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
            _supported_version(conn)
            if on_disk:
                conn.execute(f"PRAGMA journal_size_limit = {WAL_SIZE_LIMIT_BYTES}")
                conn.execute("PRAGMA journal_mode = WAL")
            migrate(conn)
        if _unapplied_media_repairs(conn):
            with transaction(conn):
                _repair_media_ids(conn)
        from kitshot.persistence.retention_backfill import backfill_batch

        # Finish tiny legacy databases (and let standalone CLI invocations make progress).
        # The retention service drains larger migrations between cleanup batches.
        for _ in range(5):
            if not backfill_batch(conn, batch_size=16):
                break
        rename_settings(conn)
        return conn
    except BaseException as original:
        if conn is not None:
            try:
                conn.close()
            except sqlite3.Error as cleanup:
                original.add_note(f"Closing the database also failed: {cleanup}")
        raise


def checkpoint_wal(conn: sqlite3.Connection, *, timeout_ms: int = 100) -> tuple[int, int, int]:
    """Checkpoint available frames and try to truncate within the lock-wait budget.

    Returns SQLite's (busy, log frames, checkpointed frames). Frame counts are -1
    when SQLite could not report them.
    """
    try:
        if conn.in_transaction:
            return (0, 0, 0)
        if not conn.execute("PRAGMA database_list").fetchone()[2]:  # main database filename
            return (0, 0, 0)
        conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
        saved_timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        try:
            conn.execute(f"PRAGMA busy_timeout = {max(0, int(timeout_ms))}")
            return tuple(conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
        finally:
            with suppress(sqlite3.Error):
                conn.execute(f"PRAGMA busy_timeout = {saved_timeout}")
    except sqlite3.Error:
        # An open cursor on this connection, for example, can return SQLITE_LOCKED.
        return (1, -1, -1)
