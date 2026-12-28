"""Golden schemas built on the v20 snapshot at 787e4fe, including unversioned tables."""

import re

_SQL_TOKEN = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|\w+|\S""", re.DOTALL)


def normalized_sql(sql: str) -> str:
    # ALTER TABLE ... RENAME TO quotes the table name in sqlite_schema.
    sql = re.sub(r'^CREATE TABLE "(\w+)"', r"CREATE TABLE \1", sql)
    return " ".join(
        token if token.startswith(("'", '"')) else token.lower()
        for token in _SQL_TOKEN.findall(sql)
        if not token.startswith(("--", "/*"))
    )


SCHEMA_V20 = """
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

CREATE TABLE custom_portraits (
    career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
    unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
    digest TEXT NOT NULL,
    updated_at TEXT NOT NULL DEFAULT '',
    published INTEGER NOT NULL DEFAULT 0,
    png BLOB NOT NULL,
    PRIMARY KEY (career_id, unique_id)
);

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
    published_background TEXT NOT NULL DEFAULT 'studio',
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
    fm_skin_tone INTEGER CHECK (fm_skin_tone BETWEEN 0 AND 19),
    fm_hair_colour INTEGER CHECK (fm_hair_colour BETWEEN 1 AND 18),
    PRIMARY KEY (career_id, unique_id)
);

CREATE TABLE press_officer_pack_repairs (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    old_uid INTEGER NOT NULL,
    new_uid INTEGER,
    image_id INTEGER NOT NULL,
    PRIMARY KEY (career_id, old_uid)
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

CREATE TABLE settings_history_values (
    id INTEGER PRIMARY KEY REFERENCES settings_history(id) ON DELETE CASCADE,
    inherited_before TEXT NOT NULL,
    inherited_after TEXT NOT NULL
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

CREATE TABLE worker_pack_due (
    career_id INTEGER PRIMARY KEY REFERENCES careers(id) ON DELETE CASCADE,
    generation INTEGER NOT NULL
);

CREATE INDEX image_masks_queue ON image_masks(status, image_id);

CREATE INDEX images_flagged ON images (career_id, unique_id) WHERE flagged_at IS NOT NULL;

CREATE UNIQUE INDEX images_one_current ON images (career_id, unique_id) WHERE is_current = 1;

CREATE INDEX jobs_by_player ON jobs (career_id, unique_id, id);

CREATE UNIQUE INDEX jobs_one_active ON jobs (career_id, unique_id)
    WHERE status IN ('queued', 'running');

CREATE INDEX jobs_queue ON jobs (status, skipped, tier, rank, id);

CREATE INDEX players_by_group ON players (career_id, group_name);

CREATE INDEX players_pinned ON players (career_id, unique_id) WHERE pin IS NOT NULL;

CREATE INDEX sync_runs_by_save ON sync_runs (save_file, save_mtime);

CREATE TRIGGER cancel_replaced_mask AFTER UPDATE OF is_current, master_path ON images
WHEN OLD.is_current=1 AND (NEW.is_current=0 OR NEW.master_path IS NOT OLD.master_path)
BEGIN
    DELETE FROM image_masks WHERE image_id=OLD.id AND master_path=OLD.master_path
        AND status IN ('queued','running');
END;
"""

SCHEMA_V22 = (
    SCHEMA_V20
    + """
CREATE TABLE journalist_pack_repairs (
    career_id INTEGER NOT NULL REFERENCES careers(id),
    old_uid INTEGER NOT NULL,
    new_uid INTEGER,
    image_id INTEGER NOT NULL,
    PRIMARY KEY (career_id, old_uid)
);

CREATE INDEX players_my_club ON players (career_id, unique_id)
    WHERE present = 1 AND in_scope = 1
        AND (at_my_club = 1 OR academy = 1 OR media_role = 'press officer');
"""
)

SCHEMA_V23 = SCHEMA_V22.replace(
    "CHECK (media_role IN ('journalist', 'press officer'))",
    "CHECK (media_role IN ('journalist', 'press officer', 'personal assistant'))",
).replace("media_role = 'press officer'", "media_role IN ('press officer', 'personal assistant')")

SCHEMA_V25 = (
    SCHEMA_V23
    + """
ALTER TABLE players ADD COLUMN outfit_cadence INTEGER NOT NULL DEFAULT 0
    CHECK (outfit_cadence IN (0, 2, 3));
ALTER TABLE players ADD COLUMN staff_team_slot INTEGER;
ALTER TABLE careers ADD COLUMN season_year INTEGER;
ALTER TABLE careers ADD COLUMN season_first TEXT;
ALTER TABLE careers ADD COLUMN season_last TEXT;
ALTER TABLE players ADD COLUMN regular_journalist INTEGER NOT NULL DEFAULT 0
    CHECK (regular_journalist IN (0, 1));
"""
)

SCHEMA_V26 = (
    SCHEMA_V25
    + """
ALTER TABLE images ADD COLUMN outfit_period TEXT;
ALTER TABLE jobs ADD COLUMN target_outfit TEXT;
"""
)

SCHEMA_V27 = (
    SCHEMA_V26
    + """
ALTER TABLE players ADD COLUMN conference_regular INTEGER NOT NULL DEFAULT 0
    CHECK (conference_regular IN (0, 1));
"""
)

SCHEMA_V28 = (
    SCHEMA_V27
    + """
ALTER TABLE players ADD COLUMN youth_coach_only INTEGER NOT NULL DEFAULT 0
    CHECK (youth_coach_only IN (0, 1));
ALTER TABLE players ADD COLUMN outfit_requires_youth_squad INTEGER NOT NULL DEFAULT 0
    CHECK (outfit_requires_youth_squad IN (0, 1));
"""
)

SCHEMA_V29 = (
    SCHEMA_V28
    + """
ALTER TABLE images ADD COLUMN held TEXT;
CREATE TABLE portrait_locks (
    career_id INTEGER NOT NULL REFERENCES careers(id) ON DELETE CASCADE,
    unique_id INTEGER NOT NULL CHECK (unique_id BETWEEN 1 AND 4294967295),
    image_id INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    locked_at TEXT NOT NULL,
    PRIMARY KEY (career_id, unique_id)
);
"""
)

SCHEMA_V30 = (
    SCHEMA_V29
    + """
ALTER TABLE jobs ADD COLUMN drafts INTEGER CHECK (drafts IN (2, 3, 4));
ALTER TABLE images ADD COLUMN applied_at TEXT;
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
"""
)

SCHEMA_V31 = (
    SCHEMA_V30
    + """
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
"""
)

SCHEMA_V32 = (
    SCHEMA_V31
    + """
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
"""
)

SCHEMA_V36 = (
    SCHEMA_V32
    + """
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
CREATE INDEX retention_selected_mask ON images(
    lower(replace(CASE WHEN json_valid(render) THEN json_extract(render,'$.selected_appearance.mask_path') END,char(92),'/'))
) WHERE storage_state IN ('full','archived') AND
    CASE WHEN json_valid(render) THEN json_extract(render,'$.selected_appearance.mask_path') END IS NOT NULL;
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
ALTER TABLE portrait_cleanup_totals ADD COLUMN archived_versions INTEGER NOT NULL DEFAULT 0;
ALTER TABLE portrait_cleanup_totals ADD COLUMN freed_bytes INTEGER NOT NULL DEFAULT 0;
ALTER TABLE portrait_cleanup_totals ADD COLUMN archive_bytes INTEGER NOT NULL DEFAULT 0;
CREATE INDEX retention_legacy_hold ON images(retention_owner)
    WHERE legacy_hold=1 AND storage_state='full';
"""
)

SCHEMA_V37 = (
    SCHEMA_V36
    + """
CREATE INDEX players_present_staff ON players(career_id,staff_job,unique_id)
    WHERE present=1 AND is_staff=1;
CREATE INDEX images_visible_current ON images(id)
    WHERE is_current=1 AND storage_state!='purged';
"""
)

SCHEMA_V38 = (
    SCHEMA_V37
    + """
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
"""
)


SCHEMA_V39 = (
    SCHEMA_V38
    + """
ALTER TABLE jobs DROP COLUMN drafts;
ALTER TABLE jobs ADD COLUMN drafts INTEGER CHECK (drafts IN (1, 2, 3, 4, 8));
"""
)


SCHEMA_V40 = SCHEMA_V39.replace(
    "media_role IN ('journalist', 'press officer', 'personal assistant')",
    "media_role IN ('journalist', 'press officer', 'personal assistant',"
    " 'player liaison officer', 'supporter spokesperson')",
).replace(
    "media_role IN ('press officer', 'personal assistant')",
    "media_role IN ('press officer', 'personal assistant',"
    " 'player liaison officer', 'supporter spokesperson')",
)


SCHEMA_V41 = (
    SCHEMA_V40.replace(
        "media_role IN ('journalist', 'press officer', 'personal assistant',"
        " 'player liaison officer', 'supporter spokesperson')",
        "media_role IN ('journalist', 'press officer', 'personal assistant',"
        " 'player liaison officer', 'supporter spokesperson', 'agent', 'intermediary')",
    )
    + """
DROP TRIGGER dashboard_player_update;
ALTER TABLE players ADD COLUMN agent_status INTEGER CHECK (agent_status BETWEEN 0 AND 255);
ALTER TABLE players ADD COLUMN agent_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_elite_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_elite_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_priority_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_priority_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_max_client_ca INTEGER NOT NULL DEFAULT 0 CHECK (agent_max_client_ca BETWEEN 0 AND 200);
ALTER TABLE players ADD COLUMN agent_my_club_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_my_club_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_my_league_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_my_league_client_count >= 0);
CREATE TRIGGER dashboard_player_update AFTER UPDATE OF present, unique_id, career_id, group_name, at_my_club, is_staff, tracked, pin, youth_team, media_role, in_scope, is_newgen, agent_status, agent_elite_client_count ON players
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
    OLD.is_newgen IS NOT NEW.is_newgen OR
    OLD.agent_status IS NOT NEW.agent_status OR
    OLD.agent_elite_client_count IS NOT NEW.agent_elite_client_count
)
BEGIN
    INSERT INTO dashboard_revisions(scope, revision) VALUES (NEW.career_id, 1)
    ON CONFLICT(scope) DO UPDATE SET revision = revision + 1
    WHERE batch_start IS NULL OR revision = batch_start;
END;
"""
)


SCHEMA_V42 = (
    SCHEMA_V41
    + """
ALTER TABLE players ADD COLUMN agent_adjacent_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_adjacent_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_continental_client_count INTEGER NOT NULL DEFAULT 0 CHECK (agent_continental_client_count >= 0);
ALTER TABLE players ADD COLUMN agent_in_my_continent INTEGER NOT NULL DEFAULT 0 CHECK (agent_in_my_continent IN (0, 1));
"""
)

GOLDEN_SCHEMA = (
    SCHEMA_V42
    + """
CREATE TABLE model_onboarding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
    decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
);
"""
)
