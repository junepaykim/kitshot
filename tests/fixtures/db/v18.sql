-- Frozen _V1 through _V18 from src/kitshot/persistence/db.py at 787e4fe.
-- Build a v0.1.8 schema for upgrade tests.
PRAGMA foreign_keys = ON;
BEGIN;

-- _V1

CREATE TABLE careers (
    id               INTEGER PRIMARY KEY,
    key              TEXT NOT NULL UNIQUE,     -- folder name for this career's picture pack
    display_name     TEXT NOT NULL,
    fingerprint      TEXT NOT NULL,            -- JSON list of hashes of created people
    newgen_min_id    INTEGER,                  -- unique IDs at or above this are newgens
    newgen_id_source TEXT,                     -- 'detected' or 'fallback'
    managed_club_id  INTEGER,
    last_game_date   TEXT,
    last_save_file   TEXT,
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL
);

CREATE TABLE clubs (
    career_id    INTEGER NOT NULL REFERENCES careers(id),
    club_id      INTEGER NOT NULL,             -- the game's unique ID for the club
    name         TEXT NOT NULL,
    gender       TEXT NOT NULL,                -- 'men', 'women' or 'unknown'
    nation_id    INTEGER,
    in_my_league INTEGER NOT NULL DEFAULT 0,
    continental  INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (career_id, club_id)
);

CREATE TABLE players (
    career_id           INTEGER NOT NULL REFERENCES careers(id),
    unique_id           INTEGER NOT NULL,
    name                TEXT NOT NULL,
    birth_date          TEXT,
    age                 INTEGER,
    height_cm           INTEGER,
    ca                  INTEGER NOT NULL,
    pa                  INTEGER,
    is_goalkeeper       INTEGER NOT NULL DEFAULT 0,
    strength            INTEGER,
    club_id             INTEGER,
    loan_parent_club_id INTEGER,
    home_grown_club_ids TEXT NOT NULL DEFAULT '[]',
    club_since          TEXT,      -- club join date, else the in-game date first seen there
    is_newgen           INTEGER NOT NULL,
    in_scope            INTEGER NOT NULL,  -- the chosen football, or a free agent last seen there
    at_my_club          INTEGER NOT NULL,
    in_my_league        INTEGER NOT NULL,
    in_continental      INTEGER NOT NULL,
    first_club_id       INTEGER,   -- club when first seen; NULL if seen in the first sync
    academy             INTEGER NOT NULL,
    present             INTEGER NOT NULL DEFAULT 1,
    first_seen_sync     INTEGER,
    last_seen_sync      INTEGER,
    group_name          TEXT CHECK (group_name IN ('a', 'b', 'c')),
    tracked             INTEGER NOT NULL DEFAULT 0,
    reasons             TEXT NOT NULL DEFAULT '[]',
    pin                 TEXT CHECK (pin IN ('a', 'b', 'c', 'never')),
    PRIMARY KEY (career_id, unique_id)
);
CREATE INDEX players_by_group ON players (career_id, group_name);

CREATE TABLE traits (
    career_id  INTEGER NOT NULL REFERENCES careers(id),
    unique_id  INTEGER NOT NULL,
    version    INTEGER NOT NULL,
    base_seed  INTEGER NOT NULL,
    sheet      TEXT NOT NULL,              -- JSON character sheet
    created_at TEXT NOT NULL,
    PRIMARY KEY (career_id, unique_id, version)
);

CREATE TABLE images (
    id              INTEGER PRIMARY KEY,
    career_id       INTEGER NOT NULL REFERENCES careers(id),
    unique_id       INTEGER NOT NULL,
    version         INTEGER NOT NULL,
    reason          TEXT NOT NULL CHECK (reason IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name      TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    club_id         INTEGER,
    age_band        INTEGER,
    traits_version  INTEGER,
    model           TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    negative_prompt TEXT NOT NULL,
    seed            INTEGER NOT NULL,
    master_path     TEXT,
    published_path  TEXT,
    check_result    TEXT,                  -- JSON
    is_current      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    UNIQUE (career_id, unique_id, version)
);
CREATE UNIQUE INDEX images_one_current ON images (career_id, unique_id) WHERE is_current = 1;

CREATE TABLE jobs (
    id             INTEGER PRIMARY KEY,
    career_id      INTEGER NOT NULL REFERENCES careers(id),
    unique_id      INTEGER NOT NULL,
    kind           TEXT NOT NULL CHECK (kind IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name     TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    manual         INTEGER NOT NULL DEFAULT 0,
    tier           INTEGER NOT NULL,       -- queue order: lower first
    rank           REAL NOT NULL,          -- order within a tier: lower first
    status         TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    target_club_id INTEGER,
    target_band    INTEGER,
    reason         TEXT NOT NULL,
    attempts       INTEGER NOT NULL DEFAULT 0,
    error          TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
-- At most one queued or running job per player: re-running a sync cannot duplicate work.
CREATE UNIQUE INDEX jobs_one_active ON jobs (career_id, unique_id)
    WHERE status IN ('queued', 'running');
CREATE INDEX jobs_queue ON jobs (status, tier, rank, id);

CREATE TABLE settings (
    key        TEXT PRIMARY KEY,
    value      TEXT NOT NULL,              -- JSON
    updated_at TEXT NOT NULL
);

CREATE TABLE sync_runs (
    id          INTEGER PRIMARY KEY,
    career_id   INTEGER REFERENCES careers(id),
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    save_file   TEXT NOT NULL,
    save_mtime  REAL,
    build       TEXT,
    game_date   TEXT,
    counts      TEXT,                      -- JSON
    error       TEXT
);

-- _V2

ALTER TABLE images ADD COLUMN render TEXT;     -- JSON

-- _V3

CREATE INDEX jobs_by_player ON jobs (career_id, unique_id, id);

-- _V4

ALTER TABLE careers ADD COLUMN last_save_mtime REAL;
ALTER TABLE sync_runs ADD COLUMN trigger TEXT;
ALTER TABLE sync_runs ADD COLUMN unsupported INTEGER NOT NULL DEFAULT 0;
UPDATE careers SET last_save_mtime = (
    SELECT MAX(s.save_mtime) FROM sync_runs s WHERE s.career_id = careers.id AND s.error IS NULL
);
CREATE INDEX sync_runs_by_save ON sync_runs (save_file, save_mtime);

-- _V5

ALTER TABLE images ADD COLUMN restored_at TEXT;
ALTER TABLE images ADD COLUMN restored_group TEXT CHECK (restored_group IN ('a', 'b', 'c'));
ALTER TABLE images ADD COLUMN restored_club_id INTEGER;
ALTER TABLE images ADD COLUMN restored_band TEXT;
UPDATE images SET published_path = NULL;

-- _V6

CREATE TABLE images_new (
    id              INTEGER PRIMARY KEY,
    career_id       INTEGER NOT NULL REFERENCES careers(id),
    unique_id       INTEGER NOT NULL,
    version         INTEGER NOT NULL,
    reason          TEXT NOT NULL CHECK (reason IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name      TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    club_id         INTEGER,
    age_band        TEXT,
    traits_version  INTEGER,
    model           TEXT NOT NULL,
    prompt          TEXT NOT NULL,
    negative_prompt TEXT NOT NULL,
    seed            INTEGER NOT NULL,
    master_path     TEXT,
    published_path  TEXT,
    check_result    TEXT,                  -- JSON
    is_current      INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL,
    render          TEXT,
    restored_at     TEXT,
    restored_group  TEXT CHECK (restored_group IN ('a', 'b', 'c')),
    restored_club_id INTEGER,
    restored_band   TEXT,
    UNIQUE (career_id, unique_id, version)
);
INSERT INTO images_new (
    id, career_id, unique_id, version, reason, group_name, club_id, age_band,
    traits_version, model, prompt, negative_prompt, seed, master_path, published_path,
    check_result, is_current, created_at, render, restored_at, restored_group,
    restored_club_id, restored_band
) SELECT
    id, career_id, unique_id, version, reason, group_name, club_id, age_band,
    traits_version, model, prompt, negative_prompt, seed, master_path, published_path,
    check_result, is_current, created_at, render, restored_at, restored_group,
    restored_club_id, restored_band
FROM images;
DROP TABLE images;
ALTER TABLE images_new RENAME TO images;
CREATE UNIQUE INDEX images_one_current ON images (career_id, unique_id) WHERE is_current = 1;
CREATE TABLE jobs_new (
    id             INTEGER PRIMARY KEY,
    career_id      INTEGER NOT NULL REFERENCES careers(id),
    unique_id      INTEGER NOT NULL,
    kind           TEXT NOT NULL CHECK (kind IN ('initial', 'kit', 'age', 'upgrade', 'reroll', 'redraw')),
    group_name     TEXT NOT NULL CHECK (group_name IN ('a', 'b', 'c')),
    manual         INTEGER NOT NULL DEFAULT 0,
    tier           INTEGER NOT NULL,       -- queue order: lower first
    rank           REAL NOT NULL,          -- order within a tier: lower first
    status         TEXT NOT NULL CHECK (status IN ('queued', 'running', 'done', 'failed', 'cancelled')),
    target_club_id INTEGER,
    target_band    TEXT,
    reason         TEXT NOT NULL,
    attempts       INTEGER NOT NULL DEFAULT 0,
    error          TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
INSERT INTO jobs_new (
    id, career_id, unique_id, kind, group_name, manual, tier, rank, status,
    target_club_id, target_band, reason, attempts, error, created_at, updated_at
) SELECT
    id, career_id, unique_id, kind, group_name, manual, tier, rank, status,
    target_club_id, target_band, reason, attempts, error, created_at, updated_at
FROM jobs;
DROP TABLE jobs;
ALTER TABLE jobs_new RENAME TO jobs;
CREATE UNIQUE INDEX jobs_one_active ON jobs (career_id, unique_id)
    WHERE status IN ('queued', 'running');
CREATE INDEX jobs_queue ON jobs (status, tier, rank, id);
CREATE INDEX jobs_by_player ON jobs (career_id, unique_id, id);
ALTER TABLE jobs ADD COLUMN traits_version INTEGER;
ALTER TABLE jobs ADD COLUMN revision INTEGER NOT NULL DEFAULT 0;
ALTER TABLE players ADD COLUMN active_traits_version INTEGER;
UPDATE players SET active_traits_version = COALESCE(
    (SELECT traits_version FROM images WHERE images.career_id = players.career_id
     AND images.unique_id = players.unique_id AND is_current = 1),
    (SELECT MAX(version) FROM traits WHERE traits.career_id = players.career_id
     AND traits.unique_id = players.unique_id)
);

-- _V7

ALTER TABLE players ADD COLUMN personality TEXT;

-- _V8

ALTER TABLE players ADD COLUMN is_staff INTEGER NOT NULL DEFAULT 0;
ALTER TABLE players ADD COLUMN staff_job TEXT;
CREATE TABLE settings_history (
    id      INTEGER PRIMARY KEY,
    at      TEXT NOT NULL,
    label   TEXT NOT NULL,                 -- 'edit' or 'defaults'
    before  TEXT NOT NULL,                 -- JSON {key: override or null}
    after   TEXT NOT NULL,                 -- JSON {key: override or null}
    report  TEXT,                          -- JSON: what the change did to groups and queue
    undone  INTEGER NOT NULL DEFAULT 0
);

-- _V9

CREATE TABLE photos (
    unique_id INTEGER PRIMARY KEY,
    game      INTEGER NOT NULL DEFAULT 0,  -- FM27 ships a photo (its Addressables catalog)
    facepack  INTEGER NOT NULL DEFAULT 0   -- a config.xml outside graphics/kitshot/ maps one
) WITHOUT ROWID;
CREATE TABLE photo_scan (
    id             INTEGER PRIMARY KEY CHECK (id = 1),
    state          TEXT NOT NULL,          -- JSON: catalog version, config.xml files, folders
    game_known     INTEGER NOT NULL,       -- 0: the catalog was unreadable; nobody counts as
                                           -- without a photo
    game           INTEGER NOT NULL,       -- how many IDs FM27 ships a photo for
    facepack       INTEGER NOT NULL,       -- how many IDs facepacks map
    facepack_files INTEGER NOT NULL,       -- how many config.xml files were read
    warnings       TEXT NOT NULL DEFAULT '[]',
    scanned_at     TEXT NOT NULL,
    changed_at     TEXT NOT NULL           -- when the IDs were last read again
);

-- _V10

ALTER TABLE players ADD COLUMN youth_team INTEGER NOT NULL DEFAULT 0;
ALTER TABLE players ADD COLUMN media_role TEXT CHECK (media_role IN ('journalist', 'press officer'));
ALTER TABLE players ADD COLUMN local_media INTEGER NOT NULL DEFAULT 0;
ALTER TABLE players ADD COLUMN female INTEGER;
ALTER TABLE players ADD COLUMN drawn_male INTEGER NOT NULL DEFAULT 0;

-- _V11

ALTER TABLE players DROP COLUMN drawn_male;
UPDATE jobs SET target_band = NULL
    WHERE status IN ('queued', 'running') AND target_band IN ('M1', 'M2', 'M3', 'M4');

-- _V12

ALTER TABLE players ADD COLUMN nation INTEGER;

-- _V13

ALTER TABLE images ADD COLUMN gender TEXT NOT NULL DEFAULT 'woman' CHECK (gender IN ('woman', 'man'));
UPDATE images SET gender = 'man' WHERE age_band IN ('M1', 'M2', 'M3', 'M4');
ALTER TABLE traits ADD COLUMN man_sheet TEXT;

-- _V14

ALTER TABLE clubs ADD COLUMN reputation INTEGER;
ALTER TABLE clubs ADD COLUMN league_id INTEGER;
ALTER TABLE clubs ADD COLUMN league_offset INTEGER;
CREATE TABLE league_stats (
    career_id    INTEGER NOT NULL REFERENCES careers(id),
    scope        TEXT NOT NULL CHECK (scope IN ('league', 'above', 'below', 'continental')),
    competitions TEXT NOT NULL,            -- JSON list of competition IDs
    newgen_ca    TEXT NOT NULL,            -- JSON list: candidates per value 0-200
    newgen_pa    TEXT NOT NULL,
    no_photo_ca  TEXT NOT NULL,
    no_photo_pa  TEXT NOT NULL,
    game_date    TEXT,
    PRIMARY KEY (career_id, scope)
);
ALTER TABLE images ADD COLUMN aspect TEXT NOT NULL DEFAULT '3:4' CHECK (aspect IN ('3:4', '1:1'));

-- _V15

INSERT INTO settings (key, value, updated_at)
SELECT 'picture.aspect', '"3:4"', strftime('%Y-%m-%dT%H:%M:%S+00:00', 'now')
WHERE EXISTS (SELECT 1 FROM images)
  AND NOT EXISTS (SELECT 1 FROM settings WHERE key = 'picture.aspect');

-- _V16

ALTER TABLE players ADD COLUMN why TEXT;
CREATE INDEX players_pinned ON players (career_id, unique_id) WHERE pin IS NOT NULL;

-- _V17

ALTER TABLE images ADD COLUMN flagged_at TEXT;
CREATE INDEX images_flagged ON images (career_id, unique_id) WHERE flagged_at IS NOT NULL;
ALTER TABLE jobs ADD COLUMN skipped INTEGER NOT NULL DEFAULT 0;
DROP INDEX jobs_queue;
CREATE INDEX jobs_queue ON jobs (status, skipped, tier, rank, id);

-- _V18

INSERT INTO settings (key, value, updated_at)
SELECT 'style.model', '"animagine"', strftime('%Y-%m-%dT%H:%M:%S+00:00', 'now')
WHERE EXISTS (SELECT 1 FROM images)
  AND NOT EXISTS (SELECT 1 FROM settings WHERE key = 'style.model');
INSERT INTO settings (key, value, updated_at)
SELECT 'style.gender', '"woman"', strftime('%Y-%m-%dT%H:%M:%S+00:00', 'now')
WHERE EXISTS (SELECT 1 FROM images)
  AND NOT EXISTS (SELECT 1 FROM settings WHERE key = 'style.gender');

PRAGMA user_version = 18;
COMMIT;
