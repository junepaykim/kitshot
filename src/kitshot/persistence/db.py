"""SQLite state database, schema upgrades and transactions.

Connections use autocommit. Group writes with `transaction`. PRAGMA user_version
records the last schema version installed. Setting conversions run at every connect.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kitshot.persistence.publication import mark_pending
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import file_lock

BASELINE_VERSION = 18
LATEST_VERSION = 21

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

CREATE INDEX images_flagged ON images (career_id, unique_id)
    WHERE flagged_at IS NOT NULL;

CREATE UNIQUE INDEX images_one_current ON images (career_id, unique_id)
    WHERE is_current = 1;

CREATE INDEX jobs_by_player ON jobs (career_id, unique_id, id);

CREATE UNIQUE INDEX jobs_one_active ON jobs (career_id, unique_id)
    WHERE status IN ('queued', 'running');

CREATE INDEX jobs_queue ON jobs (status, skipped, tier, rank, id);

CREATE INDEX players_by_group ON players (career_id, group_name);

CREATE INDEX players_pinned ON players (career_id, unique_id)
    WHERE pin IS NOT NULL;

CREATE INDEX sync_runs_by_save ON sync_runs (save_file, save_mtime);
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

UPGRADES: dict[int, str | Callable[[sqlite3.Connection], str]] = {
    19: _V19,
    20: _upgrade_20,
    21: _V21,
}

# The active career: the one whose save was written last (spec section 8). A career synced
# without a save time (tests, old rows) falls back to when it was synced.
ACTIVE_CAREER_ORDER = "last_save_mtime IS NULL, last_save_mtime DESC, updated_at DESC, id DESC"


def active_career_id(conn: sqlite3.Connection) -> int | None:
    row = conn.execute(f"SELECT id FROM careers ORDER BY {ACTIVE_CAREER_ORDER} LIMIT 1").fetchone()
    return row[0] if row else None


def schema_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def migrate(conn: sqlite3.Connection) -> int:
    """Apply pending migrations, each in its own transaction. Returns the new version.

    It reads the version first and does not lock it: `connect` holds `migration_lock` for a
    database that other connections may be opening at the same time."""
    version = schema_version(conn)
    if version > LATEST_VERSION:
        raise RuntimeError(
            f"database schema {version} is newer than this code knows ({LATEST_VERSION})"
        )
    if 1 <= version < BASELINE_VERSION:
        raise RuntimeError(
            f"database schema {version} is older than the minimum supported version ({BASELINE_VERSION})"
        )
    if version == 0:
        if (
            conn.execute(
                "SELECT 1 FROM sqlite_schema WHERE name NOT LIKE 'sqlite_%' LIMIT 1"
            ).fetchone()
            is not None
        ):
            raise RuntimeError("unversioned database already contains tables")
        conn.executescript(
            f"BEGIN;\n{_BASELINE_V18}\nPRAGMA user_version = {BASELINE_VERSION};\nCOMMIT;"
        )
        version = BASELINE_VERSION
    for number in range(version + 1, LATEST_VERSION + 1):
        upgrade = UPGRADES[number]
        script = upgrade(conn) if callable(upgrade) else upgrade
        conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {number};\nCOMMIT;")
    return schema_version(conn)


# Rename or convert settings at every connect without raising the schema version: older
# installations may share this database. They warn and skip unknown keys but reject newer schemas.


def _at_least(value: Any) -> Any:
    """An old "strictly above" number N as "at least" N+1, so the same people stay picked
    (Phase 16); above 200 picks nobody, so 200 becomes "-"."""
    if isinstance(value, bool) or not isinstance(value, int):
        return value
    return value + 1 if value < 200 else "-"


_OLD_DETAIL = {"1344x1728": "x1.5", "1152x1472": "smaller"}


@dataclass(frozen=True, slots=True)
class Conversion:
    """An old setting and the key and value it becomes."""

    new_key: str
    convert: Callable[[Any], Any]
    old_values: tuple[Any, ...] = ()
    """For a conversion that keeps its key: the old values that need converting."""
    extra_keys: tuple[str, ...] = ()
    """Other settings that inherited the same value when the old control was split."""


CONVERTED_SETTINGS: dict[str, Conversion] = {
    "style.gender": Conversion(
        "style.player_gender",
        lambda v: {"man": "male", "woman": "female"}.get(v) if isinstance(v, str) else None,
        extra_keys=("style.staff_gender",),
    ),
    **{
        f"groups.{g}.detail_pass": Conversion(
            f"groups.{g}.detail_size", lambda v: {True: "x1.5", False: "off"}.get(v)
        )
        for g in ("a", "b", "c")
    },
    **{
        f"groups.{g}.detail_size": Conversion(
            f"groups.{g}.detail_size", lambda v: _OLD_DETAIL.get(v, v), tuple(_OLD_DETAIL)
        )
        for g in ("a", "b", "c")
    },
    "groups.a.ca_above": Conversion("cutoffs.everywhere.a_ca", _at_least),
    "groups.a.pa_above": Conversion("cutoffs.everywhere.a_pa", _at_least),
    "groups.b.any_ca_above": Conversion("cutoffs.everywhere.b_ca", _at_least),
    "groups.b.any_pa_above": Conversion("cutoffs.everywhere.b_pa", _at_least),
    "groups.b.league_ca_above": Conversion("cutoffs.manual.b_ca", _at_least),
    "groups.b.league_pa_above": Conversion("cutoffs.manual.b_pa", _at_least),
    "groups.c.league_ca_above": Conversion("cutoffs.manual.c_ca", _at_least),
    "groups.c.league_pa_above": Conversion("cutoffs.manual.c_pa", _at_least),
    "groups.b.my_academy": Conversion("cutoffs.my_club.academy_alumni", lambda v: v),
    "youth.enabled": Conversion(
        "cutoffs.my_club.youth", lambda v: {True: "b", False: "a"}.get(v, v)
    ),
    "cutoffs.adjacent_light": Conversion("cutoffs.light_below", lambda v: v),
    "eligibility.mens_football_only": Conversion(
        "eligibility.football", lambda v: {True: "men", False: "all"}.get(v)
    ),
}
"""Old key to what it becomes. The detail-pass switch used 1344x1728 when on (now "x1.5").
Phase 16: thresholds "strictly above" N became "at least" N+1, group A's and B's "any club"
numbers the global cuts, the league numbers the manual set; `youth.enabled` off put the youth
teams in A with the first team. The one switch for the leagues above and below became two
(user, 2026-11-22): the league above's is on by default, so the old switch carries over to the
league below's. The men's-football-only switch became a choice of men, women or all
(user, 2026-11-29)."""
RENAMED_SETTINGS = CONVERTED_SETTINGS
"""The earlier name of CONVERTED_SETTINGS."""


def _history_marks() -> tuple[str, list[str]]:
    """A WHERE clause finding history entries that hold an old key or an old value."""
    likes: list[str] = []
    for old_key, c in CONVERTED_SETTINGS.items():
        if c.new_key != old_key:
            likes.append(f'%"{old_key}"%')
        else:
            likes += [f'%"{old_key}": {json.dumps(v)}%' for v in c.old_values]
    clause = " OR ".join("before LIKE ? OR after LIKE ?" for _ in likes)
    return clause, [x for like in likes for x in (like, like)]


def _stale_override(key: str, value: Any) -> bool:
    c = CONVERTED_SETTINGS.get(key)
    if c is None:
        return False
    return c.new_key != key or value in c.old_values


def rename_settings(conn: sqlite3.Connection) -> int:
    """Rename or convert old settings in the overrides and in the settings history; return
    how many overrides changed. A quick read first: with nothing to convert, nothing is written,
    so a connection takes no write lock for it. An old key written again later (by an older
    Kitshot) replaces the new one, as the later change. History entries are converted the same
    way, so Undo still works across the change."""
    old_keys = list(CONVERTED_SETTINGS)
    marks, likes = _history_marks()
    candidates = conn.execute(
        f"SELECT key, value FROM settings WHERE key IN ({', '.join('?' * len(old_keys))})",
        old_keys,
    ).fetchall()
    stale = [r for r in candidates if _stale_override(r[0], json.loads(r[1]))]
    history = conn.execute(
        f"SELECT 1 FROM settings_history WHERE {marks} LIMIT 1", likes
    ).fetchone()
    if not stale and history is None:
        return 0
    changed = 0
    with transaction(conn):
        for old_key, c in CONVERTED_SETTINGS.items():
            row = conn.execute(
                "SELECT value, updated_at FROM settings WHERE key = ?", (old_key,)
            ).fetchone()
            if row is not None and _stale_override(old_key, json.loads(row[0])):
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
                    if old_key in side and (c.new_key != old_key or side[old_key] in c.old_values):
                        value = side.pop(old_key)
                        for key in (c.new_key, *c.extra_keys):
                            side.setdefault(key, None if value is None else c.convert(value))
                sides.append(json.dumps(side))
            conn.execute(
                "UPDATE settings_history SET before = ?, after = ? WHERE id = ?",
                (*sides, entry[0]),
            )
    return changed


def _press_officer_ids_corrected(conn: sqlite3.Connection) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = 'press_officer_pack_repairs'"
        ).fetchone()
        is not None
    )


def _repair_press_officer_ids(conn: sqlite3.Connection) -> None:
    """Move each legacy press officer's history to the ID used in FM27's portraits."""
    # Another process may have finished the repair before we acquired the write lock.
    if _press_officer_ids_corrected(conn):
        return
    conn.execute(
        "CREATE TABLE press_officer_pack_repairs (career_id INTEGER NOT NULL REFERENCES careers(id),"
        " old_uid INTEGER NOT NULL, new_uid INTEGER, image_id INTEGER NOT NULL,"
        " PRIMARY KEY (career_id, old_uid))"
    )
    # Descending order frees the next ID first when two legacy officers are adjacent.
    officers = conn.execute(
        "SELECT career_id, unique_id FROM players WHERE media_role = 'press officer'"
        " ORDER BY career_id, unique_id DESC"
    ).fetchall()
    tables = ("players", "traits", "images", "jobs")
    for career_id, old_uid in officers:
        new_uid = old_uid + 1
        key = (career_id, old_uid)
        occupied = any(
            conn.execute(
                f"SELECT 1 FROM {table} WHERE career_id = ? AND unique_id = ? LIMIT 1",
                (career_id, new_uid),
            ).fetchone()
            for table in tables
        )
        conn.execute(
            "INSERT INTO press_officer_pack_repairs (career_id, old_uid, new_uid, image_id)"
            " SELECT career_id, unique_id, ?, id FROM images"
            " WHERE career_id = ? AND unique_id = ? AND is_current = 1",
            (None if occupied else new_uid, *key),
        )
        if occupied:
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
                "UPDATE jobs SET status = 'cancelled', error = 'press officer ID already in use'"
                " WHERE career_id = ? AND unique_id = ? AND status IN ('queued', 'running')",
                key,
            )
            continue
        # The stored master and candidate paths still point to the original files.
        for table in tables:
            conn.execute(
                f"UPDATE {table} SET unique_id = ? WHERE career_id = ? AND unique_id = ?",
                (new_uid, *key),
            )
    if conn.execute("SELECT 1 FROM press_officer_pack_repairs LIMIT 1").fetchone():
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


def check_database_path(path: Path, fm_user_dir: Path | None) -> None:
    """Opening SQLite may create its parent, migration lock, journal and WAL files."""
    if fm_user_dir is None or str(path) == ":memory:":
        return

    def sidecars(base: Path) -> tuple[Path, ...]:
        return tuple(Path(f"{base}{suffix}") for suffix in ("-journal", "-wal", "-shm"))

    require_outside_fm(fm_user_dir, path.parent, path, migration_lock(path), *sidecars(path))
    if path.is_symlink():  # SQLite may use the resolved DB name for its sidecars.
        require_outside_fm(fm_user_dir, *sidecars(path.resolve()))


def connect(path: Path | str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the state database.

    `kitshot serve` uses a longer busy timeout: its worker, its syncs and the web pages
    share the database, and a sync holds the write lock for a second or two.
    """
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
    on_disk = str(path) != ":memory:"
    if on_disk and schema_version(conn) < LATEST_VERSION:
        # The app's processes may open a new or older database at once (the first start, or
        # after an update): one switches it to WAL and migrates at a time, and the next reads
        # the version again under the lock, so it finds nothing left to apply instead of
        # applying the same migration twice (or failing to switch while the other does).
        with file_lock(migration_lock(Path(path))):
            conn.execute("PRAGMA journal_mode = WAL")
            migrate(conn)
    else:
        if on_disk:
            conn.execute("PRAGMA journal_mode = WAL")  # already, once it has been migrated
        migrate(conn)  # nothing to apply, or a newer schema, which it refuses
    if not _press_officer_ids_corrected(conn):
        with transaction(conn):
            _repair_press_officer_ids(conn)
    rename_settings(conn)
    return conn


@contextmanager
def transaction(
    conn: sqlite3.Connection, *, rollback: bool = False
) -> Iterator[sqlite3.Connection]:
    """Run a block in one write transaction. With rollback=True nothing is kept (dry runs)."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield conn
        conn.execute("ROLLBACK" if rollback else "COMMIT")
    except BaseException as original:
        try:
            if conn.in_transaction:  # SQLite can roll back a failed statement itself.
                conn.execute("ROLLBACK")
        except sqlite3.Error as cleanup:
            original.add_note(f"Rolling back the transaction also failed: {cleanup}")
        raise
