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
from contextlib import ExitStack, closing, nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

from kitshot.persistence.db_backup import backup_locked, sqlite_file_uri
from kitshot.persistence.media_repairs import MEDIA_ID_REPAIRS
from kitshot.persistence.publication import mark_pending
from kitshot.persistence.schema_v43 import CREATE_SCHEMA, CREATE_VERSION
from kitshot.persistence.transactions import transaction
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import file_lock, open_shared_read

MIN_SUPPORTED_VERSION = 40
LATEST_VERSION = 43
WAL_SIZE_LIMIT_BYTES = 16 * 1024 * 1024

# Older interrupted fresh installs already have this table at schema 18.
# The v43 upgrade preserves that recorded origin.
_MODEL_ONBOARDING_SCHEMA = """
CREATE TABLE IF NOT EXISTS model_onboarding (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
    decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
);
"""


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


class UnsupportedSchemaError(RuntimeError):
    """The existing database cannot be opened by this release."""


def _supported_version(conn: sqlite3.Connection) -> int:
    """Validate the effective schema before making any persistent changes."""
    version = schema_version(conn)
    _check_version(version)
    # BEGIN IMMEDIATE reserves page one even for a brand-new empty database.
    # Before that transaction, a committed page already means an existing file.
    if version == 0 and (
        (not conn.in_transaction and conn.execute("PRAGMA page_count").fetchone()[0] != 0)
        or conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone() is not None
    ):
        raise UnsupportedSchemaError("unversioned database is not empty")
    return version


def _check_version(version: int) -> None:
    if version > LATEST_VERSION:
        raise UnsupportedSchemaError(
            f"database schema {version} is newer than this code knows ({LATEST_VERSION})"
        )
    if version != 0 and version < MIN_SUPPORTED_VERSION:
        direction = (
            "See README.md, One-time bridge for Standard schemas 18-39, "
            "starting with recovery-backup --standard."
            if 18 <= version < MIN_SUPPORTED_VERSION
            else "Retain the database and use its matching application."
        )
        raise UnsupportedSchemaError(
            f"database schema {version} is older than the minimum supported version "
            f"({MIN_SUPPORTED_VERSION}). {direction}"
        )


def _execute_migration(conn: sqlite3.Connection, script: str) -> None:
    # executescript implicitly commits an existing transaction. Split using SQLite's
    # parser so trigger bodies and quoted semicolons stay in the same statement.
    statement = ""
    for character in script:
        statement += character
        if character == ";" and sqlite3.complete_statement(statement):
            conn.execute(statement)
            statement = ""
    if statement.strip():
        conn.execute(statement)


def migrate(conn: sqlite3.Connection) -> int:
    """Apply numbered transactions, taking a verified backup before the first mutation."""
    version = _supported_version(conn)
    if version == LATEST_VERSION:
        return version
    filename = conn.execute("PRAGMA database_list").fetchone()[2]
    # Keep the historical numbered commit boundaries for interrupted upgrades.
    # connect serializes competing Kitshot openers with the migration file lock.
    # The SQLite write reservation excludes external writers during the snapshot
    # and first migration. Users must stop older apps before upgrading.
    first = True
    while version < LATEST_VERSION:
        with transaction(conn):
            version = _supported_version(conn)
            if version == LATEST_VERSION:
                break
            if first and filename and version:
                backup_locked(conn, Path(filename), version)
            first = False
            if version == 0:
                number, script = CREATE_VERSION, CREATE_SCHEMA
            else:
                number = version + 1
                upgrade = UPGRADES[number]
                script = upgrade(conn) if callable(upgrade) else upgrade
            _execute_migration(conn, script)
            conn.execute(f"PRAGMA user_version = {number}")
        version = number
    return version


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
        resolved = path.resolve()
        require_outside_fm(
            fm_user_dir, resolved.parent, migration_lock(resolved), *sidecars(resolved)
        )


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
        stream = open_shared_read(path)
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
    return sqlite_file_uri(path, "mode=ro&immutable=1")


def _stable_version(resolved: Path, wal: Path) -> int | None:
    """Return None if either file changed while classifying this snapshot."""
    before = _file_signature(resolved), _file_signature(wal)
    try:
        page = _wal_page_one(wal)
        if page is not None:
            if page[:16] != b"SQLite format 3\x00":
                raise sqlite3.DatabaseError("invalid database header in WAL")
            version = int.from_bytes(page[60:64], "big", signed=True)
            _check_version(version)
            # A committed page one belongs to an existing version-zero file,
            # even when sqlite_schema itself contains no objects.
            if version == 0:
                raise UnsupportedSchemaError("unversioned database is not empty")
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
    return None


def _preflight(path: Path, busy_timeout_ms: int) -> int:
    """Classify a stable main/WAL snapshot without touching the live journals."""
    resolved = path.resolve()
    wal = Path(f"{resolved}-wal")
    deadline = time.monotonic() + max(0, busy_timeout_ms) / 1000
    denial_deadline = None
    while True:
        try:
            version = _stable_version(resolved, wal)
        except PermissionError as exc:
            # On Windows the last close can delete the WAL between stat and open.
            # A denied WAL may contain the only version stamp. Retry the whole pair
            # even if stat still sees the file, but don't wait 60s on a real denial.
            if exc.filename != str(wal) or getattr(exc, "winerror", None) not in (5, 32, 33):
                raise
            now = time.monotonic()
            if denial_deadline is None:
                denial_deadline = min(deadline, now + 0.25)
            if now >= denial_deadline:
                raise
            time.sleep(min(0.005, denial_deadline - now))
            continue
        if version is not None:
            return version
        # A readable but changing snapshot ends this episode of access denial.
        denial_deadline = None
        if time.monotonic() >= deadline:
            raise sqlite3.OperationalError("database changed during schema preflight")
        time.sleep(0.005)


def validate_schema(path: Path, *, busy_timeout_ms: int = 5000) -> None:
    """Refuse an unsupported database without opening it for writes."""
    _preflight(path, busy_timeout_ms)


def connect(path: Path | str, *, busy_timeout_ms: int = 5000) -> sqlite3.Connection:
    """Open (creating if needed) and migrate the state database.

    `kitshot serve` uses a longer busy timeout: its worker, its syncs and the web pages
    share the database, and a sync holds the write lock for a second or two.
    """
    on_disk = str(path) != ":memory:"
    lock = nullcontext()
    if on_disk:
        path = Path(path).resolve()
        version = _preflight(path, busy_timeout_ms)
        if version < LATEST_VERSION:
            lock = file_lock(migration_lock(path))

    conn = None
    try:
        with ExitStack() as stack:
            stack.enter_context(lock)
            if on_disk and version < LATEST_VERSION:
                # A different opener may have migrated or created this file while
                # we waited. Recheck before opening it for writes.
                _preflight(path, busy_timeout_ms)
            conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA busy_timeout = {int(busy_timeout_ms)}")
            effective = _supported_version(conn)
            if (
                on_disk
                and version == LATEST_VERSION
                and (
                    effective < LATEST_VERSION
                    or conn.execute("PRAGMA journal_mode").fetchone()[0] != "wal"
                )
            ):
                # A rollback-journal migration can commit its last schema step before
                # switching to WAL. Serialize the mode change with that opener too.
                stack.enter_context(file_lock(migration_lock(path)))
                _supported_version(conn)
            if on_disk:
                conn.execute(f"PRAGMA journal_size_limit = {WAL_SIZE_LIMIT_BYTES}")
            migrate(conn)
            if on_disk:
                conn.execute("PRAGMA journal_mode = WAL")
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
