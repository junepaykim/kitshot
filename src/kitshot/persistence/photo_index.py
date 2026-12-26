"""The last successful FM photo scan and its indexed portrait IDs in SQLite."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from kitshot.persistence.role_filters import AGENT_ROLES_SQL, CLUB_SUPPORT_ROLES_SQL

if TYPE_CHECKING:
    from kitshot.datasource.photos import PhotoScan


@dataclass(frozen=True, slots=True)
class PhotoStatus:
    """What the last stored scan found."""

    game_known: bool
    """FM27's photo list was read. If not, no one counts as without a photo."""
    facepack_complete: bool
    """External coverage is complete. Known mappings survive a failed refresh."""
    game: int
    facepack: int
    facepack_files: int
    scanned_at: str
    changed_at: str
    """When the IDs last changed: a game update, or a facepack added, changed or removed."""
    warnings: tuple[str, ...]

    @property
    def coverage_known(self) -> bool:
        """Absence from the index confirms that the person has no other portrait."""
        return self.game_known and self.facepack_complete


def dashboard_revision(conn: sqlite3.Connection, career_id: int) -> tuple[int, int]:
    """Committed roster and global photo generations in the caller's read snapshot.

    Missing markers represent generation zero, including a populated database just
    upgraded to v38. Keep this SELECT and the count query in one read transaction.
    """
    roster, photos = conn.execute(
        "SELECT coalesce((SELECT revision FROM dashboard_revisions WHERE scope=?),0),"
        " coalesce((SELECT revision FROM dashboard_revisions WHERE scope='photos'),0)",
        (str(career_id),),
    ).fetchone()
    return roster, photos


@contextmanager
def revision_batch(conn: sqlite3.Connection, scope: int | str, *, bulk: bool) -> Iterator[None]:
    """Allow the first changed row in a bulk operation to advance this generation once.

    The savepoint keeps the temporary ceiling private, including with an autocommit
    caller. Unrelated writers and single-row SQL need no application-side marking.
    """
    if not bulk:
        yield
        return
    conn.execute("SAVEPOINT dashboard_batch")
    try:
        outer = conn.execute(
            "INSERT INTO dashboard_revisions(scope,revision,batch_start) VALUES (?,0,0)"
            " ON CONFLICT(scope) DO UPDATE SET batch_start=revision WHERE batch_start IS NULL",
            (str(scope),),
        ).rowcount
        yield
        if outer:
            conn.execute(
                "UPDATE dashboard_revisions SET batch_start=NULL WHERE scope=?", (str(scope),)
            )
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK TO dashboard_batch")
            conn.execute("RELEASE dashboard_batch")
        raise
    else:
        conn.execute("RELEASE dashboard_batch")


def _replace_photos(
    conn: sqlite3.Connection, game: frozenset[int], facepack: frozenset[int]
) -> None:
    rows = ((uid, int(uid in game), int(uid in facepack)) for uid in sorted(game | facepack))
    if conn.execute("SELECT 1 FROM photos LIMIT 1").fetchone() is None:
        conn.executemany("INSERT INTO photos(unique_id,game,facepack) VALUES (?,?,?)", rows)
        return
    # Changing a source flag alone does not change membership in the dashboard join.
    # Keep matching IDs in place, even when a scanner rebuilt its entire index.
    conn.execute("CREATE TEMP TABLE scanned_photos(uid INTEGER PRIMARY KEY, game, facepack)")
    try:
        conn.executemany("INSERT INTO scanned_photos VALUES (?,?,?)", rows)
        conn.execute("DELETE FROM photos WHERE unique_id NOT IN (SELECT uid FROM scanned_photos)")
        conn.execute(
            "INSERT INTO photos(unique_id,game,facepack) SELECT uid,game,facepack FROM scanned_photos WHERE 1"
            " ON CONFLICT(unique_id) DO UPDATE SET game=excluded.game,facepack=excluded.facepack"
            " WHERE photos.game != excluded.game OR photos.facepack != excluded.facepack"
        )
    finally:
        conn.execute("DROP TABLE IF EXISTS temp.scanned_photos")


def stored_state(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT state FROM photo_scan WHERE id = 1").fetchone()
    return json.loads(row[0]) if row else None


def store(conn: sqlite3.Connection, result: PhotoScan) -> bool:
    """Store a scan in the caller's transaction. Returns whether an index was refreshed."""
    if result.base_state is not None and result.base_state != (stored_state(conn) or {}):
        # A watcher and a save sync can inspect the same files concurrently. Keep whichever
        # snapshot was committed first; the next watcher pass picks up any subsequent edits.
        return False
    with revision_batch(conn, "photos", bulk=result.index is not None):
        return _store_scan(conn, result)


def _store_scan(conn: sqlite3.Connection, result: PhotoScan) -> bool:
    now = datetime.now(UTC).isoformat(timespec="seconds")
    state = json.dumps(result.state)
    idx = result.index
    if result.error is not None:
        # External coverage has unknown absences. Keep its last known positives and counts.
        warnings = [result.error, *(idx.warnings if idx else ())]
        conn.execute(
            "INSERT INTO photo_scan (id, state, game_known, game, facepack, facepack_files,"
            " warnings, scanned_at, changed_at) VALUES (1, ?, 0, 0, 0, 0, ?, ?, ?)"
            " ON CONFLICT (id) DO UPDATE SET state = excluded.state,"
            " warnings = excluded.warnings, scanned_at = excluded.scanned_at",
            (state, json.dumps(warnings), now, now),
        )
        if idx is None:
            return False
        if idx.game is None:
            conn.execute("UPDATE photo_scan SET game_known = 0 WHERE id = 1")
            return False
        # FM's catalog is independent of the failing pack, including on the very first scan.
        kept = frozenset(
            r[0] for r in conn.execute("SELECT unique_id FROM photos WHERE facepack = 1")
        )
        _replace_photos(conn, idx.game, kept)
        conn.execute(
            "UPDATE photo_scan SET game_known = 1, game = ?, changed_at = ? WHERE id = 1",
            (len(idx.game), now),
        )
        return True
    if idx is None:
        conn.execute("UPDATE photo_scan SET state = ?, scanned_at = ? WHERE id = 1", (state, now))
        return False
    game = idx.game
    if game is None:
        # A catalog read failure cannot disprove a previously confirmed native portrait.
        game = frozenset(r[0] for r in conn.execute("SELECT unique_id FROM photos WHERE game = 1"))
    _replace_photos(conn, game, idx.facepack)
    conn.execute(
        "INSERT INTO photo_scan (id, state, game_known, game, facepack, facepack_files,"
        " warnings, scanned_at, changed_at) VALUES (1, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (id) DO UPDATE SET state = excluded.state,"
        " game_known = excluded.game_known, game = excluded.game,"
        " facepack = excluded.facepack, facepack_files = excluded.facepack_files,"
        " warnings = excluded.warnings, scanned_at = excluded.scanned_at,"
        " changed_at = excluded.changed_at",
        (
            state,
            int(idx.game is not None),
            len(game),
            len(idx.facepack),
            len(result.state["configs"]),
            json.dumps(list(idx.warnings)),
            now,
            now,
        ),
    )
    return True


def status(conn: sqlite3.Connection) -> PhotoStatus | None:
    """The last stored scan, or None before the first sync that scanned."""
    r = conn.execute(
        "SELECT game_known, game, facepack, facepack_files, warnings, scanned_at, changed_at,"
        " json_extract(state, '$.facepack_incomplete') AS incomplete,"
        " json_extract(state, '$.retry') AS retry"
        " FROM photo_scan WHERE id = 1"
    ).fetchone()
    if r is None:
        return None
    warnings = tuple(json.loads(r["warnings"]))
    # v0.2.0 used the same retry flag for catalog and external failures.
    incomplete = r["incomplete"] or (
        r["retry"] and any(w.startswith("Could not scan external facepacks") for w in warnings)
    )
    return PhotoStatus(
        game_known=bool(r["game_known"]),
        facepack_complete=not incomplete,
        game=r["game"],
        facepack=r["facepack"],
        facepack_files=r["facepack_files"],
        scanned_at=r["scanned_at"],
        changed_at=r["changed_at"],
        warnings=warnings,
    )


_GROUP_COUNTS = f"""
    COUNT(*) FILTER (WHERE group_name = 'a') AS a,
    COUNT(*) FILTER (WHERE group_name = 'a' AND at_my_club) AS a_my_club,
    COUNT(*) FILTER (WHERE group_name = 'b') AS b,
    COUNT(*) FILTER (WHERE group_name = 'c') AS c,
    SUM(tracked) AS tracked, COUNT(pin) AS pinned,
    COUNT(*) FILTER (WHERE group_name = 'a'
                     AND (is_staff OR media_role IN ({CLUB_SUPPORT_ROLES_SQL}))) AS a_staff,
    SUM(youth_team) AS youth,
    COUNT(*) FILTER (WHERE group_name IS NOT NULL
                     AND media_role NOT IN ({CLUB_SUPPORT_ROLES_SQL}, {AGENT_ROLES_SQL})) AS media,
    COUNT(*) FILTER (WHERE group_name IS NOT NULL AND media_role = 'agent') AS agents,
    COUNT(*) FILTER (WHERE group_name IS NOT NULL AND media_role = 'intermediary') AS intermediaries,
    COUNT(*) FILTER (WHERE group_name = 'a' AND media_role IN ({AGENT_ROLES_SQL})) AS a_agents,
    COUNT(*) FILTER (WHERE group_name IS NOT NULL AND media_role = 'agent'
                     AND (agent_status = 2 OR agent_elite_client_count >= 3)) AS super_agents,
    COUNT(*) FILTER (WHERE group_name IS NOT NULL AND media_role = 'intermediary'
                     AND agent_status = 3) AS top_intermediaries,
"""


def player_counts(
    conn: sqlite3.Connection, career_id: int, *, include_groups: bool = False
) -> dict[str, int]:
    """A career's pre-existing players in scope, staff left out: with a photo, without one,
    and those without one that the rules put in a group outside my club (unpinned). All 0
    until FM27's photo list has been read. The dashboard also counts groups across the whole
    present roster, sharing the roster scan with the photo counts."""
    s = status(conn)
    known = s is not None and s.coverage_known
    if not known and not include_groups:
        return {"with_photo": 0, "without_photo": 0, "without_photo_picked": 0}
    row = conn.execute(
        f"""
        WITH roster AS (
            SELECT group_name, at_my_club, is_staff, tracked, pin, youth_team, media_role,
                   agent_status, agent_elite_client_count,
                   CASE WHEN :known AND in_scope = 1 AND is_newgen = 0
                             AND is_staff = 0 AND media_role IS NULL THEN unique_id END AS photo_id
            FROM players WHERE career_id = :career AND present = 1
        )
        SELECT {_GROUP_COUNTS if include_groups else ""}
               COUNT(ph.unique_id) AS with_photo,
               COUNT(p.photo_id) - COUNT(ph.unique_id) AS without_photo,
               COUNT(*) FILTER (WHERE p.group_name IS NOT NULL AND p.at_my_club = 0
                                AND p.pin IS NULL AND p.photo_id IS NOT NULL
                                AND ph.unique_id IS NULL) AS without_photo_picked
        FROM roster p LEFT JOIN photos ph ON ph.unique_id = p.photo_id
        {"" if include_groups else "WHERE p.photo_id IS NOT NULL"}
        """,
        {"known": known, "career": career_id},
    ).fetchone()
    return {k: v or 0 for k, v in dict(row).items()}
