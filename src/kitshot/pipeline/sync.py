"""Store a save snapshot, classify players and plan jobs in one transaction.

A dry run performs the same work and rolls it back.
"""

from __future__ import annotations

import json
import sqlite3
from bisect import bisect_left
from collections import Counter
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from operator import attrgetter
from typing import Any

from kitshot.core.identity import (
    FINGERPRINT_SIZE,
    Person,
    best_career,
    career_key,
    detect_newgen_boundary,
    fingerprint,
    person_hash,
)
from kitshot.core.records import CLUB_SUPPORT_ROLES, Snapshot
from kitshot.core.settings_values import Settings
from kitshot.datasource.photos import PhotoScan
from kitshot.persistence import db, jobs, league_stats, photo_index, publication
from kitshot.persistence.db import transaction
from kitshot.persistence.jobs import QUEUE_ORDER
from kitshot.pipeline import reclassification
from kitshot.pipeline.sync_ingest import (
    IngestPlan,
    _iso,
    agent_exposure_complete,
    legacy_agent_exposure_sync,
    prepare_ingest,
)

_FM_27_2_1_BUILD = "27.2.1+2536568"
_FM_27_2_1_READER_REVISION = 1
_SAVE_MTIME_TOLERANCE = 0.001


@dataclass(frozen=True, slots=True)
class Career:
    id: int
    key: str
    display_name: str
    newgen_min_id: int | None
    newgen_id_source: str | None
    is_new: bool
    previous_managed_club_id: int | None = None
    previous_game_date: date | None = None


@dataclass(frozen=True, slots=True)
class QueueEntry:
    job_id: int
    unique_id: int
    name: str
    club: str | None
    ca: int
    pa: int | None
    kind: str
    group: str
    tier: int
    reason: str
    player_reasons: tuple[str, ...]


@dataclass
class SyncReport:
    dry_run: bool
    career: Career
    save_file: str
    build: str
    game_date: date | None
    managed_club: str | None
    managed_club_gender: str | None
    my_league_clubs: int
    continental_clubs: int
    counts: dict[str, int]
    enqueued: Counter[tuple[str, str]]
    updated: int
    cancelled: int
    queue: list[QueueEntry]
    warnings: list[str] = field(default_factory=list)
    table: list[dict[str, Any]] = field(default_factory=list)
    new_at_my_club: int = 0
    """Players at my club who were not there at the career's previous sync (youth intake,
    signings, loans in). Their jobs go to the front of the automatic queue. 0 on a first sync."""
    new_staff: int = 0
    """People on my club's staff who were not at the career's previous sync. 0 on a first sync."""
    leagues: list[league_stats.FoundLeague] = field(default_factory=list)
    """The leagues found for the cutoffs (my league, above, below, continental), each named by
    its best-known clubs."""
    club_changes: dict[str, int] = field(default_factory=dict)


@dataclass
class _SaveIdentity:
    people: list[Person]
    hashes: set[str]
    detected_boundary: int | None

    @classmethod
    def of(cls, snapshot: Snapshot) -> _SaveIdentity:
        people = [Person(p.unique_id, p.name, p.birth_date) for p in snapshot.players]
        people.sort(key=attrgetter("unique_id"))
        hashes = {person_hash(p) for p in people}
        hashes.update(fingerprint((), None, snapshot.meta.file_name))
        return cls(people, hashes, detect_newgen_boundary(p.unique_id for p in people))

    def sample(self, boundary: int | None, file_name: str) -> tuple[str, ...]:
        # The stored boundary may differ from today's detected one. Look up only the
        # fingerprint sample under the lock, even when settings or career matching change.
        start = (
            len(self.people)
            if boundary is None
            else bisect_left(self.people, boundary, key=attrgetter("unique_id"))
        )
        return fingerprint(self.people[start : start + FINGERPRINT_SIZE], boundary, file_name)


def _matching_career(
    conn: sqlite3.Connection, identity: _SaveIdentity, display: str
) -> Career | None:
    rows = conn.execute(
        "SELECT id, key, fingerprint, newgen_min_id, newgen_id_source,"
        " managed_club_id, last_game_date FROM careers"
    ).fetchall()
    match = best_career(((r["id"], json.loads(r["fingerprint"])) for r in rows), identity.hashes)
    for row in rows:
        if row["id"] == match:
            previous_date = row["last_game_date"]
            return Career(
                match,
                row["key"],
                display,
                row["newgen_min_id"],
                row["newgen_id_source"],
                is_new=False,
                previous_managed_club_id=row["managed_club_id"],
                previous_game_date=date.fromisoformat(previous_date) if previous_date else None,
            )
    return None


def resolve_career(
    conn: sqlite3.Connection, snapshot: Snapshot, settings: Settings
) -> tuple[Career, list[str]]:
    """Find the career this save belongs to, or create it."""
    identity = _SaveIdentity.of(snapshot)
    display = snapshot.meta.save_name or snapshot.meta.file_name
    return _store_career(
        conn, snapshot, settings, identity, _matching_career(conn, identity, display)
    )


def _store_career(
    conn: sqlite3.Connection,
    snapshot: Snapshot,
    settings: Settings,
    identity: _SaveIdentity,
    existing: Career | None,
) -> tuple[Career, list[str]]:
    warnings: list[str] = []
    detected = identity.detected_boundary
    file_name = snapshot.meta.file_name
    now = jobs.now()
    display = snapshot.meta.save_name or file_name

    if existing is None:
        if detected is not None:
            boundary, source = detected, "detected"
        else:
            boundary, source = settings.newgen.fallback_min_unique_id, "fallback"
            warnings.append(
                "no clear gap between database and created IDs; using the configured "
                f"newgen boundary {boundary:,}"
            )
        fp = identity.sample(boundary, file_name)
        key = career_key(fp)
        taken = {r[0] for r in conn.execute("SELECT key FROM careers")}
        suffix = 2
        while key in taken:
            key = f"{career_key(fp)}-{suffix}"
            suffix += 1
        cur = conn.execute(
            "INSERT INTO careers (key, display_name, fingerprint, newgen_min_id, newgen_id_source,"
            " managed_club_id, last_game_date, last_save_file, created_at, updated_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                key,
                display,
                json.dumps(fp),
                boundary,
                source,
                snapshot.managed_club_id,
                _iso(snapshot.meta.game_date),
                file_name,
                now,
                now,
            ),
        )
        assert cur.lastrowid is not None
        return Career(cur.lastrowid, key, display, boundary, source, True), warnings

    boundary = existing.newgen_min_id
    if detected is not None and boundary is not None and detected < boundary:
        warnings.append(
            f"IDs from {detected:,} look game-created, but this career keeps its newgen "
            f"boundary of {boundary:,}: players below it who were in its first save do not "
            "count as newgens"
        )
    # Refresh the fingerprint so it follows the career as created people retire.
    conn.execute(
        "UPDATE careers SET fingerprint = ?, display_name = ?, managed_club_id = ?,"
        " last_game_date = ?, last_save_file = ?, updated_at = ? WHERE id = ?",
        (
            json.dumps(identity.sample(boundary, file_name)),
            display,
            snapshot.managed_club_id,
            _iso(snapshot.meta.game_date),
            file_name,
            now,
            existing.id,
        ),
    )
    return existing, warnings


def queue_preview(conn: sqlite3.Connection, career_id: int, limit: int) -> list[QueueEntry]:
    rows = conn.execute(
        "SELECT j.id, j.unique_id, j.kind, j.group_name, j.tier, j.reason, p.name, p.ca, p.pa,"
        " p.reasons, c.name AS club FROM jobs j"
        " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f" WHERE j.career_id = ? AND j.status = 'queued' ORDER BY {QUEUE_ORDER} LIMIT ?",
        (career_id, limit),
    )
    return [
        QueueEntry(
            job_id=r["id"],
            unique_id=r["unique_id"],
            name=r["name"],
            club=r["club"],
            ca=r["ca"],
            pa=r["pa"],
            kind=r["kind"],
            group=r["group_name"],
            tier=r["tier"],
            reason=r["reason"],
            player_reasons=tuple(json.loads(r["reasons"])),
        )
        for r in rows
    ]


def player_table(conn: sqlite3.Connection, career_id: int) -> list[dict[str, Any]]:
    """One row per present player with save facts, group and classification reasons."""
    rows = conn.execute(
        "SELECT p.unique_id, p.name, p.age, p.height_cm, p.ca, p.pa, c.name AS club,"
        " c.gender AS club_gender, p.in_my_league, p.in_continental, p.is_newgen,"
        " p.group_name, p.tracked, p.reasons FROM players p"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        " WHERE p.career_id = ? AND p.present = 1 ORDER BY p.unique_id",
        (career_id,),
    )
    table = []
    for r in rows:
        row = dict(r)
        for key in ("in_my_league", "in_continental", "is_newgen", "tracked"):
            row[key] = bool(row[key])
        row["group"] = (row.pop("group_name") or "").upper()
        row["reasons"] = "; ".join(json.loads(row["reasons"]))
        table.append(row)
    return table


def _counts(conn: sqlite3.Connection, career_id: int, snapshot: Snapshot) -> dict[str, int]:
    genders = Counter(
        (
            snapshot.clubs[p.club_id].gender.value
            if p.club_id is not None and p.club_id in snapshot.clubs
            else "no club"
        )
        for p in snapshot.players
    )
    row = conn.execute(
        "SELECT"
        " SUM(in_scope AND media_role IS NULL) AS in_scope,"
        " SUM(in_scope AND is_newgen) AS newgens,"
        " SUM(group_name = 'a') AS a,"
        " SUM(group_name = 'a' AND at_my_club) AS a_my_club,"
        " SUM(group_name = 'b') AS b,"
        " SUM(group_name = 'c') AS c,"
        " SUM(tracked) AS tracked,"
        " SUM(at_my_club AND media_role IS NULL) AS at_my_club,"
        " SUM(academy) AS academy,"
        " SUM(youth_team) AS youth_team,"
        " SUM(youth_coach_only) AS youth_coaches,"
        " SUM(media_role = 'journalist') AS journalists,"
        " SUM(media_role = 'journalist' AND local_media) AS local_journalists,"
        " SUM(media_role = 'press officer') AS press_officers,"
        " SUM(media_role IN (?, ?)) AS support_contacts,"
        " SUM(media_role = 'agent') AS agents,"
        " SUM(media_role = 'intermediary') AS intermediaries,"
        " SUM(media_role = 'agent' AND agent_status = 2 AND agent_elite_client_count >= 3) AS super_agents,"
        " SUM(media_role = 'intermediary' AND agent_status = 3) AS top_intermediaries,"
        " SUM(media_role IN ('agent','intermediary') AND group_name IS NOT NULL) AS agents_picked,"
        " SUM(media_role IS NOT NULL AND group_name IS NOT NULL) AS media_picked"
        " FROM players WHERE career_id = ? AND present = 1",
        (*CLUB_SUPPORT_ROLES, career_id),
    ).fetchone()
    counts = {k: v or 0 for k, v in dict(row).items()}
    counts.update(photo_index.player_counts(conn, career_id))
    counts.update(
        players=len(snapshot.players),
        recovered_player_ids=sum(p.recovered_database_id for p in snapshot.players),
        fm_appearance_players=sum(
            p.fm_skin_tone is not None or p.fm_hair_colour is not None for p in snapshot.players
        ),
        men=genders.get("men", 0),
        women=genders.get("women", 0),
        unknown_gender=genders.get("unknown", 0),
        no_club=genders.get("no club", 0),
        skipped=snapshot.meta.skipped_players,
    )
    # A missing staff count leaves the upgrade pending after an optional reader failure.
    if snapshot.staff_read:
        counts["recovered_staff_ids"] = sum(s.recovered_database_id for s in snapshot.staff)
    return counts


def apply_photo_scan(
    conn: sqlite3.Connection,
    scan: PhotoScan,
    settings: Settings,
    *,
    syncing_career: int | None = None,
) -> bool:
    """Update shared coverage and all stored rosters inside the caller's transaction.

    A save sync reclassifies its own roster after ingestion. Other careers, including a
    newer active career, need their existing queues brought in line with the same index.
    """
    rewritten = photo_index.store(conn, scan)
    first_failure = scan.error is not None and not (scan.base_state or {}).get(
        "facepack_incomplete"
    )
    if not rewritten and not first_failure:
        return False
    for (career_id,) in conn.execute("SELECT id FROM careers WHERE id IS NOT ?", (syncing_career,)):
        league_stats.refresh_photo_candidates(conn, career_id, settings.facepacks)
        reclassification.classify_and_plan(conn, career_id, settings)
    return True


def _database_version(conn: sqlite3.Connection) -> tuple[int, int]:
    # data_version covers commits by other connections, total_changes covers this one.
    return conn.execute("PRAGMA main.data_version").fetchone()[0], conn.total_changes


def _roster_watermark(conn: sqlite3.Connection, career_id: int) -> tuple[list[sqlite3.Row], ...]:
    """App writes to roster facts come with a sync, pin, photo, custom portrait or settings edit."""

    def rows(sql: str, *args: int) -> list[sqlite3.Row]:
        return conn.execute(sql, args).fetchall()

    return (
        rows("SELECT (SELECT MAX(id) FROM sync_runs), (SELECT COUNT(*) FROM sync_runs)"),
        rows(
            "SELECT id, updated_at, managed_club_id, last_game_date, newgen_min_id, fingerprint"
            " FROM careers ORDER BY id"
        ),
        rows("SELECT key, value, updated_at FROM settings ORDER BY key"),
        rows("SELECT MAX(id), COUNT(*), SUM(undone) FROM settings_history"),
        rows("SELECT * FROM photo_scan"),
        rows("SELECT * FROM league_stats WHERE career_id = ? ORDER BY scope", career_id),
        rows(
            "SELECT unique_id, digest, updated_at FROM custom_portraits"
            " WHERE career_id = ? ORDER BY unique_id",
            career_id,
        ),
        rows(
            "SELECT unique_id, pin FROM players WHERE career_id = ? AND pin IS NOT NULL"
            " ORDER BY unique_id",
            career_id,
        ),
    )


def _worker_watermark(conn: sqlite3.Connection) -> tuple[Any, ...]:
    """Evidence of worker/publisher progress, including work that leaves planner targets intact."""
    return (
        # Scalar subqueries let SQLite use the rowid endpoints and fast count opcodes.
        # The indexed status counts also catch claims and completions within one clock tick.
        conn.execute(
            "SELECT (SELECT MAX(id) FROM jobs), (SELECT COUNT(*) FROM jobs),"
            " (SELECT COUNT(*) FROM jobs WHERE status='queued'),"
            " (SELECT COUNT(*) FROM jobs WHERE status='running'),"
            " (SELECT COUNT(*) FROM jobs WHERE status='failed'),"
            " (SELECT MAX(updated_at) FROM jobs WHERE status='running'),"
            " (SELECT MAX(rowid) FROM traits), (SELECT COUNT(*) FROM traits)"
        ).fetchone(),
        conn.execute(
            "SELECT MAX(id), COUNT(published_path), COUNT(flagged_at) FROM images WHERE is_current=1"
        ).fetchone(),
        conn.execute("SELECT COUNT(*), SUM(revision) FROM image_masks").fetchone(),
        conn.execute(
            "SELECT career_id, generation FROM worker_pack_due ORDER BY career_id"
        ).fetchall(),
        publication.pending(conn),
    )


def _legacy_league_replay(
    conn: sqlite3.Connection, career_id: int, save_file: str, save_mtime: float
) -> bool:
    """Whether the last successful import of this save version predates 27.2.1 support."""
    row = conn.execute(
        "SELECT json_type(counts, '$.save_reader_revision') IS NULL FROM sync_runs"
        " WHERE save_file = ? AND save_mtime BETWEEN ? AND ? AND career_id = ? AND build = ?"
        " AND finished_at IS NOT NULL AND error IS NULL ORDER BY id DESC LIMIT 1",
        (
            save_file,
            save_mtime - _SAVE_MTIME_TOLERANCE,
            save_mtime + _SAVE_MTIME_TOLERANCE,
            career_id,
            _FM_27_2_1_BUILD,
        ),
    ).fetchone()
    return row is not None and bool(row[0])


@contextmanager
def _sync_transaction(
    conn: sqlite3.Connection,
    snapshot: Snapshot,
    settings: Settings,
    photos: PhotoScan | None,
    read_settings: Callable[[], Settings] | None,
    dry_run: bool,
    save_file: str,
    save_mtime: float | None,
) -> Iterator[
    tuple[Settings, Career, list[str], IngestPlan, reclassification.SyncCandidates | None, set[int]]
]:
    """Diff and plan against the previous roster before acquiring the writer lock.

    Worker progress changes only per-person planner inputs. Other or unexplained commits
    invalidate the preview: retry once outside the lock, then recompute under the lock.
    """
    identity = _SaveIdentity.of(snapshot)
    display = snapshot.meta.save_name or snapshot.meta.file_name

    def prepare(career: Career, current: Settings) -> IngestPlan:
        restore_league_managers = (
            not career.is_new
            and save_mtime is not None
            and snapshot.meta.build == _FM_27_2_1_BUILD
            and snapshot.competitions_read
            and snapshot.staff_read
            and bool(snapshot.domestic.club_ids)
            and _legacy_league_replay(conn, career.id, save_file, save_mtime)
        )
        return prepare_ingest(
            conn, career, snapshot, current, restore_league_managers=restore_league_managers
        )

    for attempt in range(2):
        # One WAL read snapshot keeps the watermarks, roster and worker inputs at the same
        # instant even when a worker commits halfway through preparation. It takes no writer lock.
        conn.execute("BEGIN")
        try:
            version = _database_version(conn)
            existing = _matching_career(conn, identity, display)
            prepared = candidates = None
            if existing:
                roster_before = _roster_watermark(conn, existing.id)
                worker_before = _worker_watermark(conn)
                prepared = prepare(existing, settings)
                if existing.previous_managed_club_id == snapshot.managed_club_id and (
                    photos is None or photos.index is None
                ):
                    candidates = reclassification.sync_candidates(conn, existing.id, settings)
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
        with transaction(conn, rollback=dry_run):
            current = read_settings() if read_settings is not None else settings
            stale = _database_version(conn) != version
            worker_changes: set[int] = set()
            if (
                stale
                and existing
                and current == settings
                and _roster_watermark(conn, existing.id) == roster_before
            ):
                worker_progress = _worker_watermark(conn) != worker_before
                if candidates is not None:
                    worker_changes = candidates.changed_job_or_image_ids(conn, existing.id)
                stale = not (worker_progress or worker_changes)
            if attempt == 0 and existing and (stale or current != settings):
                settings = current
                prepared = candidates = None
                worker_changes.clear()
                continue
            if stale:
                existing = _matching_career(conn, identity, display)
                candidates = None
                prepared = None
            if settings != current:
                candidates = None
                if current.eligibility != settings.eligibility:
                    prepared = None
            career, warnings = _store_career(conn, snapshot, current, identity, existing)
            if prepared is None:
                prepared = prepare(career, current)
            yield current, career, warnings, prepared, candidates, worker_changes
            return


def _plan_ingested(
    conn: sqlite3.Connection,
    settings: Settings,
    prepared: IngestPlan,
    candidates: reclassification.SyncCandidates | None,
    worker_changes: set[int],
) -> reclassification.PlanResult:
    cid = prepared.career_id
    if candidates is None or candidates.photo_coverage != reclassification.photo_coverage(conn):
        return reclassification.classify_and_plan(conn, cid, settings)

    affected = candidates.people | prepared.changed_player_ids | worker_changes
    if prepared.clubs:
        affected.update(
            r[0]
            for r in conn.execute(
                "SELECT unique_id FROM players WHERE career_id = ?"
                " AND club_id IN (SELECT value FROM json_each(?))",
                (cid, json.dumps(list(prepared.clubs))),
            )
        )
    if candidates.cutoffs != reclassification.cutoffs_for(conn, cid, settings):
        # Settings still match the preview. Only the measured league/continental cuts
        # can have moved. They apply to these clubs and to higher tiers at my club.
        affected.update(
            r[0]
            for r in conn.execute(
                "SELECT p.unique_id FROM players p LEFT JOIN clubs c"
                " ON c.career_id = p.career_id AND c.club_id = p.club_id"
                " WHERE p.career_id = ? AND (p.at_my_club OR p.in_my_league OR p.in_continental"
                " OR c.league_offset IN (-1, 1))",
                (cid,),
            )
        )
    return reclassification.classify_and_plan(
        conn, cid, settings, only=affected, full_roster_order=True
    )


def run_sync(
    conn: sqlite3.Connection,
    snapshot: Snapshot,
    settings: Settings,
    *,
    save_file: str,
    save_mtime: float | None = None,
    dry_run: bool = False,
    preview: int = 20,
    with_table: bool = False,
    trigger: str | None = None,
    photos: PhotoScan | None = None,
    read_settings: Callable[[], Settings] | None = None,
    before_commit: Callable[[], None] | None = None,
    checkpoint: bool = True,
) -> SyncReport:
    """Run one sync in a transaction; a dry run rolls everything back.

    `save_mtime` is the save's modification time as read. The career keeps the newest it has
    seen; the career with the newest save is the active one (spec section 8). `trigger` says
    who started the sync: 'poller', 'sync now' or 'command'. `photos` is a fresh look at who
    FM27 shows a photo for (photos.scan); without it the stored one stands. File-based sync
    supplies `read_settings` so changes saved while parsing are seen under the write lock.
    `before_commit` runs inside the transaction, once a non-dry run is ready to commit.
    A caller with more writes to perform can pass `checkpoint=False` and checkpoint afterward.
    """
    scanned_paths = settings.paths
    with _sync_transaction(
        conn, snapshot, settings, photos, read_settings, dry_run, save_file, save_mtime
    ) as prepared_sync:
        settings, career, warnings, prepared, candidates, worker_changes = prepared_sync
        if photos is not None and settings.paths == scanned_paths:
            apply_photo_scan(conn, photos, settings, syncing_career=career.id)
        legacy_through = legacy_agent_exposure_sync(conn, career.id)
        exposure = {"agent_exposure_revision": 1}
        if legacy_through is not None and not agent_exposure_complete(snapshot):
            exposure = {
                "agent_exposure_revision": 0,
                "agent_exposure_legacy_through": legacy_through,
            }
        cur = conn.execute(
            "INSERT INTO sync_runs (career_id, started_at, save_file, save_mtime, build,"
            " game_date, trigger, counts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                career.id,
                jobs.now(),
                save_file,
                save_mtime,
                snapshot.meta.build,
                _iso(snapshot.meta.game_date),
                trigger,
                json.dumps(exposure),
            ),
        )
        sync_id = cur.lastrowid
        assert sync_id is not None
        if save_mtime is not None:
            conn.execute(
                "UPDATE careers SET last_save_mtime = MAX(COALESCE(last_save_mtime, ?), ?)"
                " WHERE id = ?",
                (save_mtime, save_mtime, career.id),
            )
        stats = prepared.apply(conn, sync_id)
        if snapshot.competitions_read:
            # My league can span several competitions: take the one with the managed first
            # team's dated fixtures and the most of them, then the lowest ID.
            my_club = snapshot.managed_club_id
            dated = [c for c in snapshot.domestic.competition_ids if c in snapshot.fixture_bounds]
            league = min(
                dated,
                key=lambda c: (-snapshot.fixture_counts.get(c, {}).get(my_club, 0), c),
                default=None,
            )
            if league is not None and (year := snapshot.fixture_seasons.get(league)) is not None:
                first, last = snapshot.fixture_bounds[league]
                conn.execute(
                    "UPDATE careers SET season_year = ?, season_first = ?, season_last = ?"
                    " WHERE id = ?",
                    (year, _iso(first), _iso(last), career.id),
                )
        league_stats.store(
            conn,
            career.id,
            league_stats.collect(
                conn,
                career.id,
                stats.scopes,
                ignore_at_my_club=settings.facepacks.ignore_at_my_club,
                ignore_everywhere=settings.facepacks.ignore_everywhere,
            ),
            snapshot.meta.game_date,
        )
        if legacy_through is not None and exposure["agent_exposure_revision"] == 1:
            # A complete read may invalidate a formerly eligible group even
            # when all of that agent's persisted numeric facts stayed the same.
            worker_changes.update(
                r[0]
                for r in conn.execute(
                    "SELECT unique_id FROM players WHERE career_id=?"
                    " AND media_role IN ('agent','intermediary')",
                    (career.id,),
                )
            )
        result = _plan_ingested(conn, settings, prepared, candidates, worker_changes)
        counts = _counts(conn, career.id, snapshot)
        stored_counts = {
            **counts,
            "club_changes": stats.club_changes,
            **exposure,
            # A partial read records the attempt and settles the unchanged-save upgrade.
            "journalist_coverage_revision": int(
                snapshot.media_read and snapshot.outlets_read and snapshot.competitions_read
            ),
        }
        if snapshot.meta.build == _FM_27_2_1_BUILD:
            # A successful read settles the upgrade even when optional facts are unavailable.
            stored_counts["save_reader_revision"] = _FM_27_2_1_READER_REVISION
        conn.execute(
            "UPDATE sync_runs SET finished_at = ?, counts = ? WHERE id = ?",
            (jobs.now(), json.dumps(stored_counts), sync_id),
        )

        managed_id = snapshot.managed_club_id
        managed = snapshot.clubs.get(managed_id) if managed_id is not None else None
        if managed is None:
            warnings.append("no managed club found: no one is 'at my club' or 'in my league'")
        elif not settings.eligibility.counts(managed.gender):
            warnings.append(
                f"the managed club ({managed.name}) is not in the chosen football"
                f" ({settings.eligibility.football}), so 'my club' and 'my league' match nobody"
                " (decisions.md, open question 1)"
            )
        elif stats.my_league_clubs == 0:
            warnings.append("could not work out my club's league from the save")
        photo_status = photo_index.status(conn)
        if photo_status is not None:
            warnings.extend(photo_status.warnings)
        warnings.extend(snapshot.meta.warnings)

        report = SyncReport(
            dry_run=dry_run,
            career=career,
            save_file=save_file,
            build=snapshot.meta.build,
            game_date=snapshot.meta.game_date,
            managed_club=managed.name if managed else None,
            managed_club_gender=managed.gender.value if managed else None,
            my_league_clubs=stats.my_league_clubs,
            continental_clubs=stats.continental_clubs,
            counts=counts,
            enqueued=Counter((a.job.kind, a.job.group.value) for a in result.plan.enqueue),
            updated=len(result.plan.update),
            cancelled=len(result.plan.cancel),
            queue=queue_preview(conn, career.id, preview),
            warnings=warnings,
            table=player_table(conn, career.id) if with_table else [],
            new_at_my_club=stats.arrivals_at_my_club,
            new_staff=stats.staff_arrivals,
            leagues=league_stats.found_leagues(conn, career.id),
            club_changes=stats.club_changes,
        )
        if not dry_run and before_commit is not None:
            before_commit()
    if not dry_run and checkpoint:
        db.checkpoint_wal(conn)
    return report


def record_failed_sync(
    conn: sqlite3.Connection,
    save_file: str,
    error: str,
    build: str | None = None,
    *,
    save_mtime: float | None = None,
    unsupported: bool = False,
    trigger: str | None = None,
) -> None:
    """Note a sync that could not read its save. Existing pictures and jobs are untouched.

    With `save_mtime`, the save watcher counts that version of the save as dealt with and
    does not try it again until it changes; leave it out for a failure worth retrying.
    """
    now = jobs.now()
    with transaction(conn):
        conn.execute(
            "INSERT INTO sync_runs (started_at, finished_at, save_file, save_mtime, build, error,"
            " unsupported, trigger) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (now, now, save_file, save_mtime, build, error, int(unsupported), trigger),
        )


def sync_of_save(conn: sqlite3.Connection, save_file: str, save_mtime: float) -> sqlite3.Row | None:
    """The latest sync, successful or not, that dealt with this version of a save, if any.

    Older successes missing colour, youth coach, ID recovery, support contact, agent,
    agent exposure or journalist coverage counts get one new read.
    Successful 27.2.1 imports also need a read with the compatible reader.
    A failure recorded without a save time (the save was still being written) does not count.
    """
    return conn.execute(
        "SELECT id, error, unsupported FROM ("
        " SELECT id, error, unsupported, build, counts FROM sync_runs"
        " WHERE save_file = ? AND save_mtime BETWEEN ? AND ? ORDER BY id DESC LIMIT 1"
        ") WHERE error IS NOT NULL OR (json_type(counts, '$.fm_appearance_players') = 'integer'"
        " AND json_type(counts, '$.youth_coaches') = 'integer'"
        " AND json_type(counts, '$.recovered_player_ids') = 'integer'"
        " AND json_type(counts, '$.support_contacts') = 'integer'"
        " AND json_type(counts, '$.agents') = 'integer'"
        " AND json_type(counts, '$.agent_exposure_revision') = 'integer'"
        " AND json_type(counts, '$.journalist_coverage_revision') = 'integer'"
        " AND (build IS NOT ? OR json_extract(counts, '$.save_reader_revision') = ?))",
        (
            save_file,
            save_mtime - _SAVE_MTIME_TOLERANCE,
            save_mtime + _SAVE_MTIME_TOLERANCE,
            _FM_27_2_1_BUILD,
            _FM_27_2_1_READER_REVISION,
        ),
    ).fetchone()
