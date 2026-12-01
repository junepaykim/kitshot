"""Store a save snapshot, classify players and plan jobs in one transaction.

A dry run performs the same work and rolls it back.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from kitshot.core.identity import (
    Person,
    best_career,
    career_key,
    detect_newgen_boundary,
    fingerprint,
    person_hash,
)
from kitshot.core.records import Snapshot
from kitshot.core.settings_values import Settings
from kitshot.datasource.photos import PhotoScan
from kitshot.persistence import jobs, league_stats, photo_index
from kitshot.persistence.db import transaction
from kitshot.persistence.jobs import QUEUE_ORDER
from kitshot.pipeline import reclassification
from kitshot.pipeline.sync_ingest import _iso, ingest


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


def resolve_career(
    conn: sqlite3.Connection, snapshot: Snapshot, settings: Settings
) -> tuple[Career, list[str]]:
    """Find the career this save belongs to, or create it."""
    warnings: list[str] = []
    people = [Person(p.unique_id, p.name, p.birth_date) for p in snapshot.players]
    file_name = snapshot.meta.file_name
    current = {person_hash(p) for p in people} | set(fingerprint((), None, file_name))
    rows = conn.execute(
        "SELECT id, key, display_name, fingerprint, newgen_min_id, newgen_id_source,"
        " managed_club_id, last_game_date FROM careers"
    ).fetchall()
    match = best_career(((r["id"], json.loads(r["fingerprint"])) for r in rows), current)
    detected = detect_newgen_boundary(p.unique_id for p in snapshot.players)
    now = jobs.now()
    display = snapshot.meta.save_name or file_name

    if match is None:
        if detected is not None:
            boundary, source = detected, "detected"
        else:
            boundary, source = settings.newgen.fallback_min_unique_id, "fallback"
            warnings.append(
                "no clear gap between database and created IDs; using the configured "
                f"newgen boundary {boundary:,}"
            )
        fp = fingerprint(people, boundary, file_name)
        key = career_key(fp)
        taken = {r["key"] for r in rows}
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

    row = next(r for r in rows if r["id"] == match)
    boundary = row["newgen_min_id"]
    if detected is not None and boundary is not None and detected < boundary:
        warnings.append(
            f"IDs from {detected:,} look game-created but the stored newgen boundary is "
            f"{boundary:,}; check docs/research.md"
        )
    # Refresh the fingerprint so it follows the career as created people retire.
    conn.execute(
        "UPDATE careers SET fingerprint = ?, display_name = ?, managed_club_id = ?,"
        " last_game_date = ?, last_save_file = ?, updated_at = ? WHERE id = ?",
        (
            json.dumps(fingerprint(people, boundary, file_name)),
            display,
            snapshot.managed_club_id,
            _iso(snapshot.meta.game_date),
            file_name,
            now,
            match,
        ),
    )
    previous_date = row["last_game_date"]
    career = Career(
        match,
        row["key"],
        display,
        boundary,
        row["newgen_id_source"],
        is_new=False,
        previous_managed_club_id=row["managed_club_id"],
        previous_game_date=date.fromisoformat(previous_date) if previous_date else None,
    )
    return career, warnings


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
        " SUM(media_role = 'journalist') AS journalists,"
        " SUM(media_role = 'journalist' AND local_media) AS local_journalists,"
        " SUM(media_role = 'press officer') AS press_officers,"
        " SUM(media_role IS NOT NULL AND group_name IS NOT NULL) AS media_picked"
        " FROM players WHERE career_id = ? AND present = 1",
        (career_id,),
    ).fetchone()
    counts = {k: v or 0 for k, v in dict(row).items()}
    counts.update(photo_index.player_counts(conn, career_id))
    counts.update(
        players=len(snapshot.players),
        fm_appearance_players=sum(
            p.fm_skin_tone is not None or p.fm_hair_colour is not None for p in snapshot.players
        ),
        men=genders.get("men", 0),
        women=genders.get("women", 0),
        unknown_gender=genders.get("unknown", 0),
        no_club=genders.get("no club", 0),
        skipped=snapshot.meta.skipped_players,
    )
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
        league_stats.refresh_photo_candidates(
            conn, career_id, ignore_at_my_club=settings.facepacks.ignore_at_my_club
        )
        reclassification.classify_and_plan(conn, career_id, settings)
    return True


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
) -> SyncReport:
    """Run one sync in a transaction; a dry run rolls everything back.

    `save_mtime` is the save's modification time as read. The career keeps the newest it has
    seen; the career with the newest save is the active one (spec section 8). `trigger` says
    who started the sync: 'poller', 'sync now' or 'command'. `photos` is a fresh look at who
    FM27 shows a photo for (photos.scan); without it the stored one stands. File-based sync
    supplies `read_settings` so changes saved while parsing are seen under the write lock.
    `before_commit` runs inside the transaction, once a non-dry run is ready to commit.
    """
    with transaction(conn, rollback=dry_run):
        scanned_paths = settings.paths
        if read_settings is not None:
            settings = read_settings()
        career, warnings = resolve_career(conn, snapshot, settings)
        if photos is not None and settings.paths == scanned_paths:
            apply_photo_scan(conn, photos, settings, syncing_career=career.id)
        cur = conn.execute(
            "INSERT INTO sync_runs (career_id, started_at, save_file, save_mtime, build,"
            " game_date, trigger) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                career.id,
                jobs.now(),
                save_file,
                save_mtime,
                snapshot.meta.build,
                _iso(snapshot.meta.game_date),
                trigger,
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
        stats = ingest(conn, career, snapshot, settings, sync_id)
        league_stats.store(
            conn,
            career.id,
            league_stats.collect(
                conn,
                career.id,
                stats.scopes,
                ignore_at_my_club=settings.facepacks.ignore_at_my_club,
            ),
            snapshot.meta.game_date,
        )
        result = reclassification.classify_and_plan(conn, career.id, settings)
        counts = _counts(conn, career.id, snapshot)
        conn.execute(
            "UPDATE sync_runs SET finished_at = ?, counts = ? WHERE id = ?",
            (jobs.now(), json.dumps({**counts, "club_changes": stats.club_changes}), sync_id),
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

    An older successful sync without FM colour counts gets one new read after upgrading.
    A failure recorded without a save time (the save was still being written) does not count.
    """
    return conn.execute(
        "SELECT id, error, unsupported FROM ("
        " SELECT id, error, unsupported, counts FROM sync_runs"
        " WHERE save_file = ? AND save_mtime BETWEEN ? AND ? ORDER BY id DESC LIMIT 1"
        ") WHERE error IS NOT NULL OR json_type(counts, '$.fm_appearance_players') = 'integer'",
        (save_file, save_mtime - 0.001, save_mtime + 0.001),
    ).fetchone()
