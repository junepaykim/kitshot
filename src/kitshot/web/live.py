"""Live pages (Phase 12d): server-sent events say when a page part has changed.

The stream (`GET /events`) sends one event per topic whenever the fingerprint of what that
part shows changes: "status" (the dashboard's status block, with what the sidebar shows on
every page: the worker's state, pictures left, the review count and a sync warning; Phase 17d),
"log" (the Log page), "pictures" (the Gallery) and "manager" (My manager). The page fetches its part as
before. A scoped view receives the sidebar and its one displayed topic. Nothing is pushed between changes but a ping; the picture's progress bar moves in the
page itself.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Mapping
from typing import Any

from kitshot.core.job_records import Career
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.datasource import custom_kits
from kitshot.persistence import club_queries, photo_index, publication
from kitshot.persistence.image_checks import PASSED_SQL
from kitshot.persistence.image_store import picture_revision
from kitshot.persistence.jobs import load_career
from kitshot.persistence.retention import current_job_sql
from kitshot.persistence.settings import load_settings_values
from kitshot.runtime.contracts import SyncStatus, WorkerStatus
from kitshot.web.context import AppContext
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.queries import review as review_reads
from kitshot.web.queries.portraits import current_image_sql

TICK_SECONDS = 1.0
"""How often a stream looks for a change."""
PING_SECONDS = 15.0
"""A comment line this often keeps a quiet stream open."""
STREAM_SECONDS = 600.0
"""A stream ends after this long and the page opens another at once: no stream outlives a
restart of the server for long."""
RETRY_MS = 1500
"""How soon the page reconnects after a stream ends or the server restarts."""


VIEW_MODES = frozenset(
    {"status", "log", "pictures", "manager", "club", "settings", "sidebar", "queue"}
)


def _digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=repr, ensure_ascii=True)
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def manager_revision(conn: sqlite3.Connection, career_id: int | None) -> str:
    """Fingerprint the card's stored state. Only the fragment verifies files and mappings."""
    if career_id is None:
        return _digest(None)
    # Without statistics SQLite may prefer UID order and walk the entire career.
    sql = f"""
        SELECT p.unique_id, p.name, c.name, p.pin, j.id, j.status, j.revision, j.kind, j.manual,
               p.age, p.nation, p.female, p.fm_skin_tone, p.fm_hair_colour, p.club_id,
               p.at_my_club, p.personality, p.active_traits_version, c.gender, j.drafts,
               j.traits_version, ms.updated_at,
               (SELECT value FROM settings WHERE key='style.staff_gender'),
               (SELECT json_group_object(key, value) FROM (SELECT key, value FROM settings
                WHERE key IN ('style.model', 'style.staff_model', 'style.framing',
                              'style.palette_mode', 'style.face_realism', 'my_club.round_eyes',
                              'my_club.banned_traits',
                              'personality.weight')
                ORDER BY key)),
               (SELECT MAX(im.version) FROM images im
                WHERE im.career_id=p.career_id AND im.unique_id=p.unique_id AND im.storage_state!='purged'),
               i.id, i.seed, i.applied_at, i.is_current, CASE WHEN i.is_current THEN i.published_path ELSE i.held END,
               pl.image_id, cp.digest, cp.published,
               (SELECT MAX(h.applied_at) FROM manager_import_history h
                WHERE h.career_id=p.career_id AND h.unique_id=p.unique_id),
               (SELECT last.status FROM jobs last WHERE last.career_id=p.career_id
                AND last.unique_id=p.unique_id AND {current_job_sql("last")} ORDER BY last.id DESC LIMIT 1) IS 'failed',
               (SELECT value FROM settings WHERE key='staff.include_human_manager'),
               (SELECT value FROM settings WHERE key='staff.enabled')
        FROM players p INDEXED BY players_present_staff
        LEFT JOIN clubs c ON c.career_id=p.career_id AND c.club_id=p.club_id
        LEFT JOIN jobs j ON j.career_id=p.career_id AND j.unique_id=p.unique_id
                        AND j.status IN ('queued', 'running')
        LEFT JOIN images i ON i.career_id=p.career_id AND i.unique_id=p.unique_id
                          AND i.storage_state!='purged' AND (i.is_current=1 OR (i.master_path IS NOT NULL AND {PASSED_SQL}))
        LEFT JOIN manager_studio ms ON ms.career_id=p.career_id AND ms.unique_id=p.unique_id
        LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id
        LEFT JOIN custom_portraits cp ON cp.career_id=p.career_id AND cp.unique_id=p.unique_id
        WHERE p.career_id=? AND p.present=1 AND p.is_staff=1 AND p.staff_job=?
        ORDER BY p.unique_id, i.version
    """
    rows = conn.execute(sql, (career_id, HUMAN_MANAGER_JOB))
    return _digest([career_id, publication.pending(conn), *map(tuple, rows)])


def club_revision(
    conn: sqlite3.Connection,
    career: Career | None,
    kit_stamp: tuple[int, int, int] | None,
    values: Mapping[str, Any],
    sync_state: tuple | None = None,
) -> str:
    if career is None:
        return _digest(None)
    photos = photo_index.status(conn)
    settings = {
        key: values[key]
        for key in (
            "display.hide_abilities",
            "display.language",
            "picture.background",
            "facepacks.ignore_at_my_club",
            "facepacks.ignore_everywhere",
            "outfits.seasonal",
            "staff.enabled",
            "staff.include_human_manager",
            "cutoffs.my_club.first_team",
            "cutoffs.my_club.youth",
            "cutoffs.my_club.loans",
            "cutoffs.my_club.academy_alumni",
        )
    }
    # The sync ID identifies the committed run independently of its wall-clock time.
    return _digest(
        [
            career.id,
            career.game_date,
            (sync_state if sync_state is not None else _latest_sync(conn))[0],
            kit_stamp,
            club_queries.managed_club(conn, career.id),
            photos is not None and photos.coverage_known,
            settings,
            club_queries.revision_rows(
                conn,
                career.id,
                hide_abilities=values["display.hide_abilities"],
                background=values["picture.background"],
            ),
        ]
    )


class ClubRevisionCache:
    """Reuse the revision only within one stream's SQLite connection."""

    def __init__(self) -> None:
        self.stamp: tuple | None = None
        self.rev: str | None = None

    def read(
        self, conn: sqlite3.Connection, career: Career | None, ctx: AppContext, last: tuple
    ) -> str:
        # Inside the caller's read transaction, data_version refers to the
        # same committed snapshot as the sidebar and the club projection.
        version = conn.execute("PRAGMA data_version").fetchone()[0]
        kit_stamp = custom_kits.custom_stamp(ctx.db_path.parent)
        stamp = (version, kit_stamp)
        if self.rev is None or stamp != self.stamp:
            values, _, _ = load_settings_values(conn, ctx.defaults_path)
            self.rev = club_revision(conn, career, kit_stamp, values, last)
            self.stamp = stamp
        return self.rev


def selection_revision(conn: sqlite3.Connection, career_id: int | None) -> str:
    """Changes to the save or settings that can invalidate a settings page's scope estimates."""
    last = _latest_sync(conn)
    return _digest([career_id, *last[:2], *_settings_changes(conn)])


def _latest_sync(conn: sqlite3.Connection) -> tuple:
    row = conn.execute(
        "SELECT id, finished_at, error, unsupported FROM sync_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return tuple(row) if row else (None, None, None, False)


def _settings_changes(conn: sqlite3.Connection) -> tuple:
    # Appearance-mode-only edits reuse the displayed tier counts, including across live updates.
    return tuple(
        conn.execute("""SELECT MAX(id), COUNT(*) FILTER (WHERE undone=1)
        FROM settings_history WHERE json_remove(after, '$."style.palette_mode"', '$."style.face_realism"') <> '{}'""").fetchone()
    )


def sync_went_wrong(
    sync: SyncStatus | None, conn: sqlite3.Connection, stored_warning: bool | None = None
) -> bool:
    """The last sync failed or had warnings: the sidebar's dot on Log (Phase 17d). Warnings are
    known only from this run's last sync; a failure is also in the database."""
    if sync is not None and not sync.running and (sync.error or sync.warnings or sync.unsupported):
        return True
    if stored_warning is not None:
        return stored_warning
    row = conn.execute(
        "SELECT error, unsupported FROM sync_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return row is not None and bool(row[0] or row[1])


def sidebar(
    conn: sqlite3.Connection,
    career: Career | None,
    worker: WorkerStatus | None,
    sync: SyncStatus | None,
    *,
    stored_warning: bool | None = None,
) -> dict[str, Any]:
    """What the sidebar shows on every page (Phase 17d), as plain values for the page and the
    status event: the worker's state and reason, whether it is paused or cannot draw again,
    the career's pictures left, the people new in Review since it was last opened and whether
    the last sync went wrong."""
    return {
        "state": worker.state if worker else None,
        "reason": worker.reason if worker else None,
        "paused": bool(worker and worker.paused),
        "fault": bool(worker and worker.gpu_fault),
        "queued": dashboard_reads.queued_count(conn, career.id) if career else 0,
        "review": review_reads.review_unseen_count(conn, career.id) if career else 0,
        "sync_warn": sync_went_wrong(sync, conn, stored_warning),
    }


def _current_pictures(conn: sqlite3.Connection, career_id: int | None) -> list:
    # Any picture made, restored or removed changes the current set's sum of ids.
    current = list(
        conn.execute(
            "SELECT MAX(id), COUNT(*), TOTAL(id),"
            " (SELECT value FROM settings WHERE key='picture.background')"
            " FROM images INDEXED BY images_visible_current"
            f" WHERE {current_image_sql()}"
        ).fetchone()
    )
    background_override = current.pop()
    if background_override is not None:
        current.append(background_override)
    if career_id is not None:
        current.append(picture_revision(conn, career_id))
    return current


def pictures_revision(career_id: int | None, current: list, sync_id: int | None) -> str:
    return _digest([career_id, current, sync_id])


def log_revision(worker: WorkerStatus | None, poller: object, sync_state: tuple) -> str:
    return _digest(
        {
            "lines": [len(worker.log), worker.log[-1] if worker.log else None] if worker else None,
            "sync": sync_state,
            "poller": repr(poller),
        }
    )


def _active_jobs_revision(conn: sqlite3.Connection, career_id: int | None) -> str:
    if career_id is None:
        return _digest(None)
    return _digest(
        [
            tuple(row)
            for row in conn.execute(
                "SELECT j.id, j.unique_id, j.status, j.manual, j.tier, j.rank, j.skipped,"
                " j.revision, j.group_name, j.kind, j.reason, j.target_outfit, p.name,"
                " p.is_staff, p.media_role, c.name"
                " FROM jobs j JOIN players p ON p.career_id=j.career_id AND p.unique_id=j.unique_id"
                " LEFT JOIN clubs c ON c.career_id=p.career_id AND c.club_id=p.club_id"
                " WHERE j.career_id=? AND j.status IN ('queued','running') ORDER BY j.id",
                (career_id,),
            )
        ]
    )


class ActiveJobsRevisionCache:
    """Reuse the active-job fingerprint within one stream's read-only connection."""

    def __init__(self) -> None:
        self.stamp: tuple[int, int | None] | None = None
        self.rev: str | None = None

    def read(self, conn: sqlite3.Connection, career_id: int | None) -> str:
        # The caller has already established the read transaction's snapshot.
        version = conn.execute("PRAGMA data_version").fetchone()[0]
        stamp = (version, career_id)
        if self.rev is None or stamp != self.stamp:
            self.rev = _active_jobs_revision(conn, career_id)
            self.stamp = stamp
        return self.rev


def queue_revision(
    conn: sqlite3.Connection,
    career_id: int | None,
    worker: WorkerStatus | None,
    *,
    jobs_cache: ActiveJobsRevisionCache | None = None,
    sync_state: tuple | None = None,
) -> str:
    """Fingerprint active jobs and worker presentation, including same-second changes."""
    roster = photo_index.dashboard_revision(conn, career_id) if career_id is not None else None
    shown = (
        None
        if worker is None
        else (
            worker.state,
            worker.reason,
            worker.values,
            worker.resident_model,
            worker.since,
            worker.paused,
            worker.gpu_fault,
            worker.generate_now,
            worker.models_loaded,
            worker.current,
            worker.cpu_stage,
            worker.cpu_pending,
            worker.last_error,
        )
    )
    settings = [
        tuple(row)
        for row in conn.execute(
            "SELECT key,value FROM settings WHERE key='display.hide_abilities'"
            " OR key LIKE 'style.%' OR key LIKE 'schedule.%' ORDER BY key"
        )
    ]
    pictures = picture_revision(conn, career_id) if career_id is not None else None
    jobs_rev = (
        jobs_cache.read(conn, career_id) if jobs_cache else _active_jobs_revision(conn, career_id)
    )
    last = sync_state if sync_state is not None else _latest_sync(conn)
    return _digest([career_id, jobs_rev, roster, pictures, shown, settings, last])


def dashboard_revision(
    ctx: AppContext,
    conn: sqlite3.Connection,
    career_id: int | None,
    worker: WorkerStatus | None,
    sync: SyncStatus | None,
    side: dict[str, Any],
    extra: Any,
    selection: tuple,
    current: list,
    *,
    jobs_cache: ActiveJobsRevisionCache | None = None,
) -> str:
    db = list(
        conn.execute(
            "SELECT (SELECT MAX(id) FROM images), (SELECT MAX(updated_at) FROM jobs),"
            " (SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running'))"
        ).fetchone()
    )
    db.extend(selection)
    if db[2]:
        db.append(
            jobs_cache.read(conn, career_id)
            if jobs_cache
            else _active_jobs_revision(conn, career_id)
        )
    # Publication can finish without changing a picture, job or roster revision.
    db.append(publication.pending(conn))
    if career_id is not None:
        db.extend(photo_index.dashboard_revision(conn, career_id))
        db.append(publication.worker_generation(conn, career_id))
    shown = None
    if worker is not None:
        shown = [
            worker.state,
            worker.reason,
            worker.values,
            worker.resident_model,
            worker.since,
            worker.current.id if worker.current else None,
            worker.current.revision if worker.current else None,
            worker.cpu_stage,
            worker.cpu_pending,
            worker.cpu_active_error,
            worker.cpu_pack_due,
            worker.paused,
            worker.gpu_fault,
            worker.generate_now,
            worker.last_error,
        ]
    status = {
        "extra": extra,  # the first-run guide's own state (Phase 12f): the card's answer
        "career": career_id,
        "pictures": current,
        "db": db,
        "worker": shown,
        "sync": repr(sync),
        "download": repr(ctx.download.status() if ctx.download else None),
        "side": side,
    }
    return _digest(status)


def initial_dashboard_revision(
    ctx: AppContext,
    conn: sqlite3.Connection,
    career: Career | None,
    worker: WorkerStatus | None,
    sync: SyncStatus | None,
    side: dict[str, Any],
    extra: Any,
    last: dict | None,
) -> str:
    career_id = career.id if career else None
    return dashboard_revision(
        ctx,
        conn,
        career_id,
        worker,
        sync,
        side,
        extra,
        (
            last["id"] if last else None,
            last["finished_at"] if last else None,
            *_settings_changes(conn),
        ),
        _current_pictures(conn, career_id),
    )


def initial_pictures_revision(conn: sqlite3.Connection, career: Career | None) -> str:
    career_id = career.id if career else None
    sync_id = conn.execute("SELECT MAX(id) FROM sync_runs").fetchone()[0]
    return pictures_revision(career_id, _current_pictures(conn, career_id), sync_id)


def snapshot(
    ctx: AppContext,
    conn: sqlite3.Connection,
    extra: Any = None,
    *,
    sync: SyncStatus | None = None,
    mode: str | None = None,
    view: bool = False,
    club_cache: ClubRevisionCache | None = None,
    jobs_cache: ActiveJobsRevisionCache | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the original four ordered topics, or sidebar state and one selected fragment."""
    if mode is not None and mode not in VIEW_MODES:
        raise ValueError("unknown live view")
    if sync is None and ctx.syncer is not None:
        sync = ctx.syncer.status()
    career = load_career(conn)
    career_id = career.id if career else None
    worker = ctx.worker_status_for(career)
    last = _latest_sync(conn)
    side = sidebar(conn, career, worker, sync, stored_warning=bool(last[2] or last[3]))
    selection_fields = {}
    if mode in (None, "status", "settings"):
        selection = (*last[:2], *_settings_changes(conn))
        selection_fields["selection_rev"] = _digest([career_id, *selection])
    if mode in (None, "status", "pictures"):
        current = _current_pictures(conn, career_id)
    if mode in (None, "status"):
        rev = dashboard_revision(
            ctx,
            conn,
            career_id,
            worker,
            sync,
            side,
            extra,
            selection,
            current,
            jobs_cache=jobs_cache,
        )
    else:
        rev = _digest([career_id, side, selection_fields])
    parts = {"status": {"rev": rev, **selection_fields, **side}}
    if view or mode is not None:
        parts["status"]["career"] = career_id
    if mode in (None, "log"):
        poller = ctx.poller.status() if ctx.poller else None
        parts["log"] = {"rev": log_revision(worker, poller, last[:2])}
    if mode in (None, "pictures"):
        parts["pictures"] = {"rev": pictures_revision(career_id, current, last[0])}
    if mode in (None, "manager"):
        parts["manager"] = {"rev": manager_revision(conn, career_id)}
    if mode == "queue":
        parts["queue"] = {
            "rev": queue_revision(conn, career_id, worker, jobs_cache=jobs_cache, sync_state=last)
        }
    if mode == "club":
        if club_cache is not None:
            rev = club_cache.read(conn, career, ctx, last)
        else:
            values, _, _ = load_settings_values(conn, ctx.defaults_path)
            rev = club_revision(
                conn, career, custom_kits.custom_stamp(ctx.db_path.parent), values, last
            )
        parts["club"] = {"rev": rev}
    return parts


def event(topic: str, data: dict[str, Any]) -> str:
    """One server-sent event."""
    return f"event: {topic}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"
