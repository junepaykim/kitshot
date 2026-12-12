"""Live pages (Phase 12d): server-sent events say when a page part has changed.

The stream (`GET /events`) sends one event per topic whenever the fingerprint of what that
part shows changes: "status" (the dashboard's status block, with what the sidebar shows on
every page: the worker's state, pictures left, the review count and a sync warning; Phase 17d),
"log" (the Log page), "pictures" (the Gallery) and "manager" (My manager). The page fetches its part as
before. Nothing is pushed between changes but a ping; the picture's progress bar moves in the
page itself.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from kitshot.core.job_records import Career
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.persistence import publication
from kitshot.persistence.image_checks import PASSED_SQL
from kitshot.persistence.image_store import picture_revision
from kitshot.persistence.jobs import load_career
from kitshot.persistence.retention import current_job_sql
from kitshot.runtime.contracts import SyncStatus, WorkerStatus
from kitshot.web import queries
from kitshot.web.context import AppContext

TICK_SECONDS = 1.0
"""How often a stream looks for a change."""
PING_SECONDS = 15.0
"""A comment line this often keeps a quiet stream open."""
STREAM_SECONDS = 600.0
"""A stream ends after this long and the page opens another at once: no stream outlives a
restart of the server for long."""
RETRY_MS = 1500
"""How soon the page reconnects after a stream ends or the server restarts."""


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
                              'style.palette_mode', 'my_club.round_eyes', 'my_club.banned_traits',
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


def selection_revision(conn: sqlite3.Connection, career_id: int | None) -> str:
    """Changes to the save or settings that can invalidate a settings page's scope estimates."""
    return _digest([career_id, *_selection_state(conn)])


def _selection_state(conn: sqlite3.Connection) -> tuple:
    # Palette-only edits reuse the displayed tier counts, including across live updates.
    return tuple(
        conn.execute(
            """SELECT (SELECT MAX(id) FROM sync_runs),
                      (SELECT finished_at FROM sync_runs ORDER BY id DESC LIMIT 1),
                      MAX(id), COUNT(*) FILTER (WHERE undone = 1)
               FROM settings_history
               WHERE json_remove(after, '$."style.palette_mode"') <> '{}'"""
        ).fetchone()
    )


def sync_went_wrong(sync: SyncStatus | None, conn: sqlite3.Connection) -> bool:
    """The last sync failed or had warnings: the sidebar's dot on Log (Phase 17d). Warnings are
    known only from this run's last sync; a failure is also in the database."""
    if sync is not None and not sync.running and (sync.error or sync.warnings or sync.unsupported):
        return True
    row = conn.execute(
        "SELECT error, unsupported FROM sync_runs ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return row is not None and bool(row[0] or row[1])


def sidebar(
    conn: sqlite3.Connection,
    career: Career | None,
    worker: WorkerStatus | None,
    sync: SyncStatus | None,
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
        "queued": queries.queued_count(conn, career.id) if career else 0,
        "review": queries.review_unseen_count(conn, career.id) if career else 0,
        "sync_warn": sync_went_wrong(sync, conn),
    }


def snapshot(
    ctx: AppContext, conn: sqlite3.Connection, extra: Any = None, *, sync: SyncStatus | None = None
) -> dict[str, dict[str, Any]]:
    """Per topic, what its event carries; "rev" changes when the part would look different.

    Cheap on purpose: the services' status in memory and a few MAX/COUNT lookups, about once
    a second for each open page. The initial dashboard supplies the sync status it renders.
    """
    if sync is None and ctx.syncer is not None:
        sync = ctx.syncer.status()
    download = ctx.download.status() if ctx.download else None
    poller = ctx.poller.status() if ctx.poller else None
    career = load_career(conn)
    worker = ctx.worker_status_for(career)
    db = list(
        conn.execute(
            "SELECT (SELECT MAX(id) FROM images), (SELECT MAX(updated_at) FROM jobs),"
            " (SELECT COUNT(*) FROM jobs WHERE status IN ('queued', 'running'))"
        ).fetchone()
    )
    selection = _selection_state(conn)
    db.extend(selection)
    side = sidebar(conn, career, worker, sync)
    # Any picture made, restored or removed changes the current set's sum of ids.
    current = list(
        conn.execute(
            "SELECT MAX(id), COUNT(*), TOTAL(id) FROM images INDEXED BY images_visible_current"
            " WHERE is_current = 1 AND storage_state!='purged'"
        ).fetchone()
    )
    if career:
        current.append(picture_revision(conn, career.id))
    shown = None
    if worker is not None:
        shown = [
            worker.state,
            worker.reason,
            worker.values,
            worker.since,
            worker.current.id if worker.current else None,
            worker.current.revision if worker.current else None,
            worker.cpu_stage,
            worker.cpu_pending,
            worker.cpu_active_error,
            worker.paused,
            worker.gpu_fault,
            worker.generate_now,
            worker.last_error,
        ]
    status = {
        "extra": extra,  # the first-run guide's own state (Phase 12f): the card's answer
        "career": career.id if career else None,
        "pictures": current,
        "db": db,
        "worker": shown,
        "sync": repr(sync),
        "download": repr(download),
        "side": side,
    }
    log = {
        "lines": [len(worker.log), worker.log[-1] if worker.log else None] if worker else None,
        "sync": db[3:5],
        "poller": repr(poller),
    }
    return {
        "status": {
            "rev": _digest(status),
            "selection_rev": _digest([status["career"], *selection]),
            **side,
        },
        "log": {"rev": _digest(log)},
        "pictures": {"rev": _digest([career.id if career else None, current, db[3]])},
        "manager": {"rev": manager_revision(conn, career.id if career else None)},
    }


def event(topic: str, data: dict[str, Any]) -> str:
    """One server-sent event."""
    return f"event: {topic}\ndata: {json.dumps(data, ensure_ascii=True)}\n\n"
