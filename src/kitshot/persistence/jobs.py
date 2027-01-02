"""Queue persistence and transitions. Mutations are serialized by SQLite write transactions."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from datetime import UTC, date, datetime
from threading import Event
from typing import Any

from kitshot.core.age import age_wording, audience
from kitshot.core.body import BodyThresholds
from kitshot.core.domain import PRIORITIZE_REASON, FinishedStatus, JobKind
from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.man_traits import ManSheet, sample_man_sheet
from kitshot.core.planner import TIER_MANUAL, Plan
from kitshot.core.records import CLUB_MEDIA_ROLES, HUMAN_MANAGER_JOB, is_first_team_manager
from kitshot.core.settings_values import Settings
from kitshot.core.traits import CharacterSheet, personality_from_json, sample_sheet
from kitshot.persistence.db import ACTIVE_CAREER_ORDER, active_career_id, transaction
from kitshot.persistence.portrait_mutation import portrait_mutation
from kitshot.persistence.portrait_versions import reserve_version
from kitshot.persistence.retention import current_job_sql, reconcile_review_changes
from kitshot.persistence.settings import load_settings
from kitshot.persistence.sheet_store import (
    load_man_sheet,
    load_sheet,
    man_sheet_for,
    sample_companion,
    sheet_for,
)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class JobGone(RuntimeError):
    """The selected job was changed, cancelled, or claimed before it could start."""


def load_career(conn: sqlite3.Connection, key: str | None = None) -> Career | None:
    """The named career, or the active one: the career whose save was written last."""
    if key is not None:
        row = conn.execute(
            "SELECT id, key, display_name, last_game_date FROM careers WHERE key = ?", (key,)
        ).fetchone()
    else:
        row = conn.execute(
            "SELECT id, key, display_name, last_game_date FROM careers"
            f" ORDER BY {ACTIVE_CAREER_ORDER} LIMIT 1"
        ).fetchone()
    if row is None:
        return None
    return Career(row["id"], row["key"], row["display_name"], _date(row["last_game_date"]))


def _date(text: str | None) -> date | None:
    try:
        return date.fromisoformat(text) if text else None
    except ValueError:
        return None


QUEUE_ORDER = "j.skipped, j.tier, j.rank, j.id"
"""The indexed queue order, used without model grouping and for shared queue reads."""

_WITHOUT_CUSTOM_PORTRAIT = (
    "NOT EXISTS (SELECT 1 FROM custom_portraits cp WHERE cp.career_id = {job}.career_id"
    " AND cp.unique_id = {job}.unique_id)"
)


_PEOPLE_JOINS = (
    " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
    " LEFT JOIN manager_studio ms ON ms.career_id = p.career_id AND ms.unique_id = p.unique_id"
)


def _queue_query(career_id: int, f: JobFilter) -> tuple[str, list[str | int]]:
    """The queue and its selection predicates, shared by the job and count queries."""
    query = (
        " FROM jobs j"
        + _PEOPLE_JOINS
        + " WHERE j.career_id = ? AND j.status = 'queued' AND "
        + _WITHOUT_CUSTOM_PORTRAIT.format(job="j")
    )
    params: list[str | int] = [career_id]
    conditions = []
    if f.groups is not None:
        groups = sorted(f.groups)
        placeholders = ", ".join("?" for _ in groups)
        conditions.append(f"j.group_name IN ({placeholders})" if groups else "0")
        params.extend(groups)
    if f.my_club_only:
        conditions.append("p.at_my_club = 1")
    if conditions:
        selection = " AND ".join(conditions)
        if f.manual_always:
            selection = f"j.manual = 1 OR ({selection})"
        query += f" AND ({selection})"
    return query, params


def queued_counts(conn: sqlite3.Connection, career_id: int, f: JobFilter) -> dict[str, int]:
    query, params = _queue_query(career_id, f)
    return dict(
        conn.execute("SELECT j.group_name, COUNT(*)" + query + " GROUP BY j.group_name", params)
    )


def queued_jobs(
    conn: sqlite3.Connection,
    career_id: int,
    f: JobFilter,
    *,
    job_id: int | None = None,
    limit: int | None = None,
    exclude_people: tuple[int, ...] = (),
    role_models: tuple[str, str, str] | None = None,
    resident_model: str | None = None,
) -> list[Job]:
    """Queue order, optionally grouping effective Players, Staff and Journalists model keys."""
    query, params = _queue_query(career_id, f)
    if job_id is not None:
        query += " AND j.id = ?"
        params.append(job_id)
    if exclude_people:
        placeholders = ",".join("?" for _ in exclude_people)
        query += f" AND j.unique_id NOT IN ({placeholders})"
        params.extend(exclude_people)
    fields = (
        "SELECT j.id, j.unique_id, j.kind, j.group_name, j.target_club_id, j.target_band,"
        " j.target_outfit, j.drafts, j.manual, j.traits_version, j.revision, j.reserved_portrait_version,"
        " j.reason,"
        " p.name, p.at_my_club, p.is_goalkeeper,"
        " p.height_cm, p.strength, p.age, p.personality, p.is_staff,"
        " p.staff_job, p.media_role, p.nation, p.female, p.fm_skin_tone, p.fm_hair_colour,"
        " (SELECT c.gender FROM clubs c WHERE c.career_id = p.career_id AND c.club_id = p.club_id)"
        " AS club_gender, ms.gender AS gender_override"
    )
    if job_id is None and role_models is not None and len(set(role_models)) > 1:
        players, staff, journalists = role_models
        order = "q.skipped, q.tier, q.resident DESC, q.head_rank, q.head_id, q.rank, q.id"
        # Rank only the filtered IDs and fetch portrait fields for the selected window.
        # Staff flags and club contact roles follow StyleSettings.model_for.
        staff_roles = ", ".join("?" for _ in CLUB_MEDIA_ROLES)
        rows = conn.execute(
            f"""
            WITH eligible AS (
                SELECT j.id, j.skipped, j.tier, j.rank,
                    CASE
                        WHEN p.is_staff <> 0 OR p.media_role IN ({staff_roles})
                            THEN ?
                        WHEN p.media_role IS NOT NULL THEN ?
                        ELSE ?
                    END AS model_key
                {query}
            ), ordered AS (
                SELECT id, skipped, tier, rank, model_key IS ? AS resident,
                    FIRST_VALUE(rank) OVER model_group AS head_rank,
                    FIRST_VALUE(id) OVER model_group AS head_id
                FROM eligible
                WINDOW model_group AS (PARTITION BY skipped, tier, model_key ORDER BY rank, id)
            ), picked AS (
                SELECT * FROM ordered q ORDER BY {order} LIMIT ?
            )
            {fields} FROM picked q JOIN jobs j ON j.id = q.id {_PEOPLE_JOINS}
            ORDER BY {order}
            """,
            (
                *CLUB_MEDIA_ROLES,
                staff,
                journalists,
                players,
                *params,
                resident_model,
                -1 if limit is None else limit,
            ),
        )
    else:
        query += f" ORDER BY {QUEUE_ORDER}"
        if limit is not None:
            query += " LIMIT ?"
            params.append(limit)
        rows = conn.execute(fields + query, params)
    return [
        Job(
            id=r["id"],
            unique_id=r["unique_id"],
            kind=r["kind"],
            group=r["group_name"],
            target_club_id=r["target_club_id"],
            target_band=r["target_band"],
            target_outfit=r["target_outfit"],
            reason=r["reason"],
            drafts=r["drafts"],
            name=r["name"],
            at_my_club=bool(r["at_my_club"]),
            goalkeeper=bool(r["is_goalkeeper"]),
            height_cm=r["height_cm"],
            strength=r["strength"],
            age=r["age"],
            manual=bool(r["manual"]),
            traits_version=r["traits_version"],
            revision=r["revision"],
            reserved_portrait_version=r["reserved_portrait_version"],
            personality=personality_from_json(r["personality"]),
            staff=bool(r["is_staff"]),
            staff_job=r["staff_job"],
            media_role=r["media_role"],
            nation=r["nation"],
            female=bool(r["female"]) if r["female"] is not None else None,
            club_gender=r["club_gender"],
            gender_override=r["gender_override"],
            fm_skin_tone=r["fm_skin_tone"],
            fm_hair_colour=r["fm_hair_colour"],
        )
        for r in rows
    ]


@contextmanager
def claim_transaction(conn: sqlite3.Connection, cancelled: Event | None) -> Iterator[None]:
    if cancelled is None:
        with transaction(conn):
            yield
        return
    # sqlite3_interrupt cannot interrupt SQLite's busy-timeout sleep. Wait on the
    # control event between attempts at BEGIN IMMEDIATE, keeping the usual deadline.
    timeout_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    deadline = time.monotonic() + timeout_ms / 1000
    with ExitStack() as stack:
        conn.execute("PRAGMA busy_timeout=0")
        try:
            while not cancelled.is_set():
                try:
                    stack.enter_context(transaction(conn))
                    break
                except sqlite3.OperationalError as exc:
                    remaining = deadline - time.monotonic()
                    code = getattr(exc, "sqlite_errorcode", 0)
                    if code & 0xFF != sqlite3.SQLITE_BUSY or remaining <= 0:
                        raise
                    cancelled.wait(min(remaining, 0.05))
            else:
                raise JobGone("Claim interrupted before acquiring the write lock")
        finally:
            conn.execute(f"PRAGMA busy_timeout={timeout_ms}")
        yield


def claim(
    conn: sqlite3.Connection,
    career_id: int,
    selected: Job,
    *,
    active_only: bool = False,
    prepare: Callable[[Job], Job] | None = None,
    output_occupied: Callable[[int], bool] | None = None,
    cancelled: Event | None = None,
) -> Job:
    """Validate, claim and optionally prepare a selection under one write lock."""
    preparation_error: BaseException | None = None
    with claim_transaction(conn, cancelled):
        if active_only and active_career_id(conn) != career_id:
            raise JobGone("The active career changed")
        current = next(iter(queued_jobs(conn, career_id, JobFilter(), job_id=selected.id)), None)
        if current != selected:
            raise JobGone(f"job {selected.id} changed or is no longer queued")
        player = conn.execute(
            "SELECT present, in_scope, pin FROM players WHERE career_id = ? AND unique_id = ?",
            (career_id, selected.unique_id),
        ).fetchone()
        if (
            not player["present"]
            or not player["in_scope"]
            or player["pin"] == "never"
            or (current.drafts and (not current.staff or current.staff_job != HUMAN_MANAGER_JOB))
        ):
            conn.execute(
                "UPDATE jobs SET status = 'cancelled', error = 'player no longer eligible',"
                " updated_at = ? WHERE id = ?",
                (now(), selected.id),
            )
            reconcile_review_changes(conn, career_id, (selected.unique_id,))
            current = None
        else:
            version = current.reserved_portrait_version
            if version is None:
                version = reserve_version(
                    conn, career_id, current.unique_id, output_occupied=output_occupied
                )
            if version is None:
                preparation_error = JobGone("Advanced past interrupted portrait files; retry claim")
            else:
                conn.execute(
                    "UPDATE jobs SET status = 'running', revision = revision + 1,"
                    " reserved_portrait_version = ?, error = NULL, updated_at = ? WHERE id = ?",
                    (version, now(), current.id),
                )
                current = replace(
                    current, revision=current.revision + 1, reserved_portrait_version=version
                )
            if version is not None and prepare is not None:
                try:
                    current = prepare(current)
                except BaseException as exc:
                    if not conn.in_transaction:
                        raise  # SQLite already rolled back the entire claim.
                    # Keep the interruption and any completed allocation in the job's
                    # history. Re-raise only after the queued row has been committed.
                    release(conn, current.id, str(exc)[:500], revision=current.revision)
                    preparation_error = exc
    if preparation_error is not None:
        raise preparation_error
    if current is None:
        raise JobGone(f"job {selected.id}'s player is no longer eligible")
    return current


def require_running(conn: sqlite3.Connection, job_id: int, *, revision: int | None = None) -> None:
    """A custom portrait, pin or photo scan can stop a job between GPU calls."""
    if (
        conn.execute(
            "SELECT 1 FROM jobs WHERE id = ? AND status = 'running'"
            " AND (? IS NULL OR revision = ?) AND " + _WITHOUT_CUSTOM_PORTRAIT.format(job="jobs"),
            (job_id, revision, revision),
        ).fetchone()
        is None
    ):
        raise JobGone(f"job {job_id} is no longer running")


_LOCKED_AUTOMATIC = """jobs.manual = 0 AND EXISTS (
    SELECT 1 FROM portrait_locks l WHERE l.career_id = jobs.career_id
    AND l.unique_id = jobs.unique_id
)"""


def _interrupted_state(fallback_error: str = "error") -> str:
    """SQL assignments shared by all returns to the queue. A scope change or portrait
    lock may have withdrawn an automatic selection while the job was running."""
    return f"""
    status = CASE WHEN {_LOCKED_AUTOMATIC} THEN 'cancelled'
    WHEN {_WITHOUT_CUSTOM_PORTRAIT.format(job="jobs")} AND (manual OR EXISTS (
        SELECT 1 FROM players p WHERE p.career_id = jobs.career_id
        AND p.unique_id = jobs.unique_id AND p.group_name IS NOT NULL
    )) THEN 'queued' ELSE 'cancelled' END,
    error = CASE WHEN {_LOCKED_AUTOMATIC} THEN 'portrait locked' ELSE {fallback_error} END
    """


def _after_interruption(conn: sqlite3.Connection, row: sqlite3.Row | None) -> str | None:
    if row is None:
        return None
    if row["status"] == "cancelled":
        reconcile_review_changes(conn, row["career_id"], (row["unique_id"],))
    return row["status"]


def release(
    conn: sqlite3.Connection, job_id: int, error: str, *, revision: int | None = None
) -> None:
    with nullcontext() if conn.in_transaction else transaction(conn):
        row = conn.execute(
            f"UPDATE jobs SET {_interrupted_state('?')}, updated_at = ?"
            " WHERE id = ? AND status = 'running' AND (? IS NULL OR revision = ?)"
            " RETURNING status,career_id,unique_id",
            (error, now(), job_id, revision, revision),
        ).fetchone()
        _after_interruption(conn, row)


def requeue_stale(conn: sqlite3.Connection) -> int:
    """Caller holds the worker lock. Preserve the interrupted job's sheet allocation."""
    with transaction(conn):
        statuses = conn.execute(
            f"UPDATE jobs SET {_interrupted_state()}, updated_at = ?"
            " WHERE status = 'running' RETURNING status,career_id,unique_id",
            (now(),),
        ).fetchall()
        return sum(_after_interruption(conn, row) == "queued" for row in statuses)


def skip(conn: sqlite3.Connection, job_id: int, *, revision: int | None = None) -> str | None:
    """Move the running job to the back of the queue with its assigned sheet and seeds.
    Return its new status, or None if it was no longer running. A withdrawn automatic
    selection is cancelled instead of being returned to the queue."""
    with transaction(conn):
        row = conn.execute(
            f"UPDATE jobs SET {_interrupted_state()}, updated_at = ?, skipped ="
            " (SELECT COALESCE(MAX(s.skipped), 0) + 1 FROM jobs s"
            " WHERE s.career_id = jobs.career_id)"
            " WHERE id = ? AND status = 'running' AND (? IS NULL OR revision = ?)"
            " RETURNING status,career_id,unique_id",
            (now(), job_id, revision, revision),
        ).fetchone()
        return _after_interruption(conn, row)


def send_to_review(conn: sqlite3.Connection, job_id: int, error: str) -> bool:
    """Fail a job the worker could not get through (the graphics driver failed while drawing
    it, more than once), so it waits on the review list instead of being tried again. No
    picture is kept. False if the job is no longer queued or running."""
    with transaction(conn):
        person = conn.execute(
            "SELECT career_id,unique_id FROM jobs WHERE id=? AND status IN ('queued','running')",
            (job_id,),
        ).fetchone()
        if person is None:
            return False
        with portrait_mutation(conn, *person):
            conn.execute(
                "UPDATE jobs SET status='failed', error=?, updated_at=? WHERE id=?",
                (error, now(), job_id),
            )
        return True


def finish(
    conn: sqlite3.Connection,
    job_id: int,
    status: FinishedStatus,
    attempts: int,
    error: str | None = None,
) -> None:
    """Caller commits the picture and completion in the same transaction."""
    cur = conn.execute(
        "UPDATE jobs SET status = ?, attempts = ?, error = ?, updated_at = ?"
        " WHERE id = ? AND status = 'running' AND " + _WITHOUT_CUSTOM_PORTRAIT.format(job="jobs"),
        (status, attempts, error, now(), job_id),
    )
    if cur.rowcount != 1:
        raise JobGone(f"job {job_id} is no longer running")


def _sheet_kwargs(
    job: Job, body: BodyThresholds, personality_weight: int, settings: Settings
) -> dict[str, Any]:
    """The job's facts as `sample_sheet` (and `sheet_for`) take them: one mapping for the
    allocated sheet and its preview, so the two cannot draw different people."""
    return {
        "height_cm": job.height_cm,
        "strength": job.strength,
        "body": body,
        "personality": job.personality,
        "fm_skin_tone": job.fm_skin_tone,
        "fm_hair_colour": job.fm_hair_colour,
        "personality_weight": personality_weight,
        "manager": job.staff and is_first_team_manager(job.staff_job),
        "nation": job.nation,
        **_appearance_kwargs(job, settings),
    }


def _appearance_kwargs(job: Job, settings: Settings) -> dict[str, Any]:
    return {
        "palette_mode": settings.style.palette_mode,
        "round_eyes": settings.my_club.round_eyes if job.at_my_club else 0.0,
        "banned_traits": settings.my_club.banned_traits if job.at_my_club else frozenset(),
    }


def _man_sheet_kwargs(job: Job, personality_weight: int) -> dict[str, Any]:
    """The job's facts as `sample_man_sheet` (and `man_sheet_for`) take them."""
    return {
        "nation": job.nation,
        "personality": job.personality,
        "fm_skin_tone": job.fm_skin_tone,
        "fm_hair_colour": job.fm_hair_colour,
        "personality_weight": personality_weight,
    }


def preview_sheet(
    career_key: str,
    job: Job,
    version: int,
    settings: Settings,
    *,
    conn: sqlite3.Connection | None = None,
) -> CharacterSheet:
    """Preview the requested version. A persisted identity takes precedence over new settings."""
    if conn is not None:
        career = load_career(conn, career_key)
        if career is not None:
            found = load_sheet(conn, career.id, job.unique_id, version)
            if found is not None:
                return found[1]
    return sample_sheet(
        career_key,
        job.unique_id,
        version,
        **_sheet_kwargs(job, settings.body, settings.personality.weight, settings),
    )


def preview_man_sheet(
    career_key: str,
    job: Job,
    version: int,
    settings: Settings,
    *,
    conn: sqlite3.Connection | None = None,
    sheet: CharacterSheet | None = None,
) -> ManSheet:
    """Preview an existing version from its stored identity, or a new one from current policy.

    Pass the caller's connection for stored versions, or its already loaded parent
    sheet when the companion is known to be absent. A new version needs neither.
    """
    facts = _man_sheet_kwargs(job, settings.personality.weight)
    if conn is not None:
        career = load_career(conn, career_key)
        if career is not None:
            man = load_man_sheet(conn, career.id, job.unique_id, version)
            if man is not None:
                return man
            parent = load_sheet(conn, career.id, job.unique_id, version)
            if parent is not None:
                sheet = parent[1]
    if sheet is not None:
        return sample_companion(career_key, job.unique_id, version, sheet, **facts)
    return sample_man_sheet(
        career_key, job.unique_id, version, **facts, **_appearance_kwargs(job, settings)
    )


@contextmanager
def _sheet_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    if not conn.in_transaction:
        with transaction(conn):
            yield
        return
    # A failed allocation rolls back its own writes. When preparing both kinds of
    # sheet in a single claim, the first completed allocation survives the second.
    conn.execute("SAVEPOINT allocate_sheet")
    try:
        yield
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK TO allocate_sheet")
        raise
    finally:
        if conn.in_transaction:
            conn.execute("RELEASE allocate_sheet")


def allocate_sheet(
    conn: sqlite3.Connection,
    career: Career,
    job: Job,
    body: BodyThresholds,
    personality_weight: int,
    *,
    settings: Settings | None = None,
) -> tuple[int, CharacterSheet]:
    """Assign a sheet once per job, atomically with sampling, before GPU work starts."""
    with _sheet_transaction(conn):
        row = conn.execute(
            "SELECT traits_version FROM jobs WHERE id = ? AND status = 'running'", (job.id,)
        ).fetchone()
        if row is None:
            raise JobGone(f"job {job.id} is no longer running")
        if row[0] is not None:
            found = load_sheet(conn, career.id, job.unique_id, row[0])
            if found is None:
                raise RuntimeError(f"job {job.id}'s assigned character sheet is missing")
            return found
        version, sheet = sheet_for(
            conn,
            career.id,
            career.key,
            job.unique_id,
            **_sheet_kwargs(job, body, personality_weight, settings or load_settings(conn)),
            new_face=job.kind == "reroll",
            activate=False,
        )
        conn.execute("UPDATE jobs SET traits_version = ? WHERE id = ?", (version, job.id))
        return version, sheet


def allocate_man_sheet(
    conn: sqlite3.Connection, career: Career, job: Job, version: int, personality_weight: int
) -> ManSheet:
    """The men's sheet of the job's assigned sheet version (`allocate_sheet`), stored with it
    before GPU work starts, so an interrupted job draws the same man again."""
    with _sheet_transaction(conn):
        row = conn.execute(
            "SELECT traits_version FROM jobs WHERE id = ? AND status = 'running'", (job.id,)
        ).fetchone()
        if row is None:
            raise JobGone(f"job {job.id} is no longer running")
        if row[0] != version:
            raise RuntimeError(f"job {job.id} is assigned sheet {row[0]}, not {version}")
        return man_sheet_for(
            conn,
            career.id,
            career.key,
            job.unique_id,
            version,
            **_man_sheet_kwargs(job, personality_weight),
        )


def apply_plan(conn: sqlite3.Connection, career_id: int, p: Plan) -> None:
    timestamp = now()
    conn.executemany(
        "UPDATE jobs SET status = 'cancelled', error = ?, updated_at = ?"
        " WHERE id = ? AND status = ?",
        [(a.reason, timestamp, a.job_id, a.status) for a in p.cancel],
    )
    conn.executemany(
        "INSERT INTO jobs (career_id, unique_id, kind, group_name, manual, tier, rank, status,"
        " target_club_id, target_band, target_outfit, reason, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, 0, ?, ?, 'queued', ?, ?, ?, ?, ?, ?)",
        [
            (
                career_id,
                a.unique_id,
                a.job.kind,
                a.job.group.value,
                a.job.tier,
                a.job.rank,
                a.job.target_club_id,
                a.job.target_band,
                a.job.target_outfit,
                a.job.reason,
                timestamp,
                timestamp,
            )
            for a in p.enqueue
        ],
    )
    conn.executemany(
        "UPDATE jobs SET kind=:kind,group_name=:group_name,tier=:tier,rank=:rank,"
        " target_club_id=:club,target_band=:band,target_outfit=:outfit,reason=:reason,"
        " updated_at=:at,revision=revision+1, reserved_portrait_version=CASE"
        " WHEN (kind,group_name,target_club_id,target_band,target_outfit)"
        " IS (:kind,:group_name,:club,:band,:outfit) THEN reserved_portrait_version END"
        " WHERE id=:id AND status='queued'",
        [
            {
                "id": a.job_id,
                "kind": a.job.kind,
                "group_name": a.job.group.value,
                "tier": a.job.tier,
                "rank": a.job.rank,
                "club": a.job.target_club_id,
                "band": a.job.target_band,
                "outfit": a.job.target_outfit,
                "reason": a.job.reason,
                "at": timestamp,
            }
            for a in p.update
        ],
    )
    if p.enqueue or p.cancel:
        reconcile_review_changes(conn, career_id, {a.unique_id for a in (*p.enqueue, *p.cancel)})


def queue_manual(
    conn: sqlite3.Connection,
    career_id: int,
    p: sqlite3.Row,
    kind: JobKind,
    group: str,
    rank: float,
    reason: str,
    settings: Settings,
    *,
    drafts: int | None = None,
) -> None:
    """Queue a manual job for the player, taking over their queued automatic job if any (and
    its place: a skipped job comes forward with the new request)."""
    band = age_wording(p["age"], group, bool(p["at_my_club"]), settings.age, **audience(p))
    timestamp = now()
    values = (kind, group, TIER_MANUAL, rank, p["club_id"], band, reason, drafts)
    with nullcontext() if conn.in_transaction else transaction(conn):
        traits_version = None
        if reason == "requested: retry":
            # Review creates a new job for the latest failure. Keep its allocated
            # identity even if it was a reroll that never became the active picture.
            failed = conn.execute(
                "SELECT j.traits_version FROM jobs j WHERE j.career_id=? AND j.unique_id=?"
                f" AND j.status='failed' AND {current_job_sql('j')} ORDER BY j.id DESC LIMIT 1",
                (career_id, p["unique_id"]),
            ).fetchone()
            if failed is not None:
                traits_version = failed[0]
        cur = conn.execute(
            "UPDATE jobs SET kind = ?, group_name = ?, manual = 1, tier = ?, rank = ?,"
            " target_club_id = ?, target_band = ?, reason = ?, drafts = ?, error = NULL, updated_at = ?,"
            " traits_version = ?, reserved_portrait_version = NULL, revision = revision + 1, skipped = 0"
            " WHERE career_id = ? AND unique_id = ? AND status = 'queued'",
            (*values, timestamp, traits_version, career_id, p["unique_id"]),
        )
        if cur.rowcount == 0:
            conn.execute(
                "INSERT INTO jobs (career_id, unique_id, kind, group_name, manual, tier, rank,"
                " status, target_club_id, target_band, reason, drafts, traits_version, created_at, updated_at)"
                " VALUES (?, ?, ?, ?, 1, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?)",
                (
                    career_id,
                    p["unique_id"],
                    kind,
                    group,
                    TIER_MANUAL,
                    rank,
                    *values[4:],
                    traits_version,
                    timestamp,
                    timestamp,
                ),
            )
            reconcile_review_changes(conn, career_id, (p["unique_id"],))


def prioritize(conn: sqlite3.Connection, career_id: int, uid: int, rank: float) -> bool:
    """Promote or move a queued job without replacing its rendering targets or sheet."""
    cur = conn.execute(
        "UPDATE jobs SET manual=1, tier=?, rank=?, skipped=0, revision=revision+1,"
        " reason=CASE WHEN manual=1 THEN reason ELSE ? END, updated_at=?"
        " WHERE career_id=? AND unique_id=? AND status='queued'",
        (TIER_MANUAL, rank, PRIORITIZE_REASON, now(), career_id, uid),
    )
    return cur.rowcount == 1


def cancel_manual(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row | None:
    """Withdraw a queued manual job, returning the reason and group for pin reconciliation."""
    return conn.execute(
        "UPDATE jobs SET status='cancelled', error='cancelled in the UI', updated_at=?"
        " WHERE career_id=? AND unique_id=? AND status='queued' AND manual=1"
        " RETURNING group_name, reason",
        (now(), career_id, uid),
    ).fetchone()
