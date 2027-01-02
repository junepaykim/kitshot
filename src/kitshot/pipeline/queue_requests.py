"""Change quality without turning an existing manual request into a new Generate."""

from __future__ import annotations

import sqlite3

from kitshot.core.age import age_wording, audience
from kitshot.core.classify import Group
from kitshot.core.planner import DesiredJob, Plan, Update
from kitshot.core.settings_values import Settings
from kitshot.persistence import jobs
from kitshot.pipeline import manual_common as common
from kitshot.pipeline.reclassification import classify_and_plan


def change_group(
    conn: sqlite3.Connection,
    career_id: int,
    uids: list[int],
    settings: Settings,
    group: str,
    *,
    active_only: bool,
    read_settings: common.SettingsReader,
) -> None:
    """Retain rank, skip position, draft count, traits, request type and automatic pins."""
    target = Group(group)
    with common._pin_transaction(
        conn, career_id, active_only, settings, read_settings, uids
    ) as current:
        updates = []
        for uid in uids:
            p = common._player(conn, career_id, uid)
            if why := common._refusal(p):
                raise common._refused(why, name=p["name"])
            if p["locked_image_id"] is not None:
                raise common._refused(common.REFUSALS["portrait_locked"], name=p["name"])
            job = conn.execute(
                "SELECT * FROM jobs WHERE career_id=? AND unique_id=? AND manual=1 AND status='queued'",
                (career_id, uid),
            ).fetchone()
            if job is None:
                raise common.ManualError("No queued request")
            reason = job["reason"]
            if reason == common._generate_reason(job["group_name"]):
                common._set_pin(conn, career_id, uid, group)
                reason = common._generate_reason(group)
            band = age_wording(p["age"], group, bool(p["at_my_club"]), current.age, **audience(p))
            desired = DesiredJob(
                job["kind"],
                target,
                job["tier"],
                job["rank"],
                p["club_id"],
                band,
                reason,
                job["target_outfit"],
            )
            updates.append(Update(job["id"], uid, desired))
        jobs.apply_plan(conn, career_id, Plan(update=tuple(updates)))
        classify_and_plan(conn, career_id, current, only=uids)


def redraw(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    group: str,
    *,
    active_only: bool,
    read_settings: common.SettingsReader,
) -> None:
    """Request a fresh drawing at the selected quality without changing the person's pin."""
    from kitshot.pipeline.manual import _redraw_job

    with common._action_transaction(
        conn, career_id, active_only, settings, read_settings
    ) as current:
        person = common._player(conn, career_id, uid)
        kind, _, reason, _ = _redraw_job(conn, career_id, person, "redraw")
        jobs.queue_manual(
            conn,
            career_id,
            person,
            kind,
            Group(group).value,
            common.request_rank(None),
            reason,
            current,
        )
        classify_and_plan(conn, career_id, current, only=[uid])
