"""Web read models for review."""

from __future__ import annotations

import sqlite3
from typing import Any

from kitshot.core.domain import display_job_kind
from kitshot.persistence import image_checks, review_seen
from kitshot.persistence.retention import REVIEWABLE_FAILURE_SQL
from kitshot.web.queries.portraits import NO_CUSTOM_PORTRAIT_SQL, current_image_sql


def _review_where() -> str:
    """Latest non-cancelled failures for Review, excluding Never draw pins, custom portraits
    and legacy age failures while the player's age is still missing."""
    return "j.career_id = ? AND " + REVIEWABLE_FAILURE_SQL


def _flagged_where() -> str:
    """Current pictures sent to Review (Phase 17m, `images` as `i`) whose player has no queued
    or running job: a replacement under way takes them off the list until it is done."""
    return (
        f"i.career_id = ? AND i.flagged_at IS NOT NULL AND {current_image_sql('i')} AND NOT EXISTS"
        " (SELECT 1 FROM jobs a WHERE a.career_id = i.career_id AND a.unique_id = i.unique_id"
        " AND a.status IN ('queued', 'running'))"
        f" AND {NO_CUSTOM_PORTRAIT_SQL}"
    )


def review_count(conn: sqlite3.Connection, career_id: int) -> int:
    """Players in Review: their latest job failed its checks (unless they are pinned to never),
    or they were sent there."""
    return conn.execute(
        f"SELECT COUNT(*) FROM (SELECT j.unique_id FROM jobs j WHERE {_review_where()}"
        f" UNION SELECT i.unique_id FROM images i WHERE {_flagged_where()})",
        (career_id, career_id),
    ).fetchone()[0]


def review_entries(conn: sqlite3.Connection, career_id: int) -> list[tuple[int, str]]:
    """Each reason a person is in Review, as (unique ID, key): the keys
    `persistence.review_seen` stores when Review is opened."""
    return [
        (row[0], row[1])
        for row in conn.execute(
            f"SELECT j.unique_id, 'job:' || j.id FROM jobs j WHERE {_review_where()}"
            " UNION ALL SELECT i.unique_id, 'flag:' || i.id || ':' || i.flagged_at"
            f" FROM images i WHERE {_flagged_where()}",
            (career_id, career_id),
        )
    ]


def review_unseen_count(conn: sqlite3.Connection, career_id: int) -> int:
    """People in Review for a reason that came after Review was last opened: the sidebar's
    count, so it clears once the user has looked (user, 2026-12-01)."""
    seen = review_seen.seen_keys(conn, career_id)
    return len({uid for uid, key in review_entries(conn, career_id) if key not in seen})


def review_items(
    conn: sqlite3.Connection, career_id: int, *, keys: set[str] | None = None
) -> list[dict[str, Any]]:
    """Players whose latest job failed its checks and who are not pinned to never, with the best
    rejected try if kept, and players whose current picture was sent to Review (`flagged`,
    when; Phase 17m). Newest first: by the job's last change or the time it was sent.
    If supplied, fill keys with every listed reason, including both reasons on one card."""
    # A flag survives a missing master path; the comparison needs a viewable picture.
    rows = conn.execute(
        "SELECT j.id AS job_id, j.unique_id, j.kind, j.manual, j.reason, j.target_outfit, j.group_name, j.error, j.updated_at,"
        " p.name, p.age, p.in_scope, p.present, p.pin, c.name AS club, cur.flagged_at AS flagged,"
        " CASE WHEN cur.master_path IS NOT NULL THEN cur.id END AS current_id,"
        " rejected.id AS rejected_id, rejected.check_result AS rejected_check FROM jobs j"
        " JOIN players p ON p.career_id = j.career_id AND p.unique_id = j.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        " LEFT JOIN images cur ON cur.career_id = j.career_id AND cur.unique_id = j.unique_id"
        f" AND {current_image_sql('cur')}"
        " LEFT JOIN images rejected ON rejected.id = ("
        " SELECT i.id FROM images i WHERE i.career_id = j.career_id AND i.unique_id = j.unique_id"
        " AND i.is_current = 0 AND i.storage_state='full' AND i.master_path GLOB '*-rejected.png'"
        " AND NOT EXISTS (SELECT 1 FROM portrait_retention_owners o"
        " WHERE o.id=i.retention_owner AND o.current_identity=0) ORDER BY i.version DESC LIMIT 1)"
        f" WHERE {_review_where()}",
        (career_id,),
    ).fetchall()
    sent = conn.execute(
        "SELECT i.id AS flag_id, NULL AS job_id, i.unique_id, NULL AS kind, NULL AS manual, i.group_name, NULL AS error,"
        " i.flagged_at AS updated_at, p.name, p.age, p.in_scope, p.present, p.pin, c.name AS club,"
        " i.flagged_at AS flagged, CASE WHEN i.master_path IS NOT NULL THEN i.id END AS current_id,"
        " NULL AS rejected_id, NULL AS rejected_check FROM images i"
        " JOIN players p ON p.career_id = i.career_id AND p.unique_id = i.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        f" WHERE {_flagged_where()}",
        (career_id,),
    ).fetchall()
    if keys is not None:
        keys.update(f"job:{row['job_id']}" for row in rows)
        keys.update(f"flag:{row['flag_id']}:{row['flagged']}" for row in sent)
    failed = {r["unique_id"] for r in rows}
    items = []
    for r in [*rows, *(r for r in sent if r["unique_id"] not in failed)]:
        item = dict(r)
        item.pop("flag_id", None)
        item["display_kind"] = display_job_kind(
            r["kind"],
            r["manual"],
            reason=item.pop("reason", None),
            target_outfit=item.pop("target_outfit", None),
        )
        rejected_id = item.pop("rejected_id")
        rejected_check = item.pop("rejected_check")
        item["image"] = (
            {"id": rejected_id, "check": image_checks.json_record(rejected_check) or {}}
            if rejected_id is not None
            else None
        )
        items.append(item)
    items.sort(key=lambda it: (it["updated_at"] or "", it["job_id"] or 0), reverse=True)
    return items
