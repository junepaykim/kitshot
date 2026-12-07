"""Reconcile a portrait mutation inside its caller's write transaction, using only SQLite."""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime

from kitshot.core.retention import (
    MANAGER_HISTORY_LIMIT,
    RETENTION_GRACE_SECONDS,
    CleanupAction,
    VersionFacts,
    protected_selections,
    retention_action,
)
from kitshot.persistence.image_checks import json_record
from kitshot.persistence.retention_events import portrait_changed
from kitshot.persistence.retention_queue import coalesce_owner


def current_job_sql(alias: str) -> str:
    """Limit a jobs alias to the current occupant of a (career, UID) slot."""
    return (
        "NOT EXISTS (SELECT 1 FROM portrait_retention_owners lifetime"
        f" WHERE lifetime.career_id={alias}.career_id AND lifetime.unique_id={alias}.unique_id"
        f" AND lifetime.current_identity=1 AND {alias}.id<="
        "json_extract(lifetime.identity_evidence,'$.job_after_id'))"
    )


# Shared by the Review page and the retention transaction. Sidebar notification state
# deliberately doesn't enter this predicate. A no-pixel failure still offers an older PNG.
REVIEWABLE_FAILURE_SQL = (
    f"j.status = 'failed' AND {current_job_sql('j')} AND j.id = (SELECT MAX(jj.id) FROM jobs jj"
    " WHERE jj.career_id = j.career_id AND jj.unique_id = j.unique_id"
    " AND jj.status != 'cancelled') AND NOT EXISTS (SELECT 1 FROM players np"
    " WHERE np.career_id = j.career_id AND np.unique_id = j.unique_id"
    " AND (np.pin = 'never' OR (np.age IS NULL AND j.error = 'age unknown')))"
    " AND NOT EXISTS (SELECT 1 FROM custom_portraits cp"
    " WHERE cp.career_id=j.career_id AND cp.unique_id=j.unique_id)"
)
FULL_HISTORY_SQL = (
    "SELECT apply_seq,id FROM images WHERE retention_owner = ? AND storage_state = 'full'"
    " AND apply_seq IS NOT NULL ORDER BY apply_seq DESC, id DESC LIMIT ?"
)
LATEST_FAILURE_SQL = (
    "SELECT id FROM images WHERE retention_owner = ? AND storage_state = 'full'"
    " AND master_path GLOB '*-rejected.png' ORDER BY version DESC LIMIT 2"
)


# Application evidence available before assigning a legacy sequence. A rejected draw
# never enters history, including older rows that erroneously carry an application date.
LEGACY_APPLIED_AT_SQL = (
    "CASE WHEN COALESCE(i.master_path,'') NOT GLOB '*-rejected.png'"
    " AND COALESCE(CASE WHEN json_valid(i.check_result) THEN"
    " json_type(i.check_result,'$.passed') END,'') != 'false'"
    " THEN COALESCE(i.applied_at,i.restored_at,CASE WHEN i.is_current=1 THEN i.created_at END) END"
)


# The active upload is independently protected. It does not occupy a *prior* selection.
def prior_manager_uploads(
    conn: sqlite3.Connection, career_id: int, uid: int, limit: int, *, owner: int | None = None
) -> list[sqlite3.Row]:
    """Historical upload selections for this lifetime, excluding its active digest."""
    # Reusing identical PNG bytes for a later occupant replaces the live timestamp.
    # Closed owners retain their own application metadata independently of that row.
    return conn.execute(
        "SELECT h.digest,h.applied_at,h.apply_seq FROM manager_import_history h"
        " LEFT JOIN portrait_retention_owners o ON o.id=COALESCE(:owner,"
        " (SELECT id FROM portrait_retention_owners WHERE career_id=:career AND unique_id=:uid"
        " AND current_identity=1)) WHERE h.career_id=:career AND h.unique_id=:uid"
        " AND (:owner IS NULL OR (o.career_id=:career AND o.unique_id=:uid))"
        " AND (json_extract(o.identity_evidence,'$.import_after_seq') IS NULL"
        " OR h.apply_seq>json_extract(o.identity_evidence,'$.import_after_seq'))"
        " AND (o.current_identity IS NOT 0 OR h.apply_seq IS NULL OR h.apply_seq<=o.last_apply_seq)"
        " AND (o.current_identity IS 0 OR NOT EXISTS (SELECT 1 FROM custom_portraits cp"
        " WHERE cp.career_id=h.career_id AND cp.unique_id=h.unique_id AND cp.digest=h.digest))"
        " UNION ALL SELECT digest,applied_at,apply_seq FROM closed_manager_imports"
        " WHERE retention_owner=(SELECT id FROM portrait_retention_owners WHERE id=:owner"
        " AND career_id=:career AND unique_id=:uid)"
        " ORDER BY apply_seq DESC,applied_at DESC,digest DESC LIMIT :limit",
        {"owner": owner, "career": career_id, "uid": uid, "limit": limit},
    ).fetchall()


def _require_transaction(conn: sqlite3.Connection) -> None:
    if not conn.in_transaction:
        raise RuntimeError("Portrait retention requires the caller's write transaction")


def next_apply_seq(conn: sqlite3.Connection, owner: int) -> int:
    """Allocate the next live sequence, shared by generated pictures and manager uploads."""
    _require_transaction(conn)
    row = conn.execute(
        "UPDATE portrait_retention_owners SET last_apply_seq=last_apply_seq+1 WHERE id=?"
        " RETURNING last_apply_seq",
        (owner,),
    ).fetchone()
    if row is None:
        raise ValueError("Unknown portrait owner")
    return row[0]


def _store_upload_window(conn: sqlite3.Connection, owner: int, seqs: list[int]) -> None:
    conn.execute(
        "UPDATE portrait_retention_owners SET identity_evidence=json_set("
        " COALESCE(identity_evidence,'{}'),'$.upload_seqs',json(?)) WHERE id=?",
        (json.dumps(seqs), owner),
    )


def seed_upload_window(conn: sqlite3.Connection, owner: int) -> list[int]:
    """Index this manager's ten prior uploads plus a possible active digest once."""
    _require_transaction(conn)
    seqs = [
        row[0]
        for row in conn.execute(
            "SELECT h.apply_seq FROM portrait_retention_owners o JOIN manager_import_history h"
            " ON h.career_id=o.career_id AND h.unique_id=o.unique_id WHERE o.id=? AND h.apply_seq IS NOT NULL"
            " AND (json_extract(o.identity_evidence,'$.import_after_seq') IS NULL OR"
            " h.apply_seq>json_extract(o.identity_evidence,'$.import_after_seq'))"
            " AND (o.current_identity=1 OR h.apply_seq<=o.last_apply_seq)"
            " ORDER BY h.apply_seq DESC LIMIT ?",
            (owner, MANAGER_HISTORY_LIMIT + 1),
        )
    ]
    _store_upload_window(conn, owner, seqs)
    return seqs


def next_upload_seq(conn: sqlite3.Connection, owner: int, digest: str) -> int:
    """Stamp an upload selection immediately before storing it, retiring its old position."""
    _require_transaction(conn)
    evidence, previous = conn.execute(
        "SELECT json_extract(o.identity_evidence,'$.upload_seqs'),h.apply_seq"
        " FROM portrait_retention_owners o LEFT JOIN manager_import_history h"
        " ON h.career_id=o.career_id AND h.unique_id=o.unique_id AND h.digest=? WHERE o.id=?",
        (digest, owner),
    ).fetchone()
    recent = json.loads(evidence) if evidence is not None else seed_upload_window(conn, owner)
    seq = next_apply_seq(conn, owner)
    # There can be at most one occurrence of the old sequence. Re-selecting an existing
    # digest promotes it without consuming a second slot.
    recent = [value for value in recent if value != previous]
    _store_upload_window(conn, owner, [seq, *recent[:MANAGER_HISTORY_LIMIT]])
    return seq


def stamp_image(
    conn: sqlite3.Connection, owner: int, image_id: int, *, applied_at: str | None = None
) -> int:
    """Record a genuine application after the caller verifies the selection has changed."""
    seq = next_apply_seq(conn, owner)
    at = (
        applied_at
        if applied_at is not None
        else datetime.now(UTC).isoformat(timespec="microseconds")
    )
    row = conn.execute(
        "UPDATE images SET apply_seq=?, applied_at=?, retention_owner=? WHERE id=?"
        " AND (retention_owner=? OR (retention_owner IS NULL AND (career_id, unique_id) IN"
        " (SELECT career_id,unique_id FROM portrait_retention_owners WHERE id=? AND current_identity=1)))"
        " AND storage_state='full' RETURNING master_path,seed,render,published_background,published_path",
        (seq, at, owner, image_id, owner, owner),
    ).fetchone()
    if row is None:
        raise ValueError("Cannot apply this owner's portrait")
    render = json_record(row["render"])
    if render is not None:
        recipe = render.get("selected_appearance") or {}
        # A new candidate has its own publication history. A restore of the same
        # selected file can keep its last successful card until publication completes.
        if not isinstance(recipe, dict) or recipe.get("master_path") != row["master_path"]:
            recipe = {}
        if "background" not in recipe:
            published = row["published_background"]
            recipe["background"] = (
                published if published != "studio" or row["published_path"] else None
            )
        recipe.update(selection_revision=seq, master_path=row["master_path"], seed=row["seed"])
        render["selected_appearance"] = recipe
        conn.execute("UPDATE images SET render=? WHERE id=?", (json.dumps(render), image_id))
    return seq


def freeze_manager_history(conn: sqlite3.Connection, owner: int) -> list[int]:
    """Remember the generated slots before another person can select the same upload digest."""
    _require_transaction(conn)
    identity = conn.execute(
        "SELECT o.career_id,o.unique_id,i.id,cp.digest FROM portrait_retention_owners o"
        " LEFT JOIN images i ON i.career_id=o.career_id AND i.unique_id=o.unique_id"
        " AND i.is_current=1 AND i.retention_owner=o.id AND i.storage_state='full'"
        " LEFT JOIN custom_portraits cp ON cp.career_id=o.career_id AND cp.unique_id=o.unique_id"
        " WHERE o.id=? AND o.current_identity=1",
        (owner,),
    ).fetchone()
    career, uid, current, digest = identity
    # This one-time lifetime change can precede the migration of its legacy application
    # times. Match the backfill's timestamp, source and ID/digest tie-breaks in that case.
    generated = conn.execute(
        f"SELECT i.id, i.apply_seq, {LEGACY_APPLIED_AT_SQL} AS at FROM images i"
        " WHERE i.retention_owner=? AND i.storage_state='full' AND (i.apply_seq IS NOT NULL OR at IS NOT NULL)"
        " ORDER BY i.apply_seq DESC,at DESC,i.id DESC LIMIT ?",
        (owner, MANAGER_HISTORY_LIMIT + 1),
    ).fetchall()
    uploads = prior_manager_uploads(conn, career, uid, MANAGER_HISTORY_LIMIT, owner=owner)
    # Before backfill finishes, the newest seeded negative sequence still precedes every
    # unsequenced legacy entry. Positive live sequences always precede both groups.
    events = [(r["apply_seq"], r["at"] or "", 0, r["id"]) for r in generated]
    events.extend((r["apply_seq"], r["applied_at"], 1, r["digest"]) for r in uploads)
    events.sort(key=lambda event: (event[0] is not None, event[0] or 0, *event[1:]), reverse=True)
    applied, previous_uploads = [], []
    for position, (_, _, imported, key) in enumerate(events):
        if imported:
            previous_uploads.append(-position)
        else:
            applied.append((-position, key))
    return sorted(
        protected_selections(
            applied,
            current,
            manager=True,
            upload_selected=digest is not None,
            previous_uploads=previous_uploads,
        )
    )


@dataclass(frozen=True, slots=True)
class _Window:
    archive: bool
    selections: set[int]
    locked: int | None
    failures: tuple[int, ...]
    review_image: int | None

    def affected(self) -> frozenset[int]:
        ids = self.selections.union(self.failures)
        if self.locked is not None:
            ids.add(self.locked)
        return frozenset(ids)


def _window(conn: sqlite3.Connection, owner: int) -> _Window:
    _require_transaction(conn)
    identity = conn.execute(
        "SELECT career_id,unique_id,current_identity,is_archive_tier,was_human_manager,"
        " json_extract(identity_evidence,'$.locked_image'), json_extract(identity_evidence,'$.manager_history')"
        ", json_extract(identity_evidence,'$.upload_seqs') FROM portrait_retention_owners WHERE id=?",
        (owner,),
    ).fetchone()
    if identity is None:
        raise ValueError("Unknown portrait owner")
    career, uid, live, archive, manager, historical_lock, frozen_history, upload_seqs = identity
    manager = manager and frozen_history is None
    key = (career, uid)
    current = conn.execute(
        "SELECT id FROM images WHERE career_id=? AND unique_id=? AND is_current=1"
        " AND retention_owner=? AND storage_state='full'",
        (*key, owner),
    ).fetchone()
    locked_id = historical_lock
    if live:
        locked = conn.execute(
            "SELECT image_id FROM portrait_locks WHERE career_id=? AND unique_id=?", key
        ).fetchone()
        locked_id = locked[0] if locked else None
    applied = conn.execute(
        FULL_HISTORY_SQL, (owner, MANAGER_HISTORY_LIMIT + 1 if manager else 2)
    ).fetchall()
    uploads: list[int] = []
    has_upload = False
    if manager:
        active = (
            conn.execute(
                "SELECT h.apply_seq FROM custom_portraits cp LEFT JOIN manager_import_history h"
                " USING(career_id,unique_id,digest) WHERE cp.career_id=? AND cp.unique_id=?",
                key,
            ).fetchone()
            if live
            else None
        )
        has_upload = active is not None
        active_seq = active[0] if active else None
        recent = (
            json.loads(upload_seqs) if upload_seqs is not None else seed_upload_window(conn, owner)
        )
        uploads = [seq for seq in recent if seq != active_seq][:MANAGER_HISTORY_LIMIT]
    selections = protected_selections(
        applied,
        current[0] if current else None,
        manager=bool(manager),
        upload_selected=has_upload,
        previous_uploads=uploads,
    )
    if frozen_history is not None:
        selections.update(json.loads(frozen_history))
    failures = tuple(row[0] for row in conn.execute(LATEST_FAILURE_SQL, (owner,)))
    review_image = None
    if (
        failures
        and live
        and conn.execute(
            "SELECT 1 FROM jobs j JOIN players p USING(career_id,unique_id)"
            " WHERE j.career_id=? AND j.unique_id=? AND " + REVIEWABLE_FAILURE_SQL,
            key,
        ).fetchone()
    ):
        review_image = failures[0]
    return _Window(bool(archive), selections, locked_id, failures, review_image)


def retention_snapshot(conn: sqlite3.Connection, owner: int) -> frozenset[int]:
    """Capture the before-set while the same transaction still sees the previous selection."""
    return _window(conn, owner).affected()


def _schedule(
    conn: sqlite3.Connection, image_id: int, action: CleanupAction | None, now: int
) -> None:
    # Preserve every path and the claim token. Re-evaluate previously invalidated claims
    # even when the latest desired action happens to match the original one again.
    conn.execute(
        "UPDATE portrait_cleanup SET manifest=json_set(COALESCE(manifest,'{}'),"
        " '$.replacement', ?) WHERE image_id=? AND phase='preparing'"
        " AND (action IS NOT ? OR json_type(manifest,'$.replacement') IS NOT NULL)"
        " AND (json_type(manifest,'$.replacement') IS NULL"
        " OR json_extract(manifest,'$.replacement') IS NOT ?)",
        (action, image_id, action, action),
    )
    if action is None:
        conn.execute(
            "DELETE FROM portrait_cleanup WHERE image_id=? AND phase='waiting'", (image_id,)
        )
        return
    conn.execute(
        "INSERT INTO portrait_cleanup(image_id,action,eligible_at,scheduled_at,phase)"
        " VALUES(?,?,?,?,'waiting') ON CONFLICT(image_id) DO UPDATE SET"
        " action=excluded.action, eligible_at=excluded.eligible_at, scheduled_at=excluded.scheduled_at,"
        " attempts=0, last_error=NULL WHERE portrait_cleanup.phase='waiting'"
        " AND portrait_cleanup.action!=excluded.action",
        (image_id, action, now, now + RETENTION_GRACE_SECONDS),
    )


def _facts(conn: sqlite3.Connection, owner: int, image_id: int) -> sqlite3.Row | None:
    return conn.execute(
        f"SELECT apply_seq,held,legacy_hold, {LEGACY_APPLIED_AT_SQL} AS applied_at FROM images i WHERE id=?"
        " AND retention_owner=? AND storage_state='full'",
        (image_id, owner),
    ).fetchone()


def _action(image: sqlite3.Row, image_id: int, window: _Window) -> CleanupAction | None:
    applied = image["apply_seq"] is not None
    facts = VersionFacts(
        applied=applied,
        selected_or_rollback=image_id in window.selections,
        locked=image_id == window.locked,
        draft=image["held"] == "studio" or (image["held"] == "locked" and not applied),
        in_review=image_id == window.review_image,
        # A concurrent foreground operation can run before the legacy sequence pass.
        legacy_hold=bool(image["legacy_hold"]) or (not applied and image["applied_at"] is not None),
    )
    return retention_action(facts, archive=window.archive)


def current_action(conn: sqlite3.Connection, owner: int, image_id: int) -> CleanupAction | None:
    """Re-read protection under the write lock, including the mixed manager history."""
    image = _facts(conn, owner, image_id)
    return _action(image, image_id, _window(conn, owner)) if image is not None else None


def reconcile_retention(
    conn: sqlite3.Connection,
    owner: int,
    *,
    before: Iterable[int] = (),
    changed: Iterable[int] = (),
    now: int | None = None,
) -> None:
    """Classify only this event's explicit and displaced versions, including both recent failures."""
    portrait_changed(conn)
    window = _window(conn, owner)
    coalesce_owner(conn, owner)
    ids = window.affected().union(before, changed)
    if not ids:
        return
    at = int(time.time()) if now is None else now
    # ID lookups keep even large, unrelated histories out of the selection transaction.
    for image_id in ids:
        image = _facts(conn, owner, image_id)
        if image is not None:
            _schedule(conn, image_id, _action(image, image_id, window), at)


def reconcile_review_changes(
    conn: sqlite3.Connection, career_id: int, uids: Collection[int]
) -> None:
    """A pin, age or job transition can change which rejected picture Review offers."""
    if not uids:
        return
    _require_transaction(conn)
    # Drive the lookup from the changed UIDs even in a career with many prior failures.
    # Both the current-identity lookup and the rejected-image existence check are indexed.
    owners = conn.execute(
        "SELECT o.id FROM json_each(?) u CROSS JOIN portrait_retention_owners o"
        " WHERE o.career_id=? AND o.unique_id=u.value AND o.current_identity=1 AND EXISTS"
        " (SELECT 1 FROM images WHERE retention_owner=o.id AND storage_state='full'"
        " AND master_path GLOB '*-rejected.png')",
        (json.dumps(list(set(uids))), career_id),
    ).fetchall()
    for owner in owners:
        reconcile_retention(conn, owner["id"])
