"""Stable portrait lifetimes within a career. Mutations use the caller's write lock."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection
from dataclasses import dataclass

from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.persistence import publication
from kitshot.persistence.retention import (
    freeze_manager_history,
    next_upload_seq,
    reconcile_retention,
    retention_snapshot,
    seed_upload_window,
)


@dataclass(frozen=True, slots=True)
class Observation:
    name: str
    dob: str | None
    archive: bool
    manager: bool


def _live(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM portrait_retention_owners WHERE career_id=? AND unique_id=?"
        " AND current_identity=1",
        (career_id, uid),
    ).fetchone()


def _closed_history(conn: sqlite3.Connection, cid: int, uid: int) -> dict[str, int]:
    job, sheet = conn.execute(
        "SELECT (SELECT MAX(id) FROM jobs WHERE career_id=? AND unique_id=?"
        " AND status NOT IN ('queued','running')),"
        " (SELECT MAX(version) FROM traits WHERE career_id=? AND unique_id=?)",
        (cid, uid, cid, uid),
    ).fetchone()
    return {"job_after_id": job or 0, "traits_after_version": sheet or 0}


def vacated_limits(conn: sqlite3.Connection, cid: int, uid: int) -> dict[str, int]:
    """Boundaries for a new occupant following a correction away from a recycled UID."""
    prior = conn.execute(
        "SELECT last_apply_seq,json_extract(identity_evidence,'$.closed_history')"
        " FROM portrait_retention_owners WHERE career_id=? AND unique_id=? AND current_identity=0"
        " ORDER BY last_apply_seq DESC,id DESC LIMIT 1",
        (cid, uid),
    ).fetchone()
    if prior is None:
        return {}
    # Older closed owners lack the exact cutoffs. Keep ambiguous terminal work and
    # sheets at the old UID. Active jobs survived because they belong to the new occupant.
    limits = json.loads(prior[1]) if prior[1] is not None else _closed_history(conn, cid, uid)
    return {**limits, "import_after_seq": prior[0]}


def ensure_owner(conn: sqlite3.Connection, career_id: int, unique_id: int) -> int:
    """Find/create a lifetime for a known portrait, import, qualifying role or manager."""
    owner = _live(conn, career_id, unique_id)
    if owner:
        return owner["id"]
    person = conn.execute(
        "SELECT name,birth_date,is_staff,staff_job,media_role,outfit_cadence FROM players"
        " WHERE career_id=? AND unique_id=?",
        (career_id, unique_id),
    ).fetchone()
    evidence = vacated_limits(conn, career_id, unique_id)
    if person:
        evidence.update(name=person["name"], dob=person["birth_date"])
    return conn.execute(
        "INSERT INTO portrait_retention_owners"
        " (career_id,unique_id,is_archive_tier,was_human_manager,identity_evidence,last_apply_seq)"
        " VALUES (?,?,?,?,?,?) RETURNING id",
        (
            career_id,
            unique_id,
            bool(
                person
                and (person["is_staff"] or person["media_role"])
                and person["outfit_cadence"] > 0
            ),
            bool(person and person["is_staff"] and person["staff_job"] == HUMAN_MANAGER_JOB),
            json.dumps(evidence),
            evidence.get("import_after_seq", 0),
        ),
    ).fetchone()[0]


def promote_owner(conn: sqlite3.Connection, owner: int) -> None:
    """A first observation releases holds and revisits this lifetime's full versions."""
    row = conn.execute(
        "UPDATE portrait_retention_owners SET is_archive_tier=1 WHERE id=? AND is_archive_tier=0"
        " RETURNING career_id,unique_id",
        (owner,),
    ).fetchone()
    if not row:
        return
    conn.execute(
        "UPDATE images SET legacy_hold=0 WHERE retention_owner=? AND storage_state='full'"
        " AND legacy_hold=1",
        (owner,),
    )
    after = -1
    while batch := conn.execute(
        "SELECT id,version FROM images WHERE career_id=? AND unique_id=? AND version>?"
        " AND retention_owner=? AND storage_state='full' ORDER BY version LIMIT 250",
        (*row, after, owner),
    ).fetchall():
        reconcile_retention(conn, owner, changed=[im["id"] for im in batch])
        after = batch[-1]["version"]


def _release_holds(conn: sqlite3.Connection, owner: int) -> None:
    """Release every held full version of this lifetime with fresh grace. Reads through the
    partial `retention_legacy_hold` index; a released row leaves it, so no cursor is kept."""
    while ids := [
        r[0]
        for r in conn.execute(
            "SELECT id FROM images WHERE retention_owner=? AND legacy_hold=1"
            " AND storage_state='full' ORDER BY id LIMIT 250",
            (owner,),
        )
    ]:
        conn.executemany("UPDATE images SET legacy_hold=0 WHERE id=?", [(i,) for i in ids])
        reconcile_retention(conn, owner, changed=ids)


def resolve_standard(conn: sqlite3.Connection, owner: int) -> bool:
    """Release this lifetime's unresolved legacy versions under the Standard policy.

    Returns False for an owner already in the album: confirmed membership never demotes, so
    its held versions are released to the album policy instead. Either way no hold remains."""
    if not conn.in_transaction:
        raise RuntimeError("Resolving legacy ownership requires the caller's write transaction")
    standard = (
        conn.execute(
            "UPDATE portrait_retention_owners SET identity_evidence="
            " json_set(COALESCE(identity_evidence,'{}'),'$.legacy_standard',1)"
            " WHERE id=? AND is_archive_tier=0 RETURNING id",
            (owner,),
        ).fetchone()
        is not None
    )
    _release_holds(conn, owner)
    return standard


def keep_in_album(conn: sqlite3.Connection, owner: int) -> None:
    """The user's "Keep in album" for held pre-upgrade history: a sticky promotion. Holds an
    owner promoted meanwhile still carries are released the same way, with fresh grace."""
    if not conn.in_transaction:
        raise RuntimeError("Resolving legacy ownership requires the caller's write transaction")
    promote_owner(conn, owner)
    _release_holds(conn, owner)


@dataclass(frozen=True, slots=True)
class BulkHoldOutcome:
    resolved_people: int
    album_people: int
    standard_people: int
    released_versions: int


def resolve_holds_bulk(
    conn: sqlite3.Connection, *, choice: str, career_id: int | None = None
) -> BulkHoldOutcome:
    """Resolve a career's holds (or all holds) in the caller's write transaction.

    Existing reconciliation schedules eligible versions and marks the transaction
    for a single retention service wake after commit.
    """
    if not conn.in_transaction:
        raise RuntimeError("Resolving legacy ownership requires the caller's write transaction")
    if choice not in ("album", "standard"):
        raise ValueError("Invalid legacy hold choice")
    owners = conn.execute(
        "SELECT o.id,COUNT(*) FROM images i INDEXED BY retention_legacy_hold"
        " JOIN portrait_retention_owners o ON o.id=i.retention_owner"
        " WHERE i.legacy_hold=1 AND i.storage_state='full'"
        " AND (? IS NULL OR o.career_id=?) GROUP BY i.retention_owner ORDER BY o.id",
        (career_id, career_id),
    ).fetchall()
    album_people = standard_people = released_versions = 0
    for owner, versions in owners:
        if choice == "album":
            keep_in_album(conn, owner)
            album_people += 1
        elif resolve_standard(conn, owner):
            standard_people += 1
        else:
            album_people += 1
        released_versions += versions
    return BulkHoldOutcome(len(owners), album_people, standard_people, released_versions)


def _remember_current_upload(conn: sqlite3.Connection, cid: int, uid: int, owner: int) -> None:
    """Attribute an active upload when its owner becomes a manager or its UID changes hands."""
    upload = conn.execute(
        "SELECT h.apply_seq,c.digest FROM custom_portraits c JOIN portrait_retention_owners o ON o.id=?"
        " LEFT JOIN manager_import_history h ON h.career_id=c.career_id AND h.unique_id=c.unique_id"
        " AND h.digest=c.digest AND h.applied_at=c.updated_at AND (json_extract(o.identity_evidence,"
        " '$.import_after_seq') IS NULL OR h.apply_seq>json_extract(o.identity_evidence,'$.import_after_seq'))"
        " WHERE c.career_id=? AND c.unique_id=?",
        (owner, cid, uid),
    ).fetchone()
    if upload and upload[0] is None:
        conn.execute(
            "INSERT INTO manager_import_history(career_id,unique_id,digest,png,applied_at,apply_seq)"
            " SELECT career_id,unique_id,digest,png,updated_at,? FROM custom_portraits"
            " WHERE career_id=? AND unique_id=? ON CONFLICT(career_id,unique_id,digest)"
            " DO UPDATE SET applied_at=excluded.applied_at,apply_seq=excluded.apply_seq",
            (next_upload_seq(conn, owner, upload["digest"]), cid, uid),
        )


def _close_lifetime(conn: sqlite3.Connection, old: sqlite3.Row, evidence: dict) -> dict[str, int]:
    owner, cid, uid = old["id"], old["career_id"], old["unique_id"]
    # The first sync can arrive before the upgrade's image pass reached this UID.
    previous = conn.execute(
        "UPDATE players SET active_traits_version=NULL WHERE career_id=? AND unique_id=?"
        " RETURNING at_my_club",
        (cid, uid),
    ).fetchone()
    if previous:
        evidence.setdefault("legacy_own_club", bool(previous[0]))
    conn.execute(
        "UPDATE images SET retention_owner=? WHERE career_id=? AND unique_id=? AND retention_owner IS NULL",
        (owner, cid, uid),
    )
    before = retention_snapshot(conn, owner)
    if old["was_human_manager"]:
        evidence["manager_history"] = freeze_manager_history(conn, owner)
    lock = conn.execute(
        "DELETE FROM portrait_locks WHERE career_id=? AND unique_id=? RETURNING image_id",
        (cid, uid),
    ).fetchone()
    if lock:
        evidence["locked_image"] = lock[0]
    conn.execute(
        "UPDATE images SET is_current=0,published_path=NULL,"
        " applied_at=COALESCE(applied_at,restored_at,created_at) WHERE career_id=? AND unique_id=?"
        " AND is_current=1",
        (cid, uid),
    )
    # Preserve the exact bytes of any selected upload. The new occupant cannot inherit it.
    _remember_current_upload(conn, cid, uid, owner)
    conn.execute("DELETE FROM custom_portraits WHERE career_id=? AND unique_id=?", (cid, uid))
    conn.execute("DELETE FROM manager_studio WHERE career_id=? AND unique_id=?", (cid, uid))
    conn.execute(
        "UPDATE jobs SET status='cancelled',revision=revision+1,error='portrait identity changed'"
        " WHERE career_id=? AND unique_id=? AND status IN ('queued','running')",
        (cid, uid),
    )
    # _remember_current_upload may have just recorded a new mixed-history sequence.
    evidence.pop("upload_seqs", None)
    closed = _closed_history(conn, cid, uid)
    evidence["closed_history"] = closed
    last_sequence = conn.execute(
        "UPDATE portrait_retention_owners SET current_identity=0,"
        " identity_evidence=json_patch(COALESCE(identity_evidence,'{}'),?) WHERE id=? RETURNING last_apply_seq",
        (json.dumps(evidence), owner),
    ).fetchone()[0]
    publication.mark_pending(conn)
    reconcile_retention(conn, owner, before=before)
    return {**closed, "import_after_seq": last_sequence}


def observe_owner(
    conn: sqlite3.Connection, cid: int, uid: int, fact: Observation, *, prior_dob: str | None = None
) -> None:
    """Apply a sync delta before replacing the previous roster facts."""
    old = _live(conn, cid, uid)
    # Establish ownership from the previous roster before replacing its only identity facts.
    if (
        old is None
        and prior_dob
        and fact.dob
        and prior_dob != fact.dob
        and conn.execute(
            "SELECT 1 FROM images WHERE career_id=? AND unique_id=?"
            " UNION ALL SELECT 1 FROM custom_portraits WHERE career_id=? AND unique_id=?"
            " UNION ALL SELECT 1 FROM manager_import_history WHERE career_id=? AND unique_id=? LIMIT 1",
            (cid, uid, cid, uid, cid, uid),
        ).fetchone()
    ):
        ensure_owner(conn, cid, uid)
        old = _live(conn, cid, uid)
    evidence = json.loads(old["identity_evidence"] or "{}") if old else {}
    known_dob = evidence.get("dob") or prior_dob
    split = old is not None and known_dob and fact.dob and known_dob != fact.dob
    if split:
        evidence = _close_lifetime(conn, old, evidence)
        old = None
    if not old and not split:
        evidence = vacated_limits(conn, cid, uid)
        if not (evidence or fact.archive or fact.manager):
            return
    floor = evidence.get("import_after_seq", 0)
    evidence.update(name=fact.name, dob=fact.dob or known_dob)
    if old is None:
        created = conn.execute(
            "INSERT INTO portrait_retention_owners"
            " (career_id,unique_id,is_archive_tier,was_human_manager,identity_evidence,last_apply_seq)"
            " VALUES (?,?,?,?,?,?) RETURNING id",
            (cid, uid, fact.archive, fact.manager, json.dumps(evidence), floor),
        ).fetchone()[0]
        if fact.manager:
            seed_upload_window(conn, created)
            _remember_current_upload(conn, cid, uid, created)
        return
    new_manager = fact.manager and not old["was_human_manager"]
    before = retention_snapshot(conn, old["id"]) if new_manager else ()
    if json.loads(old["identity_evidence"] or "{}") != evidence or new_manager:
        conn.execute(
            "UPDATE portrait_retention_owners SET identity_evidence=json_set(COALESCE(identity_evidence,'{}'),"
            " '$.name',?,'$.dob',?), was_human_manager=MAX(was_human_manager,?) WHERE id=?",
            (evidence["name"], evidence["dob"], fact.manager, old["id"]),
        )
    if fact.archive and not old["is_archive_tier"]:
        promote_owner(conn, old["id"])
    if new_manager:
        seed_upload_window(conn, old["id"])
        _remember_current_upload(conn, cid, uid, old["id"])
        reconcile_retention(conn, old["id"], before=before)


def observe_stored_roles(
    conn: sqlite3.Connection, career_id: int, *, only: Collection[int] | None = None
) -> None:
    """Record a stored outfit or manager qualification once, including pre-upgrade facts."""
    # Positive stored outfit cadence remains evidence with seasonal redraws disabled.
    if only is not None and not only:
        return
    where = "" if only is None else " AND p.unique_id IN (SELECT value FROM json_each(?))"
    args = () if only is None else (json.dumps(sorted(only)),)
    for person in conn.execute(
        "SELECT p.unique_id,p.name,p.birth_date,p.outfit_cadence,p.staff_job,p.is_staff"
        " FROM players p LEFT JOIN portrait_retention_owners o ON o.career_id=p.career_id"
        " AND o.unique_id=p.unique_id AND o.current_identity=1 WHERE p.career_id=?"
        " AND ((p.is_staff=1 OR p.media_role IS NOT NULL) AND p.outfit_cadence>0"
        " AND COALESCE(o.is_archive_tier,0)=0 OR p.is_staff=1 AND p.staff_job=?"
        " AND COALESCE(o.was_human_manager,0)=0)" + where,
        (career_id, HUMAN_MANAGER_JOB, *args),
    ).fetchall():
        fact = Observation(
            person["name"],
            person["birth_date"],
            person["outfit_cadence"] > 0,
            bool(person["is_staff"] and person["staff_job"] == HUMAN_MANAGER_JOB),
        )
        observe_owner(conn, career_id, person["unique_id"], fact)


def move_owner(conn: sqlite3.Connection, career_id: int, old_uid: int, new_uid: int) -> None:
    """Rekey the known person while retaining path ownership in the old folder."""
    row = conn.execute(
        "UPDATE portrait_retention_owners SET unique_id=?"
        " WHERE career_id=? AND unique_id=? AND current_identity=1 RETURNING id",
        (new_uid, career_id, old_uid),
    ).fetchone()
    if row:
        reconcile_retention(conn, row[0])
