"""Resumable migration of schema-31 portrait history, entirely from the database."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection

from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.persistence.portrait_versions import seed_image_floor
from kitshot.persistence.retention import (
    LEGACY_APPLIED_AT_SQL,
    reconcile_retention,
    seed_upload_window,
)
from kitshot.persistence.retention_owners import ensure_owner, observe_stored_roles, promote_owner
from kitshot.persistence.transactions import transaction


def remember_legacy_roster(
    conn: sqlite3.Connection, career_id: int, changed: Collection[int]
) -> None:
    """Keep evidence that this sync would replace before the migration can read it."""
    stage = conn.execute(
        "SELECT pass,json_extract(upper_bounds,'$.players'),json_extract(upper_bounds,'$.images'),"
        " COALESCE(json_extract(cursor_key,'$.after'),0) FROM portrait_retention_backfill"
        " WHERE singleton=1 AND pass IN ('owners','versions')"
    ).fetchone()
    if stage is None:
        return
    phase, player_max, image_max, cursor = stage
    if phase == "owners" and player_max:
        observe_stored_roles(conn, career_id, only=changed)
    after = cursor if phase == "versions" else 0
    if image_max <= after:
        return
    # The image pass may not yet have assigned an owner. Capture only affected lifetimes
    # with an unread legacy image, before transfers or a different managed club change the roster.
    people = conn.execute(
        "SELECT u.value,COALESCE(p.at_my_club,0) FROM json_each(?) u"
        " LEFT JOIN players p ON p.career_id=? AND p.unique_id=u.value"
        " LEFT JOIN portrait_retention_owners o ON o.career_id=? AND o.unique_id=u.value"
        " AND o.current_identity=1 WHERE json_type(o.identity_evidence,'$.legacy_own_club') IS NULL"
        " AND EXISTS (SELECT 1 FROM images i WHERE i.career_id=? AND i.unique_id=u.value"
        " AND i.id>? AND i.id<=? AND (i.retention_owner IS NULL OR i.retention_owner=o.id))",
        (json.dumps(sorted(changed)), career_id, career_id, career_id, after, image_max),
    ).fetchall()
    for uid, own_club in people:
        owner = ensure_owner(conn, career_id, uid)
        conn.execute(
            "UPDATE portrait_retention_owners SET identity_evidence=json_set("
            " COALESCE(identity_evidence,'{}'),'$.legacy_own_club',?) WHERE id=?",
            (own_club, owner),
        )


def _owners(conn: sqlite3.Connection, cursor: dict, bounds: dict, limit: int) -> tuple[str, dict]:
    after = cursor.get("after", 0)
    if cursor.get("custom"):
        rows = conn.execute(
            "SELECT rowid,career_id,unique_id FROM custom_portraits WHERE rowid>? AND rowid<=?"
            " ORDER BY rowid LIMIT ?",
            (after, bounds.get("custom", 0), limit),
        ).fetchall()
        for r in rows:
            ensure_owner(conn, r["career_id"], r["unique_id"])
        if len(rows) < limit:
            return "owners", {"imports": True}
        return "owners", {"custom": True, "after": rows[-1]["rowid"]}
    if cursor.get("imports"):
        rows = conn.execute(
            "SELECT rowid,career_id,unique_id FROM manager_import_history"
            " WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?",
            (after, bounds["imports"], limit),
        ).fetchall()
        for r in rows:
            owner = ensure_owner(conn, r["career_id"], r["unique_id"])
            conn.execute(
                "UPDATE portrait_retention_owners SET was_human_manager=1 WHERE id=?"
                " AND was_human_manager=0 AND json_extract(identity_evidence,'$.import_after_seq') IS NULL",
                (owner,),
            )
        if len(rows) < limit:
            return "versions", {}
        return "owners", {"imports": True, "after": rows[-1]["rowid"]}
    rows = conn.execute(
        "SELECT rowid,career_id,unique_id,is_staff,staff_job,media_role,outfit_cadence"
        " FROM players WHERE rowid>? AND rowid<=? ORDER BY rowid LIMIT ?",
        (after, bounds["players"], limit),
    ).fetchall()
    for r in rows:
        manager = r["is_staff"] and r["staff_job"] == HUMAN_MANAGER_JOB
        archive = (r["is_staff"] or r["media_role"]) and r["outfit_cadence"] > 0
        if not (manager or archive):
            continue
        key = (r["career_id"], r["unique_id"])
        owner = ensure_owner(conn, *key)
        if archive:
            promote_owner(conn, owner)
        if manager:
            conn.execute(
                "UPDATE portrait_retention_owners SET was_human_manager=1 WHERE id=?", (owner,)
            )
            # Active imports in schema 31 lived only in custom_portraits. Give them a place
            # on the same timeline as the generated selections and all previously used imports.
            conn.execute(
                "INSERT OR IGNORE INTO manager_import_history(career_id,unique_id,digest,png,applied_at)"
                " SELECT career_id,unique_id,digest,png,updated_at FROM custom_portraits"
                " WHERE career_id=? AND unique_id=?",
                key,
            )
    if len(rows) < limit:
        return "owners", {"custom": True}
    return "owners", {"after": rows[-1]["rowid"]}


def _versions(conn: sqlite3.Connection, cursor: dict, bounds: dict, limit: int) -> tuple[str, dict]:
    rows = conn.execute(
        "SELECT i.id,i.career_id,i.unique_id,i.version,i.master_path,i.published_path,"
        " i.retention_owner,i.apply_seq,p.at_my_club,"
        " CASE WHEN json_valid(i.render) THEN json_extract(i.render,'$.my_club') END AS own,"
        " CASE WHEN json_valid(i.render) THEN json_type(i.render,'$.season_outfit') END AS seasonal,"
        f" {LEGACY_APPLIED_AT_SQL} AS selected FROM images i"
        " LEFT JOIN players p ON p.career_id=i.career_id AND p.unique_id=i.unique_id"
        " WHERE i.id>? AND i.id<=? ORDER BY i.id LIMIT ?",
        (cursor.get("after", 0), bounds["images"], limit),
    ).fetchall()
    for r in rows:
        seed_image_floor(
            conn,
            r["career_id"],
            r["unique_id"],
            r["version"],
            r["master_path"],
            r["published_path"],
        )
        owner = r["retention_owner"] or ensure_owner(conn, r["career_id"], r["unique_id"])
        conn.execute(
            "UPDATE images SET retention_owner=? WHERE id=? AND retention_owner IS NULL",
            (owner, r["id"]),
        )
        if r["seasonal"] == "true":
            # A completed seasonal outfit job came from the role's verified rotation cadence.
            promote_owner(conn, owner)
        elif r["apply_seq"] is None and r["selected"] is not None:
            conn.execute(
                "UPDATE images SET legacy_hold=1 WHERE id=? AND EXISTS"
                " (SELECT 1 FROM portrait_retention_owners WHERE id=? AND is_archive_tier=0"
                " AND json_extract(identity_evidence,'$.legacy_standard') IS NOT 1"
                " AND COALESCE(?,json_extract(identity_evidence,'$.legacy_own_club'),"
                " CASE WHEN current_identity=1 THEN ? END))",
                (r["id"], owner, r["own"], r["at_my_club"]),
            )
    if len(rows) == limit:
        return "versions", {"after": rows[-1]["id"]}
    # The owner IDs and the history rows for legacy active uploads were allocated during
    # the preceding passes. Capture these derived bounds once before starting their pass.
    owner_max, import_max = conn.execute(
        "SELECT COALESCE((SELECT MAX(id) FROM portrait_retention_owners),0),"
        " COALESCE((SELECT MAX(rowid) FROM manager_import_history),0)"
    ).fetchone()
    return "classify", {"owner_max": owner_max, "import_max": import_max, "owner": 0}


def _sequences(
    conn: sqlite3.Connection, owner: sqlite3.Row, cursor: dict, image_max: int, limit: int
) -> int:
    # Walk newest to oldest and give them -1, -2, ... . The keyset and the next
    # sequence travel together so live selections may take positive numbers between batches.
    key = cursor.get("event")
    where = " AND (at,kind,source_key)<(?,?,?)" if key else ""
    rows = conn.execute(
        "SELECT * FROM ("
        f" SELECT {LEGACY_APPLIED_AT_SQL} AS at,0 AS kind,printf('%020d',i.id) AS source_key,i.id AS pk"
        " FROM images i WHERE i.career_id=? AND i.unique_id=? AND i.retention_owner=?"
        " AND i.id<=? AND i.apply_seq IS NULL"
        " UNION ALL SELECT h.applied_at,1,h.digest,h.rowid FROM manager_import_history h"
        " WHERE h.career_id=? AND h.unique_id=? AND h.rowid<=? AND h.apply_seq IS NULL"
        " AND ? UNION ALL SELECT applied_at,1,digest,NULL FROM closed_manager_imports"
        " WHERE retention_owner=? AND apply_seq IS NULL) WHERE at IS NOT NULL"
        + where
        + " ORDER BY at DESC,kind DESC,source_key DESC LIMIT ?",
        (
            owner["career_id"],
            owner["unique_id"],
            owner["id"],
            image_max,
            owner["career_id"],
            owner["unique_id"],
            cursor["import_max"],
            owner["import_after"] is None,
            owner["id"],
            *(key or ()),
            limit,
        ),
    ).fetchall()
    seq = cursor.get("seq", 0)
    for r in rows:
        seq -= 1
        if r["pk"] is None:
            # A later occupant reused these bytes before this legacy event was seeded.
            conn.execute(
                "UPDATE closed_manager_imports SET apply_seq=?"
                " WHERE retention_owner=? AND digest=? AND apply_seq IS NULL",
                (seq, owner["id"], r["source_key"]),
            )
        elif r["kind"]:
            conn.execute(
                "UPDATE manager_import_history SET apply_seq=? WHERE rowid=? AND apply_seq IS NULL",
                (seq, r["pk"]),
            )
        else:
            # Publication can capture a legacy selection while its sequence is still NULL.
            conn.execute(
                "UPDATE images SET apply_seq=?,render=CASE WHEN json_valid(render) AND"
                " json_type(render,'$.selected_appearance.selection_revision')='null'"
                " THEN json_set(render,'$.selected_appearance.selection_revision',?) ELSE render END"
                " WHERE id=? AND apply_seq IS NULL",
                (seq, seq, r["pk"]),
            )
    if rows:
        cursor.update(seq=seq, event=list(rows[-1][:3]))
    return len(rows)


def _classify(conn: sqlite3.Connection, cursor: dict, bounds: dict, limit: int) -> tuple[str, dict]:
    remaining = limit
    while remaining > 0:
        stage = cursor.get("stage")
        op = "=" if stage else ">"
        owner = conn.execute(
            "SELECT id,career_id,unique_id,was_human_manager,current_identity,"
            " json_extract(identity_evidence,'$.import_after_seq') AS import_after"
            f" FROM portrait_retention_owners WHERE id{op}? AND id<=? ORDER BY id LIMIT 1",
            (cursor["owner"], cursor["owner_max"]),
        ).fetchone()
        if not owner:
            return "done", {}
        cursor["owner"] = owner["id"]
        if stage != "images":
            cursor["stage"] = "sequences"
            n = _sequences(conn, owner, cursor, bounds["images"], remaining)
            if n == remaining:
                return "classify", cursor
            remaining -= n
            if owner["was_human_manager"] and owner["current_identity"]:
                seed_upload_window(conn, owner["id"])
            cursor["stage"] = "images"
        rows = conn.execute(
            "SELECT id,version FROM images WHERE career_id=? AND unique_id=?"
            " AND retention_owner=? AND storage_state='full' AND id<=? AND version>?"
            " ORDER BY version LIMIT ?",
            (
                owner["career_id"],
                owner["unique_id"],
                owner["id"],
                bounds["images"],
                cursor.get("version", -1),
                remaining,
            ),
        ).fetchall()
        if rows:
            reconcile_retention(conn, owner["id"], changed=[r["id"] for r in rows])
        if len(rows) == remaining:
            cursor["version"] = rows[-1]["version"]
            break
        remaining -= max(1, len(rows))
        for key in ("stage", "seq", "event", "version"):
            cursor.pop(key, None)
    return "classify", cursor


def backfill_batch(conn: sqlite3.Connection, *, batch_size: int = 250) -> bool:
    """Commit a bounded keyset batch. Completed migrations need only a read of the singleton."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if (
        conn.execute("SELECT pass FROM portrait_retention_backfill WHERE singleton=1").fetchone()[0]
        == "done"
    ):
        return False
    with transaction(conn):
        stage, cursor_key, upper_bounds = conn.execute(
            "SELECT pass,cursor_key,upper_bounds FROM portrait_retention_backfill WHERE singleton=1"
        ).fetchone()
        if stage == "done":  # Another connection finished while we were acquiring the lock.
            return False
        bounds = json.loads(upper_bounds)
        if any(bounds.values()):
            step = {"owners": _owners, "versions": _versions, "classify": _classify}[stage]
            stage, cursor = step(conn, json.loads(cursor_key or "{}"), bounds, batch_size)
        else:
            stage, cursor = "done", {}
        conn.execute(
            "UPDATE portrait_retention_backfill SET pass=?,cursor_key=? WHERE singleton=1",
            (stage, json.dumps(cursor) if cursor else None),
        )
        return True


def run_backfill(conn: sqlite3.Connection) -> None:
    while backfill_batch(conn):
        pass
