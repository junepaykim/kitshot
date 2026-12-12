"""SQLite cutover and crash journal for the portrait cleanup worker."""

from __future__ import annotations

import hashlib
import json
import sqlite3

from kitshot.core.retention import RETENTION_GRACE_SECONDS, CleanupAction
from kitshot.persistence import publication
from kitshot.persistence.media_repairs import MEDIA_ID_REPAIRS
from kitshot.persistence.portrait_versions import seed_image_floor

# Keep this order for delete-v1 fingerprints written by earlier workers.
_DELETE_FIELDS = (
    "id,career_id,unique_id,retention_owner,version,seed,master_path,published_path,"
    "published_background,check_result,render,apply_seq,applied_at,storage_state"
)
DUE_SQL = (
    "SELECT image_id FROM portrait_cleanup WHERE scheduled_at <= ?"
    " ORDER BY scheduled_at, image_id LIMIT ?"
)
# 9999-12-30 UTC stays within SQLite's date range in every local time zone. A row parked
# there needs the user: its older look cannot be rebuilt faithfully (Storage card).
PARKED_UNTIL = 253_402_128_000
_PENDING_REPAIR = (
    " UNION ALL ".join(
        f"SELECT 1 FROM {repair.table} WHERE image_id=:image_id" for repair in MEDIA_ID_REPAIRS
    )
    + " LIMIT 1"
)


def entry(conn: sqlite3.Connection, image_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM portrait_cleanup WHERE image_id=?", (image_id,)).fetchone()


def due_images(conn: sqlite3.Connection, now: int, limit: int) -> list[int]:
    return [row[0] for row in conn.execute(DUE_SQL, (now, limit))]


def prepare(conn: sqlite3.Connection, image_id: int, token: str, manifest: dict) -> sqlite3.Row:
    return conn.execute(
        "UPDATE portrait_cleanup SET token=?,phase='preparing',manifest=?,scheduled_at=?"
        " WHERE image_id=? RETURNING *",
        (token, json.dumps(manifest), manifest["lease_until"], image_id),
    ).fetchone()


def image(conn: sqlite3.Connection, image_id: int) -> sqlite3.Row:
    row = conn.execute(
        f"SELECT {_DELETE_FIELDS},"
        " archive_path,model,prompt,negative_prompt,(SELECT key FROM careers WHERE id=i.career_id) AS key"
        " FROM images i WHERE id=? AND EXISTS (SELECT 1 FROM portrait_retention_owners o"
        " WHERE o.id=i.retention_owner AND o.career_id=i.career_id AND o.unique_id=i.unique_id)",
        (image_id,),
    ).fetchone()
    if row is None:
        raise ValueError("Cleanup requires an attributable portrait")
    return row


def fingerprint(row: sqlite3.Row, *, archive: bool = False) -> str:
    """Include the selection sequence so a pick away and back invalidates a prepare."""
    try:
        values = tuple(row) if archive else tuple(row[key] for key in _DELETE_FIELDS.split(","))
        encoded = json.dumps(values).encode()
    except TypeError as exc:
        raise ValueError("Unreadable portrait selection evidence") from exc
    return hashlib.sha256(encoded).hexdigest()


def replace_decision(
    conn: sqlite3.Connection, image_id: int, action: CleanupAction | None, now: int
) -> None:
    """The caller owns the slot and has already released any private archive artifacts."""
    if action is None:
        conn.execute("DELETE FROM portrait_cleanup WHERE image_id=?", (image_id,))
    else:
        conn.execute(
            "UPDATE portrait_cleanup SET phase='waiting',action=?,eligible_at=?,scheduled_at=?,"
            " manifest=NULL,token=NULL,last_error=NULL,attempts=0 WHERE image_id=?",
            (action, now, now + RETENTION_GRACE_SECONDS, image_id),
        )


def _repair_pending(conn: sqlite3.Connection, image_id: int) -> bool:
    return conn.execute(_PENDING_REPAIR, {"image_id": image_id}).fetchone() is not None


def busy(conn: sqlite3.Connection, row: sqlite3.Row) -> bool:
    """A running draw can still be using its reference, including companion outputs."""
    cid = row["career_id"]
    return (
        publication.pending(conn)
        or publication.worker_generation(conn, cid) is not None
        or _repair_pending(conn, row["id"])
        or conn.execute(
            "SELECT 1 FROM jobs WHERE career_id=? AND unique_id=? AND"
            " (status='running' OR (status='queued' AND reserved_portrait_version=?))"
            " UNION ALL SELECT 1 FROM image_masks WHERE image_id=? AND status='running'"
            " UNION ALL SELECT 1 FROM portrait_locks WHERE image_id=? LIMIT 1",
            (cid, row["unique_id"], row["version"], row["id"], row["id"]),
        ).fetchone()
        is not None
    )


def retry(conn: sqlite3.Connection, row: sqlite3.Row, now: int, error: Exception) -> None:
    """Only delay the generation of work that failed. A foreground edit may have won."""
    delay = min(3600, 5 * 2 ** min(10, row["attempts"]))
    conn.execute(
        "UPDATE portrait_cleanup SET scheduled_at=?,attempts=attempts+1,last_error=?"
        " WHERE image_id=? AND phase=? AND token IS ? AND action=? AND eligible_at=?"
        " AND scheduled_at=?",
        (
            now + delay,
            f"{type(error).__name__}: {error}"[:500],
            row["image_id"],
            row["phase"],
            row["token"],
            row["action"],
            row["eligible_at"],
            row["scheduled_at"],
        ),
    )


def _archive_metadata(row: sqlite3.Row, metadata: dict) -> tuple[str, str]:
    from kitshot.persistence import image_checks

    check = json.loads(row["check_result"])
    selected = check.get("selected", check.get("chosen"))
    if isinstance(selected, dict):
        record = image_checks.candidate(check, selected.get("attempt"), selected.get("index"))
        if record:
            # For a hand pick, the original overall result describes the automatic winner.
            check["result"] = {
                k: v
                for k, v in record.items()
                if k not in {"path", "materialized_pick", "encoding", "attempt", "index", "seed"}
            }
    check.pop("candidates", None)
    check.pop("auto", None)
    for key in ("chosen", "selected"):
        if isinstance(check.get(key), dict):
            for obsolete in ("path", "master", "materialized_pick", "encoding"):
                check[key].pop(obsolete, None)
    render = json.loads(row["render"] or "{}")
    if isinstance(render.get("reference"), dict):
        render["reference"].pop("crop", None)
    # A legacy studio selection can be reconstructed even without a publication
    # recipe. Retain the identity of the PNG that supplied its representative.
    if not render.get("selected_appearance"):
        render["selected_appearance"] = {
            "selection_revision": row["apply_seq"],
            "master_path": row["master_path"],
            "seed": row["seed"],
            "background": row["published_background"] if row["published_path"] else None,
        }
    elif isinstance(render["selected_appearance"], dict):
        # The verified WebP contains the matte. Retain the recipe's source and mask digests.
        render["selected_appearance"].pop("mask_path", None)
    render["archive"] = metadata
    return json.dumps(check), json.dumps(render)


def detach(conn: sqlite3.Connection, row: sqlite3.Row, manifest: dict, now: int) -> None:
    from kitshot.persistence import masks
    from kitshot.persistence.image_store import mark_pictures_changed

    seed_image_floor(
        conn,
        row["career_id"],
        row["unique_id"],
        row["version"],
        row["master_path"],
        row["published_path"],
    )
    conn.execute("DELETE FROM image_masks WHERE image_id=?", (row["id"],))
    # The durable floor now owns this number. A terminal job cannot resume its
    # encoder; a subsequent retry must reserve a fresh output namespace.
    conn.execute(
        "UPDATE jobs SET reserved_portrait_version=NULL WHERE career_id=? AND unique_id=?"
        " AND reserved_portrait_version=? AND status IN ('done','failed','cancelled')",
        (row["career_id"], row["unique_id"], row["version"]),
    )
    # pack_plan uses the retained (career_id, unique_id, id) to withdraw a numeric PNG.
    if manifest["protocol"] == "archive-v1":
        check, render = _archive_metadata(row, manifest.pop("verified"))
        conn.execute(
            "UPDATE images SET is_current=0,master_path=NULL,storage_state='archived',archive_path=?,"
            " published_path=NULL,check_result=?,render=?,flagged_at=NULL,held=NULL WHERE id=?",
            (manifest["archive_path"], check, render, row["id"]),
        )
        retained = {
            path
            for path in manifest["paths"]
            if path.startswith("masks/") and masks.is_referenced(conn, path)
        }
        manifest["paths"] = [p for p in manifest["paths"] if p not in retained]
        manifest["remaining"] = [r for r in manifest["remaining"] if r["path"] not in retained]
    else:
        conn.execute(
            "UPDATE images SET is_current=0,master_path=NULL,storage_state='purged',"
            " published_path=NULL,check_result=NULL,render=NULL,flagged_at=NULL,held=NULL,"
            " prompt='',negative_prompt='',model='' WHERE id=?",
            (row["id"],),
        )
    conn.execute(
        "UPDATE portrait_cleanup SET phase='sweeping',scheduled_at=?,manifest=?,last_error=NULL"
        " WHERE image_id=?",
        (now, json.dumps(manifest), row["id"]),
    )
    mark_pictures_changed(conn, row["career_id"])


def _count(value: object) -> int:
    """A journal written by an earlier worker has no byte tally: count nothing for it."""
    return value if type(value) is int and value > 0 else 0


def checkpoint_sweep(conn: sqlite3.Connection, job: sqlite3.Row, manifest: dict) -> bool:
    """Acknowledge this token's paths. Count a finished version exactly once."""
    key = (job["image_id"], job["token"])
    if manifest["remaining"]:
        return bool(
            conn.execute(
                "UPDATE portrait_cleanup SET manifest=? WHERE image_id=? AND token=? AND phase='sweeping'",
                (json.dumps(manifest), *key),
            ).rowcount
        )
    if conn.execute(
        "DELETE FROM portrait_cleanup WHERE image_id=? AND token=? AND phase='sweeping'", key
    ).rowcount:
        archived = job["action"] == "archive_version"
        conn.execute(
            "UPDATE portrait_cleanup_totals SET deleted_versions=deleted_versions+?,"
            " archived_versions=archived_versions+?,freed_bytes=freed_bytes+?,"
            " archive_bytes=archive_bytes+? WHERE singleton=1",
            (
                0 if archived else 1,
                1 if archived else 0,
                _count(manifest.get("freed_bytes")),
                _count(manifest.get("archive_bytes")) if archived else 0,
            ),
        )
        coalesce_owner(conn, manifest["owner"])
    return False


def coalesce_owner(conn: sqlite3.Connection, owner: int) -> None:
    """Keep the newest allocated ID for the slot and every independently referenced row."""
    key = conn.execute(
        "SELECT career_id,unique_id FROM portrait_retention_owners WHERE id=?", (owner,)
    ).fetchone()
    if key is None:
        return
    # Most owners have no tombstones. Keep this probe bounded even on a busy redraw.
    obsolete = conn.execute(
        "SELECT id,version FROM images WHERE career_id=? AND unique_id=? AND storage_state='purged'"
        " AND id<(SELECT MAX(id) FROM images WHERE career_id=? AND unique_id=?)",
        (*key, *key),
    ).fetchall()
    if (
        not obsolete
        or publication.pending(conn)
        or publication.worker_generation(conn, key[0]) is not None
    ):
        return
    for image_id, version in obsolete:
        if _repair_pending(conn, image_id):
            continue
        conn.execute(
            "DELETE FROM images WHERE id=? AND storage_state='purged'"
            " AND NOT EXISTS (SELECT 1 FROM portrait_cleanup WHERE image_id=images.id)"
            " AND NOT EXISTS (SELECT 1 FROM portrait_locks WHERE image_id=images.id)"
            " AND NOT EXISTS (SELECT 1 FROM image_masks WHERE image_id=images.id)"
            " AND NOT EXISTS (SELECT 1 FROM jobs WHERE career_id=? AND unique_id=?"
            " AND reserved_portrait_version=?)",
            (image_id, *key, version),
        )
