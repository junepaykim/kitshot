"""Keep a portrait change and its retention decisions in the same write transaction."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.persistence.retention import reconcile_retention, retention_snapshot, stamp_image
from kitshot.persistence.retention_owners import ensure_owner


@dataclass
class PortraitMutation:
    conn: sqlite3.Connection
    owner: int | None
    changed: set[int] = field(default_factory=set)

    def include(self, image_id: int) -> None:
        """An explicitly changed version can be outside both protected sets."""
        assert self.owner is not None
        self.conn.execute(
            "UPDATE images SET retention_owner=? WHERE id=? AND retention_owner IS NULL"
            " AND (career_id,unique_id) IN (SELECT career_id,unique_id FROM"
            " portrait_retention_owners WHERE id=? AND current_identity=1)",
            (self.owner, image_id, self.owner),
        )
        self.changed.add(image_id)

    def applied(self, image_id: int, applied_at: str | None = None) -> None:
        assert self.owner is not None
        stamp_image(self.conn, self.owner, image_id, applied_at=applied_at)
        self.changed.add(image_id)


@contextmanager
def portrait_mutation(
    conn: sqlite3.Connection, career_id: int, uid: int, *, creating_image: bool = False
) -> Iterator[PortraitMutation]:
    """Snapshot bounded protection before an edit and reconcile only its final state."""
    if not conn.in_transaction:
        raise RuntimeError("Portrait mutations require the caller's write transaction")
    row = conn.execute(
        "SELECT id FROM portrait_retention_owners WHERE career_id=? AND unique_id=?"
        " AND current_identity=1",
        (career_id, uid),
    ).fetchone()
    owner = row[0] if row else None
    if owner is None and (
        creating_image
        or conn.execute(
            "SELECT 1 FROM images WHERE career_id=? AND unique_id=? AND retention_owner IS NULL"
            " UNION ALL SELECT 1 FROM players WHERE career_id=? AND unique_id=?"
            " AND is_staff=1 AND staff_job=? LIMIT 1",
            (career_id, uid, career_id, uid, HUMAN_MANAGER_JOB),
        ).fetchone()
    ):
        owner = ensure_owner(conn, career_id, uid)
    before = retention_snapshot(conn, owner) if owner is not None else ()
    mutation = PortraitMutation(conn, owner)
    yield mutation
    if owner is not None:
        reconcile_retention(conn, owner, before=before, changed=mutation.changed)
