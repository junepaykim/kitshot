"""Per-career review acknowledgements on current and pre-table databases."""

import sqlite3

from kitshot.persistence import db, review_seen


def test_review_seen_creates_only_on_first_acknowledgement_and_writes_only_deltas(
    conn: sqlite3.Connection,
) -> None:
    conn.executemany(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(?,?,'Career','test','0','0')",
        [(1, "one"), (2, "two")],
    )
    statements = []
    conn.set_trace_callback(statements.append)
    try:
        assert review_seen.seen_keys(conn, 1) == set()
        with db.transaction(conn):
            review_seen.mark_seen(conn, 1, [])
        assert not any("CREATE TABLE" in sql for sql in statements)
        with db.transaction(conn):
            review_seen.mark_seen(conn, 1, ["job:1", "flag:3:first", "job:1"])
            review_seen.mark_seen(conn, 2, ["job:9"])
        statements.clear()
        changes = conn.total_changes
        with db.transaction(conn):
            review_seen.mark_seen(conn, 1, ["flag:3:first", "job:1"])
        assert conn.total_changes == changes
        assert not any(
            sql.startswith(("CREATE", "DELETE", "INSERT", "UPDATE")) for sql in statements
        )
        with db.transaction(conn):
            review_seen.mark_seen(conn, 1, ["flag:3:again", "job:1"])
        assert conn.total_changes == changes + 2
        assert review_seen.seen_keys(conn, 1) == {"job:1", "flag:3:again"}
        with db.transaction(conn):
            review_seen.mark_seen(conn, 1, [])
        assert review_seen.seen_keys(conn, 1) == set()
        assert review_seen.seen_keys(conn, 2) == {"job:9"}
    finally:
        conn.set_trace_callback(None)
