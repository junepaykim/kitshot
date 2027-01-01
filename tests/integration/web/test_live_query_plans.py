"""Live query costs and the event contract on disposable, multi-career databases."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

from factories import WOMENS, player, snapshot, staff_member
from support.web import client_for

from kitshot.persistence import club_queries, db, publication, review_seen
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.web import live, settings_view
from kitshot.web.context import AppContext
from kitshot.web.dependencies import AppDependencies

CAREER = """INSERT INTO careers(id, key, display_name, fingerprint, created_at, updated_at)
            VALUES (?, ?, 'Team', '[]', 'today', 'today')"""
PERSON = """INSERT INTO players(career_id, unique_id, name, ca, is_newgen, in_scope,
            at_my_club, in_my_league, in_continental, academy, age, is_staff, staff_job)
            VALUES (?, ?, ?, 110, 0, 1, ?, 0, 0, 0, 35, ?, ?)"""
IMAGE = """INSERT INTO images(career_id, unique_id, version, reason, group_name, model,
           prompt, negative_prompt, seed, is_current, created_at)
           VALUES (?, ?, ?, 'initial', 'a', 'model', '', '', 123, ?, 'today')"""


def _states(conn: sqlite3.Connection) -> Iterator[str]:
    yield "empty"
    conn.execute(CAREER, (1, "one"))
    yield "no manager"
    conn.executemany(
        PERSON, [(1, 8, "Al", 0, 1, "manager (you)"), (1, 7, "Zo", 1, 1, "manager (you)")]
    )
    yield "two managers"
    conn.execute("INSERT INTO settings VALUES ('style.model', ?, 'today')", ('"realvis"',))
    yield "inherited model"
    conn.execute("INSERT INTO settings VALUES ('style.staff_model', ?, 'today')", ('"animagine"',))
    yield "staff model"
    conn.executemany(IMAGE, [(1, 7, 3, 0), (1, 7, 1, 1), (1, 7, 2, 0), (1, 8, 1, 1)])
    conn.execute("""UPDATE images SET master_path='masters/held.png', held='studio',
                    check_result='{"passed":true}' WHERE id=3""")
    yield "two current and one held"
    conn.execute("UPDATE images SET is_current=0 WHERE id=2")
    conn.execute("UPDATE images SET is_current=1, held=NULL, applied_at='approved' WHERE id=3")
    yield "approved"
    publication.mark_pending(conn)
    yield "pending"
    conn.execute("UPDATE images SET published_path='pack/7.png' WHERE id=3")
    publication.finish(conn)
    yield "published"
    conn.execute("UPDATE images SET is_current=0 WHERE id=3")
    conn.execute("UPDATE images SET is_current=1, applied_at='restored' WHERE id=2")
    yield "restored"
    conn.execute("UPDATE images SET flagged_at='today' WHERE id=2")
    yield "review flag"
    review_seen.mark_seen(conn, 1, ["flag:2:today"])
    yield "review seen"
    # A legacy purged row that still has is_current=1 must leave both current aggregates.
    conn.execute("UPDATE images SET storage_state='purged' WHERE id=4")
    yield "purged current"
    conn.execute("INSERT INTO portrait_locks VALUES (1,7,2,'today')")
    yield "locked"
    conn.execute("""INSERT INTO custom_portraits(career_id, unique_id, digest, updated_at, published, png)
                    VALUES (1,7,'portrait','today',0,X'01')""")
    yield "custom"
    conn.execute(CAREER, (2, "two"))
    conn.execute(PERSON, (2, 7, "Another", 0, 1, "manager (you)"))
    conn.execute(IMAGE, (2, 7, 1, 1))
    yield "other career, same uid"


# Revisions captured by running the schema-36 snapshot against _states before this migration.
# Columns: status, pictures and manager revisions.
EXPECTED = {
    "empty": ("a005fe328cd6b318", "9c7f3319256108a3", "2be88ca4242c76e8"),
    "no manager": ("79d356a51294f48a", "0e3880031e8d912a", "61d2c6da968bb178"),
    "two managers": ("79d356a51294f48a", "0e3880031e8d912a", "6f0e48abee5bfcd4"),
    "inherited model": ("79d356a51294f48a", "0e3880031e8d912a", "47c5140a2fd8b41a"),
    "staff model": ("79d356a51294f48a", "0e3880031e8d912a", "9f5b9ec32d87706b"),
    "two current and one held": ("96f5112caa0ca061", "892d1154d5a1ab49", "2b1b6df9f39e532b"),
    "approved": ("52d0bd70386f7eab", "5c8d558b4ba920d6", "a6cf2aa0f538831e"),
    "pending": ("52d0bd70386f7eab", "5c8d558b4ba920d6", "e651c73b1a296832"),
    "published": ("52d0bd70386f7eab", "5c8d558b4ba920d6", "ec0806d7458a7e84"),
    "restored": ("96f5112caa0ca061", "892d1154d5a1ab49", "41d9ccdaac1bae94"),
    "review flag": ("11dc6eacd5ff122b", "892d1154d5a1ab49", "41d9ccdaac1bae94"),
    "review seen": ("96f5112caa0ca061", "892d1154d5a1ab49", "41d9ccdaac1bae94"),
    "purged current": ("8e0f64d9e2c18132", "85955138a61208ff", "c197daaddf69e72f"),
    "locked": ("8e0f64d9e2c18132", "85955138a61208ff", "bd9d6c0fa897c80a"),
    "custom": ("8e0f64d9e2c18132", "85955138a61208ff", "c3011bc3f3540217"),
    "other career, same uid": ("3b05d0eb9aaededa", "00dbef2af29fe08f", "d423c937c213b742"),
}


def _dashboard_revision(conn, side, schema_36_revision, *, pending=False):
    """Rebuild this fixture's hash from facts, independently of the live queries and triggers."""
    career = conn.execute("SELECT MAX(id) FROM careers").fetchone()[0]
    images = list(conn.execute("SELECT id,is_current,storage_state FROM images ORDER BY id"))
    current = [uid for uid, active, storage in images if active and storage != "purged"]
    pictures = [max(current, default=None), len(current), float(sum(current))]
    if career is not None:
        pictures.append(0)  # No manual picture-revision bumps in _states.
    # No jobs, sync runs or settings-history entries. Direct settings edits test inheritance.
    db_fields = [images[-1][0] if images else None, None, 0, None, None, None, 0]
    payload = {
        "extra": None,
        "career": career,
        "pictures": pictures,
        "db": db_fields,
        "worker": None,
        "sync": "None",
        "download": "None",
        "side": side,
    }

    def digest():
        return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    assert digest() == schema_36_revision
    db_fields.append(pending)  # Only the pending fixture has an unpublished change.
    if career is not None:
        # Each present player and each global photo was inserted once; no batches or removals.
        # These are expected generations from the fixture, never read from dashboard_revisions.
        roster = conn.execute(
            "SELECT COUNT(*) FROM players WHERE career_id=?", (career,)
        ).fetchone()[0]
        photos = conn.execute("SELECT COUNT(*) FROM photos").fetchone()[0]
        db_fields.extend((roster, photos, None))  # No worker generation is due.
    return digest()


def test_complete_snapshots_match_schema_36(conn: sqlite3.Connection, tmp_path: Path) -> None:
    ctx = AppContext(tmp_path / "unused.db")
    for state in _states(conn):
        status, pictures, manager = EXPECTED[state]
        selection = {"empty": "f9c14efb6bfa8d0e", "other career, same uid": "eea899d346c3781c"}.get(
            state, "d93b8d361b2b758c"
        )
        side = {
            "state": None,
            "reason": None,
            "paused": False,
            "fault": False,
            "queued": 0,
            "review": int(state == "review flag"),
            "sync_warn": False,
        }
        expected = {
            "status": {
                "rev": _dashboard_revision(conn, side, status, pending=state == "pending"),
                "selection_rev": selection,
                **side,
            },
            "log": {"rev": "058f6391a889eb04"},
            "pictures": {"rev": pictures},
            "manager": {"rev": manager},
        }
        assert live.snapshot(ctx, conn) == expected, state

    # A global photo insert invalidates the active dashboard without changing any legacy field.
    previous = expected["status"]["rev"]
    conn.execute("INSERT INTO photos(unique_id,game) VALUES (7,1)")
    expected["status"]["rev"] = _dashboard_revision(conn, side, status)
    assert expected["status"]["rev"] != previous
    assert live.snapshot(ctx, conn) == expected


def _work(conn: sqlite3.Connection, sql: str) -> int:
    steps = 0

    def progress() -> int:
        nonlocal steps
        steps += 1
        return 0

    conn.set_progress_handler(progress, 1)
    try:
        list(conn.execute(sql))
    finally:
        conn.set_progress_handler(None, 0)
    return steps


def _measure(conn: sqlite3.Connection, path: Path) -> dict[str, int]:
    trace = []
    ctx = AppContext(path)
    settings = load_settings()
    conn.set_trace_callback(trace.append)
    try:
        live.snapshot(ctx, conn)
        # No career means no manager query inside snapshot; check its populated plan explicitly.
        live.manager_revision(conn, 1)
        club_queries.revision_rows(conn, 1, hide_abilities=settings.display.hide_abilities)
        club_queries.revision_rows(
            conn, 1, hide_abilities=settings.display.hide_abilities, background="gunzo"
        )
        club_queries.human_managers(conn, 1, path.parent)
        club_queries.human_managers(conn, 1, path.parent, uid=7)
        settings_view._counts(conn, settings, 1, "staff")
    finally:
        conn.set_trace_callback(None)
    assert all(q.lstrip().upper().startswith("SELECT") for q in trace)
    manager = next(q for q in trace if "SELECT p.unique_id, p.name, c.name" in q)
    cards = [q for q in trace if "SELECT p.career_id, p.unique_id, p.name" in q]
    staff = next(q for q in trace if "SELECT age, 'a' AS grp" in q)
    images = next(q for q in trace if "TOTAL(id)" in q)
    club, gunzo = [q for q in trace if "FROM players p INDEXED BY players_my_club" in q]
    queries = {
        "club revision": club,
        "gunzo club revision": gunzo,
        "revision": manager,
        "list": cards[0],
        "uid": cards[1],
        "ages": staff,
        "images": images,
    }
    for key, query in queries.items():
        plan = [row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + query)]
        index = {
            "images": "images_visible_current",
            "club revision": "players_my_club",
            "gunzo club revision": "players_my_club",
        }.get(key, "players_present_staff")
        assert any(index in detail for detail in plan), (key, plan)
        if key == "gunzo club revision":
            assert any("SEARCH m USING" in detail for detail in plan), plan
    # SQLite may open the images table and defer the seek. It must never fetch its payload.
    table_root = conn.execute("SELECT rootpage FROM sqlite_schema WHERE name='images'").fetchone()[
        0
    ]
    opcodes = list(conn.execute("EXPLAIN " + images))
    table_cursors = {op[2] for op in opcodes if op[1] == "OpenRead" and op[3] == table_root}
    assert not any(op[1] in {"Column", "Rowid"} and op[2] in table_cursors for op in opcodes)
    return {key: _work(conn, query) for key, query in queries.items()}


def test_queries_stay_bounded_after_population_and_reopen(config_file: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    staff = [staff_member(7, human=True), staff_member(8)]
    players = [player(uid, club_id=WOMENS) for uid in range(10000, 16000)]

    def sync(conn, roster):
        run_sync(conn, snapshot(roster, staff=staff), settings, save_file="career.fm")

    with closing(db.connect(path)) as conn:
        _measure(conn, path)
        sync(conn, [])
        conn.execute(IMAGE, (1, 7, 1, 1))
        small = _measure(conn, path)
        sync(conn, players)
        with db.transaction(conn):
            conn.executemany(IMAGE, ((1, p.unique_id, 1, 0) for p in players))
        large = _measure(conn, path)
        assert all(large[key] <= steps + 40 for key, steps in small.items()), (small, large)

    with closing(db.connect(path)) as reopened:
        # Existing databases may already have table statistics from another program.
        reopened.execute("ANALYZE players")
        sync(reopened, players)
        after = _measure(reopened, path)
        # Statistics can change the join bytecode. A scan of the 6,000 players exceeds
        # this budget even at one instruction per row.
        assert all(after[key] <= 2 * steps for key, steps in small.items()), (small, after)


def test_dashboard_and_sse_use_bounded_snapshot(config_file, monkeypatch):
    path = load_settings(defaults_path=config_file).paths.db_path
    with closing(db.connect(path)) as conn:
        conn.execute(CAREER, (1, "one"))
        conn.execute(PERSON, (1, 7, "Manager", 1, 1, "manager (you)"))
    trace = []
    connect = AppDependencies.connect

    def traced(deps):
        conn = connect(deps)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(AppDependencies, "connect", traced)
    monkeypatch.setattr(live, "STREAM_SECONDS", 0.2)
    monkeypatch.setattr(live, "TICK_SECONDS", 0.02)
    with client_for(config_file, path, token_path=None) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert any("images_visible_current" in query for query in trace)
        assert not any("players_present_staff" in query for query in trace)
        trace.clear()
        response = client.get("/events")
        assert response.headers["content-type"].startswith("text/event-stream")
        events = {}
        for block in response.text.split("\n\n"):
            if block.startswith("event: "):
                topic, data = block.splitlines()
                events[topic] = json.loads(data.removeprefix("data: "))
        status = events["event: status"]
        assert f'data-topic="status" data-rev="{status["rev"]}"' in page.text
        assert len(events) == 4
        assert any("images_visible_current" in query for query in trace)
        assert any("players_present_staff" in query for query in trace)
