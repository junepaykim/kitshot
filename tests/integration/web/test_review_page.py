"""Temporary picture pins, failed candidates and optional bulk actions on the Review page."""

from __future__ import annotations

import http.client
import re
import sqlite3
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from dataclasses import dataclass
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

import pytest
from factories import NEWGEN, RIVAL, player
from fakes import FakeRenderer, FakeTagger
from support.web import KOREAN_WINDOWS, WebEnv, client_for, post_player_action, synced

from kitshot.core.job_records import JobFilter
from kitshot.datasource.kits import load_kits
from kitshot.i18n import Translator
from kitshot.persistence import db, review_seen
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual
from kitshot.pipeline.worker import Worker
from kitshot.runtime.composition import ServerThread
from kitshot.web.app import AppContext, create_app
from kitshot.web.filters import GalleryFilter
from kitshot.web.messages import check_failure_text
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.queries import gallery as gallery_reads
from kitshot.web.queries import review as review_reads
from kitshot.web.routes import review

ONE, TWO, THREE = NEWGEN + 2, NEWGEN + 4, NEWGEN + 6
MINE = 1001
WORLD = [
    player(MINE, name="Mine Player"),
    player(ONE, name="Kid One", ca=135, pa=160, club_id=RIVAL),
    player(TWO, name="Kid Two", ca=136, pa=160, club_id=RIVAL),
    player(THREE, name="Kid Three", ca=137, pa=160, club_id=RIVAL),
]


@dataclass
class Env(WebEnv):
    config: Path

    def draw(self, verdicts: list[str], groups: frozenset[str] = frozenset({"b"})) -> None:
        """Run the jobs of these groups (B) with the tagger answering these verdicts, then
        "pass"."""
        conn = self.conn()
        try:
            career = load_career(conn)
            assert career is not None
            tagger = FakeTagger(verdicts)
            Worker(
                conn, load_settings(conn, self.config), load_kits(), career,
                renderer_factory=FakeRenderer, tagger_factory=lambda: tagger,
                fm_check=lambda: False, log=lambda *_: None,
            ).run(JobFilter(groups=groups))  # fmt: skip
        finally:
            conn.close()

    def jobs(self, uid: int) -> list[tuple[str, str]]:
        conn = self.conn()
        try:
            rows = conn.execute(
                "SELECT kind, status FROM jobs WHERE unique_id = ? ORDER BY id", (uid,)
            ).fetchall()
            return [(r[0], r[1]) for r in rows]
        finally:
            conn.close()


@pytest.fixture
def env(config_file: Path) -> Iterator[Env]:
    db_path = synced(config_file, WORLD)
    client = client_for(config_file, db_path)
    e = Env(client, db_path, config_file)
    e.draw(["sensitive"] * 9)  # every candidate of the three kids fails, three times each
    yield e
    client.close()


def listed(page: str) -> list[int]:
    return [int(u) for u in re.findall(r'<section class="card review" id="review-(\d+)">', page)]


def review_badge(page: str) -> str | None:
    """The count on the sidebar's Review link, or None without one."""
    nav = r'<a href="/review" class="[^"]*" title="Review">(.*?)</a>'
    link = re.search(nav, page, re.DOTALL)
    assert link is not None
    count = re.search(r'class="count badge badge-count">([^<]+)<', link[1])
    return count[1] if count else None


def post(env: Env, action: str, *uids: int) -> str:
    r = post_player_action(
        env.client,
        "/players/action",
        data={"action": action, "uid": [str(u) for u in uids], "next": "/review", "pin": "never"},
    )
    assert r.status_code == 303 and r.headers["location"].startswith("/review?msg=")
    return unescape(env.client.get(r.headers["location"]).text)


def test_each_player_can_be_ticked_for_the_bars_buttons(env: Env) -> None:
    page = unescape(env.client.get("/review").text)
    assert sorted(listed(page)) == [ONE, TWO, THREE]
    assert '<form method="post" action="/players/action" id="bulk">' in page
    ticks = re.findall(r'<input type="checkbox" name="uid" value="(\d+)"', page)
    assert sorted(int(uid) for uid in ticks) == [ONE, TWO, THREE]
    assert '<div class="bulk-acts" data-when-ticked>' in page
    for action in ("retry", "new-face", "pin"):
        assert re.search(rf'name="action" value="{action}" data-needs-tick', page), action
    # Each player's own buttons still act on that player alone.
    assert f'formaction="/players/{ONE}/retry"' in page
    assert f'formaction="/players/{ONE}/new-face"' in page
    assert (
        "Select all" in page
        and "모두 선택" in env.client.get("/review", headers=KOREAN_WINDOWS).text
    )


def test_retry_new_face_and_never_for_many_at_once(env: Env) -> None:
    page = post(env, "retry", ONE, TWO)
    assert "Retry: 2 queued." in page
    assert listed(page) == [THREE]
    assert env.jobs(ONE)[-1] == ("initial", "queued")
    page = post(env, "new-face", THREE)
    assert "New face: 1 queued." in page and listed(page) == []
    assert env.jobs(THREE)[-1] == ("reroll", "queued")
    # A player with nothing to retry is skipped with the reason.
    page = post(env, "retry", MINE)
    assert "Retry: 1 skipped (no failed picture to retry)." in page
    # Never draw takes failed players off Review, its badge and the Players page's filter: no
    # retry is coming (user, 2026-11-24).
    env.draw(["sensitive"] * 9)  # the retries and the new face fail too
    assert review_badge(env.client.get("/log").text) == "3"
    page = unescape(env.client.get("/review").text)
    assert sorted(listed(page)) == [ONE, TWO, THREE]
    page = post(env, "pin", ONE, TWO)
    assert "2 player(s) pinned to never." in page
    assert listed(page) == [THREE]
    players = unescape(env.client.get("/players?picture=review&shown=everyone").text)
    assert f'href="/players/{THREE}"' in players and f'href="/players/{ONE}"' not in players
    own = unescape(env.client.get(f"/players/{ONE}").text)
    assert ">in review</a>" not in own and "pinned: Never draw" in own
    conn = env.conn()
    try:
        assert conn.execute("SELECT pin FROM players WHERE unique_id = ?", (ONE,)).fetchone()[
            0
        ] == ("never")
    finally:
        conn.close()
    # Clearing the pin lists the player again: the failed job is still their latest.
    r = post_player_action(env.client, f"/players/{ONE}/pin", data={"pin": "", "next": "/review"})
    page = unescape(env.client.get(r.headers["location"]).text)
    assert sorted(listed(page)) == [ONE, THREE]


def test_the_sidebar_counts_only_what_came_after_review_was_opened(env: Env) -> None:
    """Opening Review clears the sidebar's count without acting on anyone; a new failure or a
    picture sent there brings it back, and the dashboard still counts everyone listed
    (user, 2026-12-01)."""
    assert review_badge(env.client.get("/").text) == "3"
    page = unescape(env.client.get("/review").text)
    assert sorted(listed(page)) == [ONE, TWO, THREE] and review_badge(page) is None
    dashboard = env.client.get("/").text
    assert review_badge(dashboard) is None
    assert '<th>Review</th><td><a href="/review">3</a></td>' in dashboard
    # A retry that fails again is new.
    post_player_action(env.client, f"/players/{ONE}/retry", data={"next": "/players"})
    env.draw(["sensitive"] * 3)
    assert review_badge(env.client.get("/log").text) == "1"
    # So is a picture sent there.
    env.draw([], frozenset({"a"}))
    post_player_action(env.client, f"/players/{MINE}/flag", data={"next": "/players"})
    assert review_badge(env.client.get("/gallery").text) == "2"
    env.client.get("/review")
    assert review_badge(env.client.get("/log").text) is None


@contextmanager
def review_server(config_file: Path, db_path: Path):
    server = ServerThread(create_app(AppContext(db_path, config_file)), "127.0.0.1", 0)
    server.start()
    port = server.server.servers[0].sockets[0].getsockname()[1]

    def get(path: str = "/review") -> str:
        with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=3)) as conn:
            conn.request("GET", path)
            with conn.getresponse() as response:
                assert response.status == 200
                return response.read().decode()

    try:
        yield get, server
    finally:
        if server.running:
            server.stop()


@pytest.mark.parametrize("state", ["no career", "no entries", "populated"])
def test_settled_loopback_review_uses_only_reads(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, state: str
) -> None:
    path = load_settings(defaults_path=config_file).paths.db_path
    if state != "no career":
        synced(config_file, WORLD)
    with closing(db.connect(path)) as conn:
        if state == "populated":
            conn.execute("UPDATE jobs SET status='failed' WHERE unique_id=?", (ONE,))
        assert not conn.execute("SELECT 1 FROM sqlite_schema WHERE name='review_seen'").fetchone()

    with review_server(config_file, path) as (get, _):
        statements = []
        connect = sqlite3.connect

        def traced(*args, **kwargs):
            conn = connect(*args, **kwargs)
            conn.set_trace_callback(statements.append)
            return conn

        monkeypatch.setattr(sqlite3, "connect", traced)
        if state == "populated":
            assert listed(get()) == [ONE]
            assert any(sql.startswith("INSERT INTO review_seen") for sql in statements)
            statements.clear()
        for _ in range(2):
            page = get()
            assert listed(page) == ([ONE] if state == "populated" else [])
            assert review_badge(page) is None
        assert any(sql == "BEGIN" for sql in statements)
        assert not any(
            sql.startswith(("BEGIN IMMEDIATE", "CREATE", "DELETE", "INSERT", "UPDATE"))
            for sql in statements
        )
        with closing(db.connect(path)) as conn:
            exists = conn.execute("SELECT 1 FROM sqlite_schema WHERE name='review_seen'").fetchone()
            assert bool(exists) == (state == "populated")


def test_locked_review_keeps_new_arrivals_reflags_and_failed_retries_unread(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    completed = threading.Event()
    attempt = review._try_acknowledge

    def observe(*args):
        done = attempt(*args)
        if done and threading.current_thread().name == "kitshot-review":
            completed.set()
        return done

    monkeypatch.setattr(review, "_try_acknowledge", observe)
    with closing(env.conn()) as writer, review_server(env.config, env.db_path) as (get, _):
        writer.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,created_at,is_current,flagged_at) "
            "VALUES(1,?,99,'initial','b','fake','','',1,'0',1,'first')",
            (ONE,),
        )
        prior = {key for uid, key in review_reads.review_entries(writer, 1) if uid != ONE}
        assert review_badge(get("/log")) == "3"  # ONE has both an unseen failure and a flag.
        with db.transaction(writer):
            # The response itself is the barrier: this writer stays locked until the GET returns.
            page = get()
            assert sorted(listed(page)) == [ONE, TWO, THREE] and review_badge(page) == "3"
            assert review_seen.seen_keys(writer, 1) == set()
            writer.execute(
                "UPDATE images SET flagged_at='again' WHERE unique_id=? AND is_current=1", (ONE,)
            )
            writer.execute(
                "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,created_at,updated_at)"
                " VALUES(1,?,'initial','b',1,1,'failed','retry','2','2')",
                (ONE,),
            )
            writer.execute("UPDATE jobs SET status='failed' WHERE unique_id=?", (MINE,))
        assert completed.wait(3)
        assert review_seen.seen_keys(writer, 1) == prior
        assert review_badge(get("/log")) == "2"
        assert review_badge(get()) is None
        with db.transaction(writer):
            page = get()
            assert sorted(listed(page)) == sorted([ONE, TWO, THREE, MINE])
            assert review_badge(page) is None


@pytest.mark.parametrize("end", ["career switch", "retry exhausted", "shutdown"])
def test_pending_review_work_finishes_without_acknowledging_the_wrong_list(
    env: Env, monkeypatch: pytest.MonkeyPatch, end: str
) -> None:
    started = threading.Event()
    workers = []
    retry = review._ReviewVisits._retry

    def observe(visits):
        workers.append(threading.current_thread())
        started.set()
        retry(visits)

    monkeypatch.setattr(review._ReviewVisits, "_retry", observe)
    # Make expiry deterministic without changing the real write-lock or the retry path.
    if end == "retry exhausted":
        monkeypatch.setattr(review, "_RETRY_SECONDS", 0.0)
    with closing(env.conn()) as writer, review_server(env.config, env.db_path) as (get, server):
        with db.transaction(writer):
            page = get()
            assert sorted(listed(page)) == [ONE, TWO, THREE]
            assert started.wait(3)
            (worker,) = workers
            if end == "career switch":
                writer.execute(
                    "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at,last_save_mtime)"
                    " VALUES('other','Other','other','now','now',1e30)"
                )
            elif end == "shutdown":
                server.stop()
                assert not server.running and not worker.is_alive()
            else:
                worker.join(3)
                assert not worker.is_alive()
        worker.join(3)
        assert not worker.is_alive()
        assert review_seen.seen_keys(writer, 1) == review_seen.seen_keys(writer, 2) == set()


def test_an_older_read_finishing_after_a_new_visit_cannot_acknowledge_a_returning_failure(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured, resume = threading.Event(), threading.Event()
    query = review_reads.review_items

    def pause_first(*args, **kwargs):
        items = query(*args, **kwargs)
        if not captured.is_set():
            captured.set()
            assert resume.wait(5)
        return items

    monkeypatch.setattr(review_reads, "review_items", pause_first)
    with closing(env.conn()) as writer, review_server(env.config, env.db_path) as (get, _):
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(get)
            try:
                assert captured.wait(3)
                writer.execute(
                    "UPDATE jobs SET status='cancelled' WHERE unique_id=? AND status='failed'",
                    (ONE,),
                )
                assert sorted(listed(get())) == [TWO, THREE]
                writer.execute(
                    "UPDATE jobs SET status='failed' WHERE unique_id=? AND status='cancelled'",
                    (ONE,),
                )
            finally:
                resume.set()
            assert sorted(listed(first.result(3))) == [ONE, TWO, THREE]
        assert review_badge(get("/log")) == "1"


def test_the_reasons_are_in_plain_words(env: Env) -> None:
    page = unescape(env.client.get("/review").text)
    assert '<span class="b bad">Not rated safe (sensitive)</span>' in page
    assert 'title="rated sensitive (general' in page  # the check's own words on hover
    korean = unescape(env.client.get("/review", headers=KOREAN_WINDOWS).text)
    assert "안전 등급이 아님(sensitive)" in korean and "나란히 비교" in korean
    en = Translator("en")
    for raw, said in (
        ("content: nude", "Content not allowed: nude"),
        # Existing careers can still show colour failures recorded by older versions.
        ("hair colour not seen", "Hair colour not seen"),
        ("eye colour not seen", "Eye colour not seen"),
        ("not one girl: no solo, 2girls", "Not one person: no solo, 2girls"),
        ("no figure found against the background", "No person found against the background"),
        ("head starts 41% down the picture", "Head too low (41% down)"),
        ("something new", "something new"),
    ):
        assert check_failure_text(raw, en) == said


def test_review_images_preserve_eligibility_in_two_reads(conn: sqlite3.Connection) -> None:
    conn.executemany(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(?,?,?,'test','2025-01-01','2025-01-01')",
        [(1, "a", "A"), (2, "b", "B")],
    )
    conn.executemany(
        "INSERT INTO players(career_id,unique_id,name,age,ca,is_newgen,in_scope,at_my_club,"
        " in_my_league,in_continental,academy,group_name) VALUES(?,?,?,24,80,0,1,0,0,0,0,'a')",
        [(1, uid, f"Player {uid}") for uid in range(1, 6)] + [(2, 3, "Other 3")],
    )
    conn.executemany(
        "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,reason,error,"
        " created_at,updated_at) VALUES(?,?,'initial','a',1,1,'failed','test',?,'2025-01-01',?)",
        [
            (1, 3, "quality", "2025-01-04"),
            (1, 4, "older error", "2025-01-04"),
            (1, 5, "no output", "2025-01-03"),
            (2, 3, "other quality", "2025-01-09"),
        ],
    )
    conn.executemany(
        "INSERT INTO portrait_retention_owners(id,career_id,unique_id,current_identity) VALUES(?,?,?,?)",
        [(1, 1, 3, 0), (2, 1, 3, 1), (3, 1, 4, 1)],
    )
    conn.executemany(
        "INSERT INTO images(id,career_id,unique_id,version,reason,group_name,model,prompt,"
        " negative_prompt,seed,created_at,master_path,is_current,storage_state,flagged_at,"
        " retention_owner,check_result) VALUES(?,?,?,?,'initial','a','fake','','',7,'2025-01-01',?,?,?,?,?,?)",
        [
            (1, 1, 1, 1, "master.png", 1, "full", "2025-01-06", None, None),
            (2, 1, 2, 1, None, 1, "full", "2025-01-06", None, None),
            (3, 1, 3, 1, "best-rejected.png", 0, "full", None, None, '{"passed": false}'),
            (4, 1, 3, 2, "old-identity-rejected.png", 0, "full", None, 1, None),
            (5, 1, 3, 3, "wrong-suffix.png", 0, "full", None, 2, None),
            (6, 1, 3, 4, "archived-rejected.png", 0, "archived", None, 2, None),
            (7, 1, 3, 5, None, 1, "full", "2025-01-08", 2, None),
            (8, 1, 4, 1, "usable-rejected.png", 0, "full", None, 3, "invalid JSON"),
            (9, 1, 4, 2, "purged.png", 1, "purged", "2025-01-07", 3, None),
            (10, 1, 5, 1, "current.png", 1, "full", None, None, None),
            (11, 2, 3, 42, "other-rejected.png", 0, "full", None, None, '{"where": "other"}'),
            (12, 2, 3, 43, "other-current.png", 1, "full", "2025-01-10", None, None),
        ],
    )

    def expected(
        uid: int, updated: str, job_id: int | None = None, **changes: object
    ) -> dict[str, object]:
        # Each represented field was captured with the original read model.
        kind = "initial" if job_id is not None else None
        return {
            "job_id": job_id,
            "unique_id": uid,
            "kind": kind,
            "manual": 0 if job_id is not None else None,
            "group_name": "a",
            "error": None,
            "updated_at": updated,
            "name": f"Player {uid}",
            "age": 24,
            "in_scope": 1,
            "present": 1,
            "pin": None,
            "club": None,
            "display_kind": kind,
            "flagged": None,
            "image": None,
            "current_id": None,
            **changes,
        }

    statements: list[str] = []
    keys: set[str] = set()
    conn.set_trace_callback(statements.append)
    try:
        items = review_reads.review_items(conn, 1, keys=keys)
    finally:
        conn.set_trace_callback(None)
    # Flag-only ties have no specified order. Failed jobs with tied timestamps sort by ID.
    assert sorted(items[:2], key=lambda item: item["unique_id"]) + items[2:] == [
        expected(1, "2025-01-06", flagged="2025-01-06", current_id=1),
        expected(2, "2025-01-06", flagged="2025-01-06"),
        expected(4, "2025-01-04", 2, error="older error", image={"id": 8, "check": {}}),
        expected(
            3,
            "2025-01-04",
            1,
            error="quality",
            flagged="2025-01-08",
            image={"id": 3, "check": {"passed": False}},
        ),
        expected(5, "2025-01-03", 3, error="no output", current_id=10),
    ]
    assert review_reads.review_items(conn, 2) == [
        expected(
            3,
            "2025-01-09",
            4,
            name="Other 3",
            error="other quality",
            flagged="2025-01-10",
            image={"id": 11, "check": {"where": "other"}},
            current_id=12,
        )
    ]
    assert sum(stmt.lstrip().upper().startswith(("SELECT", "WITH")) for stmt in statements) == 2

    # Both reasons on one card are independently acknowledged by the sidebar.
    expected_keys = {
        "flag:1:2025-01-06",
        "flag:2:2025-01-06",
        "flag:7:2025-01-08",
        "job:1",
        "job:2",
        "job:3",
    }
    assert keys == expected_keys
    assert set(review_reads.review_entries(conn, 1)) == {
        (1, "flag:1:2025-01-06"),
        (2, "flag:2:2025-01-06"),
        (3, "flag:7:2025-01-08"),
        (3, "job:1"),
        (4, "job:2"),
        (5, "job:3"),
    }
    assert dashboard_reads.counts(conn, 1)["review"] == review_reads.review_count(conn, 1) == 5
    assert review_reads.review_unseen_count(conn, 1) == 5
    with db.transaction(conn):
        review_seen.mark_seen(conn, 1, expected_keys - {"flag:7:2025-01-08"})
    assert review_reads.review_unseen_count(conn, 1) == 1
    assert review_reads.review_count(conn, 1) == 5
    assert review_reads.review_unseen_count(conn, 2) == 1

    # Dashboard includes current portraits whose masters are missing; Gallery
    # excludes them, and excludes the purged current and archived rejection.
    assert dashboard_reads.counts(conn, 1)["pictures"] == 4
    page, total = gallery_reads.gallery_page(conn, 1, GalleryFilter(), per_page=1)
    assert total == 2 and [row["id"] for row in page] == [10]
    page, total = gallery_reads.gallery_page(conn, 1, GalleryFilter(page=2), per_page=1)
    assert total == 2 and [row["id"] for row in page] == [1]

    # A custom portrait hides both the failure and flag from every Review consumer.
    conn.execute(
        "INSERT INTO custom_portraits(career_id,unique_id,digest,png,updated_at)"
        " VALUES(1,3,'synthetic',X'00','2025-01-15')"
    )
    assert dashboard_reads.counts(conn, 1)["review"] == review_reads.review_count(conn, 1) == 4
    assert {item["unique_id"] for item in review_reads.review_items(conn, 1)} == {1, 2, 4, 5}
    assert review_reads.review_unseen_count(conn, 1) == 0
    assert review_reads.review_count(conn, 2) == 1
    assert dashboard_reads.counts(conn, 1)["pictures"] == 4
    page, total = gallery_reads.gallery_page(conn, 1, GalleryFilter())
    assert total == 3 and [(row["unique_id"], row["id"]) for row in page] == [
        (3, None),
        (5, 10),
        (1, 1),
    ]
    page, total = gallery_reads.gallery_page(conn, 2, GalleryFilter())
    assert total == 1 and [row["id"] for row in page] == [12]


def test_the_candidates_side_by_side_with_the_picture_fm27_shows(env: Env) -> None:
    page = env.client.get("/review").text
    dialog = re.search(rf'<dialog class="compare" id="compare-{ONE}".*?</dialog>', page, re.DOTALL)
    assert dialog is not None
    assert page.count(f'data-compare="compare-{ONE}"') == 1  # its Compare button opens it
    # Group B draws one candidate a try, and a job has three tries.
    assert len(re.findall(r'<img data-src="/files\?path=', dialog[0])) == 3
    # Each picture opens in the lightbox (Phase 17b): the thumbnails as one group, the
    # dialog's pictures as another.
    outside = page.replace(dialog[0], "")
    assert (
        len(
            re.findall(
                rf'data-lightbox="review-{ONE}" data-caption="[^"]+ · Candidate \d"', outside
            )
        )
        == 3
    )
    assert len(re.findall(rf'data-lightbox="compare-{ONE}"', dialog[0])) == 3
    assert 'target="_blank"' not in page
    assert "Now in FM27" not in dialog[0]  # a first picture: nothing to compare with yet

    # A new picture for a player who has one fails its checks: the current one is shown too.
    post(env, "retry", ONE)
    env.draw([])  # passes
    conn = env.conn()
    try:
        career = load_career(conn)
        assert career is not None
        manual.new_picture(conn, career.id, ONE, load_settings(conn, env.config))
        current = conn.execute(
            "SELECT id FROM images WHERE unique_id = ? AND is_current = 1", (ONE,)
        ).fetchone()[0]
    finally:
        conn.close()
    env.draw(["sensitive"] * 3)
    page = env.client.get("/review").text
    dialog = re.search(rf'<dialog class="compare" id="compare-{ONE}".*?</dialog>', page, re.DOTALL)
    assert dialog is not None
    assert f'<img data-src="/pictures/{current}" alt="Now in FM27">' in dialog[0]
    assert f'<a href="/pictures/{current}" data-lightbox="compare-{ONE}"' in dialog[0]
    script = env.client.get(re.search(r'src="(/static/app-ui\.js[^"]*)"', page)[1]).text
    assert "dialog.showModal()" in script and "img.dataset.src" in script


# -- Pictures sent to Review (Phase 17m, D7) ---------------------------------------------------


def section(page: str, uid: int) -> str:
    found = re.search(
        rf'<section class="card review" id="review-{uid}">.*?</section>', page, re.DOTALL
    )
    assert found is not None, uid
    return found[0]


@pytest.fixture
def legacy_age_failure(env: Env) -> Env:
    with closing(env.conn()) as conn:
        conn.execute(
            "UPDATE players SET age = NULL, group_name = NULL WHERE unique_id = ?", (MINE,)
        )
        conn.execute(
            "UPDATE jobs SET status = 'failed', target_band = NULL, error = 'age unknown'"
            " WHERE unique_id = ? AND status = 'queued'",
            (MINE,),
        )
    return env


def test_legacy_age_failure_is_excluded_from_review_lists_and_counts(
    legacy_age_failure: Env,
) -> None:
    env = legacy_age_failure
    with closing(env.conn()) as conn:
        assert review_reads.review_count(conn, 1) == review_reads.review_unseen_count(conn, 1) == 3
    assert review_badge(env.client.get("/log").text) == "3"
    assert sorted(listed(env.client.get("/review").text)) == [ONE, TWO, THREE]

    player_link = f'href="/players/{MINE}"'
    players = env.client.get("/players?picture=review&shown=everyone").text
    assert player_link not in players and f'href="/players/{ONE}"' in players
    assert player_link in env.client.get("/club").text
    club_review = env.client.get("/club?status=review").text
    assert (
        player_link not in club_review
        and 'data-summary-chip="review">In Review 0</a>' in club_review
    )


@pytest.mark.parametrize(("lang", "age_label"), [("en", "age ?"), ("ko", "?세")])
def test_legacy_age_failure_is_explained_in_the_players_job_history(
    legacy_age_failure: Env, lang: str, age_label: str
) -> None:
    t = Translator(lang)
    path = f"/players/{MINE}"
    page = unescape(legacy_age_failure.client.get(path, headers={"Accept-Language": lang}).text)
    assert age_label in page and "age None" not in page and "None세" not in page
    assert t("player.age_unknown") in page and t("player.nothing_queued") not in page
    assert f">{t('status.in_review')}</a>" not in page
    for action in ("generate", "retry", "new-face", "new-picture"):
        assert f'action="{path}/{action}"' not in page

    jobs_table = page.split('<details class="fold-card jobs" open>')[1].split("</table>")[0]
    assert f"<td>{t('job_status.failed')}</td>" in jobs_table
    details = re.search(
        r'<details class="problem-detail" id="[^"]+">.*?</details>', jobs_table, re.DOTALL
    )
    assert details is not None and "<pre>age unknown</pre>" in details[0]
    assert "age unknown" not in page.replace(details[0], "")
    visible = jobs_table.replace(details[0], "")
    assert t("problem.cause.age_unknown") in visible and t("problem.do.age_unknown") in visible
    assert t("problem.cause.unknown") not in page and "Try again." not in page


@pytest.mark.parametrize(
    ("lang", "refusal"),
    [("en", "age is unknown in the save"), ("ko", "세이브에서 나이를 알 수 없습니다")],
)
def test_unknown_age_draw_requests_redirect_with_the_reason(
    legacy_age_failure: Env, lang: str, refusal: str
) -> None:
    env = legacy_age_failure
    path = f"/players/{MINE}"
    for action in ("retry", "new-face", "generate"):
        r = post_player_action(env.client, f"{path}/{action}", headers={"Accept-Language": lang})
        assert r.status_code == 303
        location = unquote(r.headers["location"])
        assert location.startswith(f"{path}?err=") and refusal in location
        assert env.jobs(MINE) == [("initial", "failed")]


@pytest.mark.parametrize(("lang", "age_label"), [("en", "age ?"), ("ko", "?세")])
def test_unknown_age_review_items_keep_their_non_drawing_actions(
    env: Env, lang: str, age_label: str
) -> None:
    env.draw([], frozenset({"a"}))
    path = f"/players/{MINE}"
    post_player_action(env.client, f"{path}/flag")
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET age = NULL")
    headers = {"Accept-Language": lang}
    t = Translator(lang)
    page = unescape(env.client.get("/review", headers=headers).text)
    assert sorted(listed(page)) == [MINE, ONE, TWO, THREE]
    assert 'name="action" value="pin" data-needs-tick' in page
    for action in ("retry", "new-picture", "new-face"):
        assert f'name="action" value="{action}"' not in page
    for uid in (MINE, ONE, TWO, THREE):
        card = section(page, uid)
        assert age_label in card and "age None" not in card and "None세" not in card
        assert (
            f'formaction="/players/{uid}/pin"' in card
            and f">{t('review.pin_never')}</button>" in card
        )
        for action in ("retry", "new-picture", "new-face"):
            assert f'formaction="/players/{uid}/{action}"' not in card
    mine = section(page, MINE)
    assert f'formaction="{path}/keep"' in mine and f">{t('review.keep')}</button>" in mine
    failed = section(page, ONE)
    assert "failed the quality check 3 times: rated sensitive" in failed
    assert f'data-compare="compare-{ONE}">{t("review.compare")}</button>' in failed

    post_player_action(env.client, f"{path}/keep")
    assert MINE not in listed(env.client.get("/review", headers=headers).text)
    own = unescape(env.client.get(path, headers=headers).text)
    assert t("player.age_unknown") in own and t("player.nothing_queued") not in own
    assert f'action="{path}/new-picture"' not in own and f'action="{path}/new-face"' not in own


def test_bulk_retry_skips_unknown_age_qc_failure_and_queues_drawable_player(env: Env) -> None:
    env.draw([], frozenset({"a"}))
    post_player_action(env.client, f"/players/{MINE}/flag")
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET age = NULL WHERE unique_id IN (?, ?)", (ONE, MINE))
    page = env.client.get("/review").text
    assert sorted(listed(page)) == [MINE, ONE, TWO, THREE]
    for action in ("retry", "new-face"):
        assert f'name="action" value="{action}" data-needs-tick' in page
    assert 'name="action" value="new-picture"' not in page  # only the undrawable picture is flagged
    page = post(env, "retry", ONE, TWO)
    assert "Retry: 1 queued, 1 skipped (age is unknown in the save)." in page
    assert sorted(listed(page)) == [MINE, ONE, THREE]
    assert env.jobs(ONE) == [("initial", "failed")]
    assert env.jobs(TWO) == [("initial", "failed"), ("initial", "queued")]


def test_a_picture_sent_here_is_listed_with_its_own_actions(env: Env) -> None:
    env.draw([], frozenset({"a"}))  # Mine Player's picture passes
    r = post_player_action(env.client, f"/players/{MINE}/flag", data={"next": "/review"})
    page = unescape(env.client.get(r.headers["location"]).text)
    assert "Picture pinned to Review." in page
    assert sorted(listed(page)) == sorted([ONE, TWO, THREE, MINE])
    mine = section(page, MINE)
    assert (
        f'<a href="/players/{MINE}">Mine Player</a> <span class="badge tone-accent review-flag"'
        ' title="You pinned this picture for later">Pinned by you</span>'
    ) in mine
    assert f'formaction="/players/{MINE}/new-picture"' in mine  # Redraw, not Retry
    assert f'<button class="primary" formaction="/players/{MINE}/keep"' in mine
    assert ">Unpin picture</button>" in mine
    assert f"/players/{MINE}/retry" not in mine and f"/players/{MINE}/pin" in mine
    assert re.search(r'<img src="/pictures/\d+\?size=192"[^>]*alt="Now in FM27">', mine)
    assert '<span class="b ok">Now in FM27</span>' in mine and "data-compare" not in mine
    one = section(page, ONE)  # a failed picture keeps its own
    assert f"/players/{ONE}/retry" in one and "/keep" not in one and "Pinned by you" not in one
    # The bar can redraw while such a picture is listed.
    assert re.search(r'name="action" value="new-picture" data-needs-tick', page)
    korean = env.client.get("/review", headers=KOREAN_WINDOWS).text
    assert ">직접 고정함</span>" in korean and ">그림 고정 해제</button>" in korean
    # The Players list's "in review" filter and the player's page say so too.
    players = unescape(env.client.get("/players?picture=review&shown=everyone").text)
    assert f'href="/players/{MINE}"' in players and ">sent to Review</a>" in players
    own = unescape(env.client.get(f"/players/{MINE}").text)
    assert ">sent to Review</a>" in own and f'action="/players/{MINE}/keep"' in own

    # A single pin only needs its own actions.
    post(env, "new-face", ONE, TWO, THREE)
    page = unescape(env.client.get("/review").text)
    assert listed(page) == [MINE] and 'value="retry"' not in page
    assert "data-needs-tick" not in page and "data-tick-all" not in page
    assert 'name="uid"' not in page and f'formaction="/players/{MINE}/new-picture"' in page

    r = post_player_action(env.client, f"/players/{MINE}/keep", data={"next": "/review"})
    page = unescape(env.client.get(r.headers["location"]).text)
    assert "Picture unpinned from Review." in page and listed(page) == []
    own = unescape(env.client.get(f"/players/{MINE}").text)
    assert f'action="/players/{MINE}/flag"' in own and ">Send to Review</button>" in own


def test_a_redraw_takes_a_picture_off_the_list_while_it_is_queued(env: Env) -> None:
    env.draw([], frozenset({"a"}))
    post_player_action(env.client, f"/players/{MINE}/flag", data={"next": "/review"})
    page = post(env, "new-picture", MINE, ONE)  # the bar's Redraw
    assert "Redraw: 1 queued, 1 skipped (no picture to draw again; use Draw)." in page
    assert MINE not in listed(page) and env.jobs(MINE)[-1] == ("redraw", "queued")
    # Nothing to send: no picture yet.
    r = post_player_action(env.client, f"/players/{ONE}/flag", data={"next": "/review"})
    assert "Kid One has no picture." in unescape(env.client.get(r.headers["location"]).text)


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_comparison_links_and_alt_text_survive_a_missing_candidate(env: Env, lang: str) -> None:
    name = 'Lee & "Park" <Sample>'
    missing = "masters/missing-review-candidate.png"
    why = "<quality> & contrast"
    with closing(env.conn()) as conn:
        conn.execute("UPDATE players SET name=? WHERE unique_id=?", (name, ONE))
        assert conn.execute(
            """UPDATE images SET check_result = json_set(check_result,
            '$.candidates[1].path', ?, '$.candidates[1].failures', json_array(?))
            WHERE unique_id=? AND check_result IS NOT NULL""",
            (missing, why, ONE),
        ).rowcount
    t = Translator(lang)
    full = env.client.get("/review", headers={"Accept-Language": lang})
    assert full.status_code == 200
    card = section(full.text, ONE)
    match = re.search(r"<dialog .*?</dialog>", card, re.DOTALL)
    assert match and name not in card and why not in match[0]
    assert "&lt;quality&gt; &amp; contrast" in match[0]

    class Tags(HTMLParser):
        def handle_starttag(self, tag, attrs):
            tags.setdefault(tag, []).append(dict(attrs))

    tags = {}
    Tags().feed(match[0])
    assert tags["dialog"][0]["aria-label"] == t("review.compare_title", name=name)
    assert [img["alt"] for img in tags["img"]] == [t("review.candidate", n=n) for n in (1, 2, 3)]
    assert all("src" not in img for img in tags["img"])
    assert [a["href"] for a in tags["a"]] == [img["data-src"] for img in tags["img"]]
    for n, link in enumerate(tags["a"], start=1):
        assert link["data-caption"] == name + " · " + t("review.candidate", n=n)
        assert link["data-player"] == f"/players/{ONE}"
        assert link["data-lightbox"] == f"compare-{ONE}"
    assert env.client.get(tags["a"][1]["href"]).status_code == 404
    assert env.client.get(tags["a"][0]["href"]).status_code == 200
    assert f'formaction="/players/{ONE}/retry"' in card
    assert f'name="uid" value="{ONE}"' in card
