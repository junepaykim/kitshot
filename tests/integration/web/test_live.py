"""Live pages (Phase 12d): /events says when a page part changed, instead of polling.

Starlette's test client reads a response to its end, so these streams are made short
(live.STREAM_SECONDS); a real server and an open stream are in runtime/test_runtime.py.
"""

from __future__ import annotations

import http.client
import json
import re
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterator
from contextlib import closing
from contextvars import ContextVar
from itertools import chain, repeat
from pathlib import Path
from unittest.mock import Mock

import pytest
from factories import NEWGEN, RIVAL, player, snapshot, staff_member
from fastapi.testclient import TestClient
from support.paths import ROOT, TESTS
from support.web import BASE, KOREAN_WINDOWS, client_for, fake_worker, synced

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import settings_history
from kitshot.pipeline.sync import run_sync
from kitshot.platform.procs import run_quiet
from kitshot.runtime.composition import ServerThread
from kitshot.runtime.contracts import SyncControl, SyncStatus
from kitshot.runtime.worker_service import WorkerService
from kitshot.web import live
from kitshot.web.app import AppContext, close_streams, create_app


@pytest.fixture(autouse=True)
def short_streams(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(live, "STREAM_SECONDS", 0.5)
    monkeypatch.setattr(live, "TICK_SECONDS", 0.05)
    monkeypatch.setattr(live, "PING_SECONDS", 0.2)


@pytest.fixture
def setup(config_file: Path) -> Iterator[tuple[TestClient, WorkerService]]:
    world = [player(1001, name="Mine"), player(NEWGEN + 2, ca=90, pa=152, club_id=RIVAL)]
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    with closing(db.connect(db_path)) as conn:
        run_sync(
            conn,
            snapshot(world, staff=[staff_member(3401, human=True)]),
            settings,
            save_file="career.fm",
        )
    worker = fake_worker(config_file, db_path)
    client = client_for(config_file, db_path, worker)
    yield client, worker
    client.close()


def events(body: str) -> list[tuple[str, dict]]:
    found = []
    for block in body.split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            found.append((lines["event"], json.loads(lines["data"])))
    return found


def test_each_part_is_sent_once_then_only_pings(setup: tuple[TestClient, WorkerService]) -> None:
    client, _ = setup
    r = client.get("/events")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    assert r.headers["cache-control"] == "no-cache"
    assert r.text.startswith(f"retry: {live.RETRY_MS}\n\n")
    sent = events(r.text)
    # Nothing changed meanwhile: each topic once.
    assert [topic for topic, _ in sent] == ["status", "log", "pictures", "manager"]
    assert ": ping" in r.text
    status = sent[0][1]
    assert (status["state"], status["label"], status["review"]) == ("starting", "Starting", 0)
    # The page carries the same fingerprint, so the first event fetches nothing again.
    page = client.get("/").text
    assert f'data-topic="status" data-rev="{status["rev"]}"' in page
    assert f'data-topic="log" data-rev="{sent[1][1]["rev"]}"' in client.get("/log").text
    assert f'data-topic="manager" data-rev="{sent[3][1]["rev"]}"' in client.get("/manager").text


@pytest.fixture
def events_during_draw(
    setup: tuple[TestClient, WorkerService], monkeypatch: pytest.MonkeyPatch
) -> list[tuple[str, dict]]:
    client, worker = setup
    read_snapshot = live.snapshot
    drawn = False

    def snapshot_then_draw(
        ctx: AppContext, conn: sqlite3.Connection, extra: object, **options
    ) -> dict[str, dict]:
        nonlocal drawn
        parts = read_snapshot(ctx, conn, extra, **options)
        if drawn:
            close_streams(client.app)  # type: ignore[arg-type]
        else:
            # Capture the initial state, then finish a draw before the next tick reads it.
            worker.step()
            drawn = True
        return parts

    monkeypatch.setattr(live, "snapshot", snapshot_then_draw)
    monkeypatch.setattr(live, "STREAM_SECONDS", 30.0)  # fail-safe if the stream never reads again
    return events(client.get("/events").text)


def test_a_change_sends_the_part_again(events_during_draw: list[tuple[str, dict]]) -> None:
    statuses = [data for topic, data in events_during_draw if topic == "status"]
    logs = [data for topic, data in events_during_draw if topic == "log"]
    assert len(statuses) >= 2 and statuses[0]["rev"] != statuses[-1]["rev"]
    assert statuses[-1]["state"] == "running"
    assert len(logs) >= 2  # the worker's log grew


def test_manager_sse_tracks_staff_and_inherited_players_and_ignores_journalists(
    setup: tuple[TestClient, WorkerService], monkeypatch: pytest.MonkeyPatch
) -> None:
    client, worker = setup
    read_snapshot = live.snapshot
    original = client.get("/manager").text
    initial_rev = re.search(r'data-topic="manager" data-rev="([^"]+)"', original)[1]
    actions = iter(
        [
            lambda conn: settings_history.save(
                conn, {"style.journalist_model": "realvis"}, defaults_path=worker.defaults_path
            ),
            lambda conn: settings_history.save(
                conn, {"style.model": "realvis"}, defaults_path=worker.defaults_path
            ),
            lambda conn: settings_history.save(
                conn, {"style.staff_model": "zimage_turbo"}, defaults_path=worker.defaults_path
            ),
            lambda conn: settings_history.undo(conn, defaults_path=worker.defaults_path),
            lambda conn: settings_history.redo(conn, defaults_path=worker.defaults_path),
        ]
    )

    def edit_after_snapshot(ctx, conn, extra, **options):
        parts = read_snapshot(ctx, conn, extra, **options)
        action = next(actions, None)
        if action is None:
            close_streams(client.app)
        else:
            assert action(conn).changed
        return parts

    monkeypatch.setattr(live, "snapshot", edit_after_snapshot)
    monkeypatch.setattr(live, "STREAM_SECONDS", 6)
    revisions = [
        data["rev"] for topic, data in events(client.get("/events").text) if topic == "manager"
    ]
    assert len(revisions) == 5
    initial, players, staff, undone, redone = revisions
    assert initial == initial_rev and len({initial, players, staff}) == 3
    assert (undone, redone) == (players, staff)


def test_the_status_event_carries_the_sidebar(events_during_draw: list[tuple[str, dict]]) -> None:
    """Phase 17d: pictures left, the card's words and its buttons' state on every page."""
    statuses = [data for topic, data in events_during_draw if topic == "status"]
    first, last = statuses[0], statuses[-1]
    left = first["queued"]
    assert left > 0 and first["short"] == f"Starting · {left:,} left"
    assert (first["paused"], first["fault"], first["sync_warn"], first["review"]) == (
        False, False, False, 0,
    )  # fmt: skip
    assert last["state"] == "running" and last["queued"] == left - 1
    assert last["short"] == (f"Generating · {left - 1:,} left" if left > 1 else "Generating")


def test_a_sync_that_went_wrong_reaches_the_sidebar(config_file: Path) -> None:
    db_path = synced(config_file, [player(1001)])
    syncer = Mock(spec=SyncControl)
    warned = SyncStatus(message="Sync finished.", warnings=["a club could not be read"])
    syncer.status.side_effect = chain([SyncStatus(message="Sync finished.")], repeat(warned))
    app = create_app(AppContext(db_path, config_file, syncer=syncer))
    with TestClient(app, base_url=BASE) as client:
        statuses = [data for topic, data in events(client.get("/events").text) if topic == "status"]
    assert [data["sync_warn"] for data in statuses] == [False, True]
    assert "short" not in statuses[0]  # no worker here: the card has no state line


def test_sync_is_read_once_per_render_and_again_on_each_live_tick(config_file: Path) -> None:
    db_path = synced(config_file, [player(1001)])
    running = SyncStatus(running=True, started="12:34:56")
    finished = SyncStatus(message="Sync finished.")
    syncer = Mock(spec=SyncControl)
    # The initial render and first event see the same state. The next event sees it finish.
    syncer.status.side_effect = chain([running, running], repeat(finished))
    app = create_app(AppContext(db_path, config_file, syncer=syncer))
    with TestClient(app, base_url=BASE) as client:
        page = client.get("/").text
        syncer.status.assert_called_once_with()
        assert "12:34:56" in page

        revisions = [
            data["rev"] for topic, data in events(client.get("/events").text) if topic == "status"
        ]
        assert len(revisions) == 2 and revisions[0] != revisions[1]
        assert f'data-topic="status" data-rev="{revisions[0]}"' in page

        syncer.status.reset_mock()
        assert "Sync finished." in client.get("/status").text
        syncer.status.assert_called_once_with()


def test_the_state_is_named_in_the_pages_language(setup: tuple[TestClient, WorkerService]) -> None:
    client, _ = setup
    sent = events(client.get("/events", headers=KOREAN_WINDOWS).text)
    assert sent[0][1]["label"] == "시작 중"
    assert sent[0][1]["short"] == f"시작 중 · {sent[0][1]['queued']:,}장 남음"


def test_stopping_the_server_ends_the_streams(setup: tuple[TestClient, WorkerService]) -> None:
    client, _ = setup
    close_streams(client.app)  # type: ignore[arg-type]
    assert client.get("/events").text == f"retry: {live.RETRY_MS}\n\n"


def test_the_clocks_tick_in_the_page(setup: tuple[TestClient, WorkerService]) -> None:
    """The time a picture has taken and when the queue will be done (Phase 17e) move in the
    page itself; the server sends no event for them, and they are not a change of the part."""
    client, _ = setup
    home = client.get("/").text
    core = client.get(re.search(r'src="(/static/app-core\.js[^"]*)"', home)[1]).text
    live_js = client.get(re.search(r'src="(/static/app-live\.js[^"]*)"', home)[1]).text
    assert "new EventSource" in live_js  # actual subscription URLs run in live_topics.cjs
    assert '"[data-since] [data-elapsed]"' in core and '"[data-done-in]"' in core
    assert 'querySelectorAll("[data-elapsed], [data-done-in]")' in live_js  # key() blanks them
    assert "new Intl.DateTimeFormat(LANG, shown)" in core
    assert "progress[data-since]" not in core + live_js


def test_live_and_cutout_scripts_in_a_view() -> None:
    # Mandatory: a missing Node executable must fail the gate.
    run_quiet(
        ["node", str(TESTS / "integration/web/live_visibility.js")],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


def test_view_snapshot_matches_the_page_and_stream(setup: tuple[TestClient, WorkerService]) -> None:
    client, _ = setup
    page = client.get("/settings").text
    state = client.get("/events?view=1&once=1").json()
    assert f'data-view-career="{state["status"]["career"]}"' in page
    assert state == dict(events(client.get("/events?view=1").text))
    assert "career" not in dict(events(client.get("/events").text))["status"]


def test_loopback_disconnect_stops_only_its_own_snapshots(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = synced(config_file, [player(1001)])
    worker = fake_worker(config_file, db_path)
    app = create_app(AppContext(db_path, config_file, worker))
    consumer = ContextVar("consumer")
    counts: Counter[str] = Counter()
    settled = threading.Event()
    changed = threading.Condition()
    read_snapshot = live.snapshot

    class IdentifyStream:
        def __init__(self, app):
            self.app = app

        async def __call__(self, scope, receive, send):
            label = dict(scope.get("headers", [])).get(b"x-test-view", b"").decode()
            consumer.set(label)
            try:
                await self.app(scope, receive, send)
            finally:
                if label == "hidden":
                    settled.set()

    def counted(ctx, conn, extra, **options):
        parts = read_snapshot(ctx, conn, extra, **options)
        with changed:
            counts[consumer.get()] += 1
            changed.notify_all()
        return parts

    app.add_middleware(IdentifyStream)
    monkeypatch.setattr(live, "snapshot", counted)
    monkeypatch.setattr(live, "STREAM_SECONDS", 60)
    server = ServerThread(app, "127.0.0.1", 0)
    server.start()
    port = server.server.servers[0].sockets[0].getsockname()[1]

    def open_view(label):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        connection.request("GET", "/events?view=1", headers={"X-Test-View": label})
        stream = connection.getresponse()
        assert stream.status == 200
        return connection, stream

    try:
        hidden, hidden_stream = open_view("hidden")
        visible, visible_stream = open_view("visible")
        with closing(visible), closing(visible_stream):
            with closing(hidden), closing(hidden_stream):
                assert hidden_stream.readline().startswith(b"retry:")
                with changed:
                    assert changed.wait_for(
                        lambda: min(counts["hidden"], counts["visible"]) >= 2, 5
                    )
            assert settled.wait(5)
            with changed:
                stopped, active = counts["hidden"], counts["visible"]
                assert changed.wait_for(lambda: counts["visible"] >= active + 4, 5)
                assert counts["hidden"] == stopped
            worker.step()
            saw_change = False
            while line := visible_stream.readline():
                if line.startswith(b"data:") and json.loads(line[5:]).get("state") == "running":
                    saw_change = True
                    break
            assert saw_change
            server.stop()
            visible_stream.read()  # EOF from Quit, without waiting for the socket timeout.
            assert not server.running
    finally:
        if server.running:
            server.stop()


def test_roster_and_coverage_commit_changes_status_event_and_fragment(setup):
    from kitshot.datasource.photos import PhotoIndex, PhotoScan
    from kitshot.persistence import photo_index

    client, worker = setup
    event_path = "/events?view=1&mode=status&once=1"

    def revision():
        value = client.get(event_path).json()["status"]["rev"]
        assert f'data-topic="status" data-rev="{value}"' in client.get("/").text
        return value

    with closing(db.connect(worker.db_path)) as writer:
        rev = revision()
        old = client.get("/status").context["counts"]
        writer.execute("UPDATE players SET youth_team=1 WHERE unique_id=1001")
        next_rev = revision()
        assert (
            next_rev != rev and client.get("/status").context["counts"]["youth"] == old["youth"] + 1
        )
        with db.transaction(writer):
            photo_index.store(
                writer, PhotoScan({"configs": {}}, PhotoIndex(frozenset({1001}), frozenset()))
            )
        assert revision() != next_rev and client.get("/status").context["counts"]["with_photo"] == 1
