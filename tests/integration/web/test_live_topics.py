"""Scoped initial HTML, SSE and fallback use the same committed fragment revision."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from dataclasses import replace
from unittest.mock import Mock

import anyio.lowlevel
import pytest
from anyio import CancelScope, run
from factories import DB_PERSON, RIVAL, player, snapshot, staff_member
from starlette.concurrency import run_in_threadpool
from starlette.requests import ClientDisconnect, Request
from support.config import write_config
from support.paths import ROOT, TESTS
from support.web import client_for

from kitshot.datasource import custom_kits
from kitshot.persistence import club_queries, db, review_seen
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings, set_override
from kitshot.pipeline.sync import run_sync
from kitshot.platform.procs import run_quiet
from kitshot.runtime.contracts import SyncStatus, WorkerStatus
from kitshot.setup.hardware import Hardware
from kitshot.web import live
from kitshot.web.context import AppContext
from kitshot.web.dependencies import AppDependencies, CardProbe
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.routes.live import (
    ClubStreamReader,
    ClubStreamResponse,
    StreamReader,
    create_router,
)


@pytest.fixture
def career(config_file):
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    with closing(db.connect(path)) as conn:
        run_sync(
            conn,
            snapshot([player(1001)], staff=[staff_member(3401, human=True)]),
            settings,
            save_file="career.fm",
        )
    return path


def parts(text):
    return {
        lines[0].removeprefix("event: "): json.loads(lines[1].removeprefix("data: "))
        for block in text.split("\n\n")
        if (lines := block.splitlines()) and lines[0].startswith("event: ")
    }


def compare_projections(ctx, conn):
    full = live.snapshot(ctx, conn, view=True)
    assert list(full) == ["status", "log", "pictures", "manager"]
    for mode in live.VIEW_MODES:
        scoped = live.snapshot(ctx, conn, mode=mode)
        status = dict(scoped["status"])
        if mode in ("status", "settings"):
            assert status.pop("selection_rev") == full["status"]["selection_rev"]
        if mode == "status":
            assert status["rev"] == full["status"]["rev"]
        status.pop("rev")
        assert status == {
            k: v for k, v in full["status"].items() if k not in ("rev", "selection_rev")
        }
        assert list(scoped) == (
            ["status", mode]
            if mode in ("manager", "log", "pictures", "club", "queue")
            else ["status"]
        )
        if mode in ("manager", "log", "pictures"):
            assert scoped[mode] == full[mode]
    return full


def test_scoped_common_fields_and_revisions_under_state_transitions(config_file):
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    ctx = AppContext(
        path, config_file, syncer=Mock(status=Mock(return_value=SyncStatus(error="private error")))
    )
    with closing(db.connect(path)) as conn:
        last = compare_projections(ctx, conn)
        assert last["status"]["career"] is None and last["status"]["sync_warn"]
        assert "private error" not in json.dumps(last)
        for staff in ([], [staff_member(3401, human=True)]):
            run_sync(conn, snapshot([player(1001)], staff=staff), settings, save_file="career.fm")
            last = compare_projections(ctx, conn)
        conn.execute("""INSERT INTO images(career_id, unique_id, version, reason, group_name, model,
            prompt, negative_prompt, seed, is_current, created_at) VALUES (1,3401,1,'initial','a',
            'model','private portrait prompt','',1,1,'today')""")
        drawn = compare_projections(ctx, conn)
        assert last["pictures"] != drawn["pictures"] and last["manager"] != drawn["manager"]
        conn.execute("UPDATE images SET is_current=0, restored_at='then'")
        restored = compare_projections(ctx, conn)
        assert drawn["pictures"] != restored["pictures"] and drawn["manager"] != restored["manager"]
        conn.execute("UPDATE jobs SET status='done' WHERE unique_id=3401")
        conn.execute("UPDATE images SET is_current=1, flagged_at='today'")
        flagged = compare_projections(ctx, conn)
        assert flagged["status"]["review"] == 1
        conn.execute("""INSERT INTO manager_studio(career_id,unique_id,gender,appearance_prompt,outfit_prompt,updated_at)
            VALUES(1,3401,'man','private role model','','edited')""")
        role = compare_projections(ctx, conn)
        assert role["manager"] != flagged["manager"] and role["pictures"] == flagged["pictures"]
        assert "private role model" not in json.dumps(role)
        conn.execute(
            """INSERT INTO settings_history(at,label,before,after) VALUES('now','edit','{}','{"staff.enabled":false}')"""
        )
        selected = compare_projections(ctx, conn)
        assert flagged["status"]["selection_rev"] != selected["status"]["selection_rev"]
        run_sync(conn, snapshot(career="two"), settings, save_file="other.fm")
        switched = compare_projections(ctx, conn)
        assert switched["status"]["career"] != selected["status"]["career"]


@pytest.mark.parametrize(
    ("path", "mode"),
    [
        ("/", "status"),
        ("/gallery", "pictures"),
        ("/log", "log"),
        ("/manager", "manager"),
        ("/settings", "settings"),
        ("/club", "club"),
        ("/players", "sidebar"),
        ("/review", "sidebar"),
    ],
)
def test_initial_and_stream_only_read_visible_topic(career, config_file, monkeypatch, path, mode):
    trace, side_calls, counts_calls = [], [], []
    connect = AppDependencies.connect

    def traced(deps):
        conn = connect(deps)
        conn.set_trace_callback(trace.append)
        return conn

    side, counts = live.sidebar, dashboard_reads.counts

    def see_side(*args, **kwargs):
        side_calls.append(1)
        return side(*args, **kwargs)

    def see_counts(*args, **kwargs):
        counts_calls.append(1)
        return counts(*args, **kwargs)

    monkeypatch.setattr(AppDependencies, "connect", traced)
    monkeypatch.setattr(live, "sidebar", see_side)
    monkeypatch.setattr(dashboard_reads, "counts", see_counts)
    monkeypatch.setattr(live, "TICK_SECONDS", 0.05)
    monkeypatch.setattr(live, "STREAM_SECONDS", 0.03)
    with client_for(config_file, career, token_path=None) as client:
        page = client.get(path)
        assert page.status_code == 200
        match = re.search(r'data-topic="([^"]+)" data-rev="([^"]+)"', page.text)
        if mode not in ("settings", "sidebar"):
            assert match and match[1] == mode
        assert len(side_calls) == 1
        assert any("TOTAL(id)" in q for q in trace) == (mode in ("status", "pictures"))
        assert any("SELECT p.unique_id, p.name, c.name" in q for q in trace) == (mode == "manager")
        for once in (False, True):
            trace.clear()
            side_calls.clear()
            counts_calls.clear()
            r = client.get(f"/events?view=1&mode={mode}" + ("&once=1" if once else ""))
            scoped = r.json() if once else parts(r.text)
            assert r.status_code == 200 and scoped["status"]["career"] == 1
            if match:
                assert scoped[mode]["rev"] == match[2]
            assert len(side_calls) == 1 and counts_calls == []
            assert sum("FROM players p INDEXED BY players_my_club" in q for q in trace) == int(
                mode == "club"
            )
            if mode == "club":
                assert not any(" AS old_kit" in q or " GROUP BY tab" in q for q in trace)
            assert (
                sum("SELECT id, finished_at, error, unsupported FROM sync_runs" in q for q in trace)
                == 1
            )
            assert sum("TOTAL(id)" in q for q in trace) == int(mode in ("pictures", "status"))
            assert sum("SELECT p.unique_id, p.name, c.name" in q for q in trace) == int(
                mode == "manager"
            )
            assert sum("FROM settings_history WHERE json_remove" in q for q in trace) == int(
                mode in ("settings", "status")
            )
        assert client.get("/events?mode=any-other-topic&once=1").status_code == 400


def test_club_stream_projects_only_after_invalidation(career, config_file, monkeypatch):
    settings = load_settings(defaults_path=config_file)
    deps = AppDependencies(AppContext(career, config_file))
    reader = ClubStreamReader(deps)
    trace = []
    opened = []
    connect = deps.connect

    def traced():
        conn = connect()
        opened.append(conn)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(deps, "connect", traced)

    def projections():
        return sum("FROM players p INDEXED BY players_my_club" in sql for sql in trace)

    def tick():
        parts = reader.read()
        assert len(opened) == 1 and not opened[0].in_transaction
        return parts

    def fallback(writer):
        return live.snapshot(deps.ctx, writer, mode="club")["club"]["rev"]

    try:
        with closing(db.connect(career)) as writer:
            # Explicit synthetic jobs make the count-neutral transition independent
            # of the configured cutoff or pre-existing automatic queue.
            writer.execute(
                "UPDATE jobs SET status='cancelled' WHERE unique_id IN (?,?)"
                " AND status IN ('queued','running')",
                (1001, DB_PERSON),
            )
            writer.executemany(
                """INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,
                    status,reason,created_at,updated_at)
                    VALUES(1,?,'initial','a',1,0,?,'synthetic','today','today')""",
                [(1001, "queued"), (DB_PERSON, "cancelled")],
            )
            first = tick()
            assert first["club"]["rev"] == fallback(writer)
            assert projections() == 1
            assert tick() == first
            assert tick() == first
            assert projections() == 1

            # The first read pins the committed snapshot. Commit after the
            # sidebar reads but before the version check. The next tick must
            # notice the commit even though the queue total did not change.
            sidebar = live.sidebar

            def commit_during_read(*args, **kwargs):
                side = sidebar(*args, **kwargs)
                with db.transaction(writer):
                    writer.execute(
                        "UPDATE jobs SET status='done' WHERE unique_id=1001 AND status='queued'"
                    )
                    writer.execute(
                        "UPDATE jobs SET status='queued' WHERE id=(SELECT MAX(id) FROM jobs WHERE unique_id=?)",
                        (DB_PERSON,),
                    )
                return side

            with monkeypatch.context() as patch:
                patch.setattr(live, "sidebar", commit_during_read)
                assert tick() == first
            assert projections() == 1
            second = tick()
            assert second["status"]["queued"] == first["status"]["queued"]
            assert second["club"]["rev"] != first["club"]["rev"]
            assert second["club"]["rev"] == fallback(writer)
            assert projections() == 2

            # An unrelated club changes the database version, but does not
            # produce a club event. The subsequent idle tick is cheap again.
            assert (
                writer.execute(
                    "UPDATE clubs SET name='Unrelated' WHERE club_id=?", (RIVAL,)
                ).rowcount
                == 1
            )
            assert tick() == second
            assert tick() == second
            assert projections() == 3

            custom_kits.custom_kits_path(career.parent).write_text(
                '{"format":1,"clubs":{}}', encoding="utf-8"
            )
            kit = tick()
            assert kit["club"]["rev"] != second["club"]["rev"]
            assert kit["club"]["rev"] == fallback(writer)
            assert projections() == 4

            run_sync(
                writer,
                snapshot([player(1002)], staff=[staff_member(3401, human=True)]),
                settings,
                save_file="career.fm",
            )
            synced = tick()
            assert synced["club"]["rev"] != kit["club"]["rev"]
            assert synced["club"]["rev"] == fallback(writer)
            members = {
                row[0]
                for row in club_queries.revision_rows(
                    writer, synced["status"]["career"], hide_abilities=False
                )
            }
            assert 1002 in members and 1001 not in members
            assert projections() == 5
            assert tick() == synced
            assert projections() == 5

            # A replaced path ends this request instead of reusing the old file
            # or comparing versions from different SQLite connections.
            monkeypatch.setattr(reader, "_identity", lambda: (0, 0))
            assert reader.read() is None
    finally:
        reader.close()
    assert reader.read() is None
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


@pytest.mark.parametrize("hide_default", [True, False])
def test_club_revision_abilities_follow_effective_setting(tmp_path, hide_default):
    config = write_config(tmp_path, hide_abilities=hide_default)
    settings = load_settings(defaults_path=config)
    ctx = AppContext(settings.paths.db_path, config)
    reader = ClubStreamReader(AppDependencies(ctx))
    try:
        with closing(db.connect(ctx.db_path)) as writer:
            run_sync(writer, snapshot([player(1001)]), settings, save_file="career.fm")

            def revision():
                effective = load_settings(writer, config)
                initial = live.club_revision(writer, load_career(writer), None, effective.values)
                fallback = live.snapshot(ctx, writer, mode="club")["club"]["rev"]
                streamed = reader.read()["club"]["rev"]
                assert initial == fallback == streamed
                return streamed

            def change_abilities(hide):
                for field in ("ca", "pa"):
                    before = revision()
                    with db.transaction(writer):
                        assert (
                            writer.execute(
                                f"UPDATE players SET {field}={field}+1 WHERE career_id=1 AND unique_id=1001"
                            ).rowcount
                            == 1
                        )
                    assert (revision() == before) == hide

            change_abilities(hide_default)
            before = revision()
            set_override(writer, "display.hide_abilities", not hide_default, config)
            assert revision() != before
            change_abilities(not hide_default)
    finally:
        reader.close()


def test_club_revision_ignores_unshown_reason_values_and_clock_changes(career, config_file):
    ctx = AppContext(career, config_file)
    with closing(db.connect(career)) as conn:
        set_override(conn, "display.hide_abilities", True, config_file)
        conn.execute(
            "UPDATE players SET why=? WHERE unique_id=1001",
            ('[{"code":"part_cut","part":"first_team","attr":"ca","value":80,"at":75}]',),
        )
        before = live.snapshot(ctx, conn, mode="club")["club"]
        conn.execute("UPDATE players SET why=json_set(why,'$[0].value',81) WHERE unique_id=1001")
        assert live.snapshot(ctx, conn, mode="club")["club"] == before
        conn.execute("UPDATE sync_runs SET finished_at='2099-01-01T00:00:00'")
        conn.execute("UPDATE jobs SET updated_at='2099-01-01T00:00:00'")
        assert live.snapshot(ctx, conn, mode="club")["club"] == before
        conn.execute(
            "UPDATE players SET why=? WHERE unique_id=1001",
            ('[{"code":"my_club_manual","part":"first_team"}]',),
        )
        assert live.snapshot(ctx, conn, mode="club")["club"] != before


def test_club_revision_tolerates_malformed_render(career, config_file):
    ctx = AppContext(career, config_file)
    with closing(db.connect(career)) as conn:
        conn.execute("""INSERT INTO images(career_id,unique_id,version,reason,group_name,
            model,prompt,negative_prompt,seed,is_current,created_at,render)
            VALUES(1,1001,1,'initial','a','model','','',42,1,'today',NULL)""")
        initial = live.snapshot(ctx, conn, mode="club")["club"]
        for malformed in ("broken JSON", "[]", "null"):
            conn.execute("UPDATE images SET render=?", (malformed,))
            assert live.snapshot(ctx, conn, mode="club")["club"] == initial
        conn.execute("UPDATE images SET render=?", ('{"kit_source":"fallback"}',))
        assert live.snapshot(ctx, conn, mode="club")["club"] != initial


def test_club_revision_tracks_completed_mask_and_card_inputs(career, config_file):
    ctx = AppContext(career, config_file)
    reader = ClubStreamReader(AppDependencies(ctx))
    try:
        with closing(db.connect(career)) as conn:
            image_id = conn.execute(
                """INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,
                    negative_prompt,seed,is_current,created_at,master_path)
                    VALUES(1,1001,1,'initial','a','model','','',42,1,'today','masters/p.png')
                    RETURNING id"""
            ).fetchone()[0]

            def revision():
                effective = load_settings(conn, config_file)
                initial = live.club_revision(conn, load_career(conn), None, effective.values)
                assert initial == live.snapshot(ctx, conn, mode="club")["club"]["rev"]
                assert initial == reader.read()["club"]["rev"]
                return initial

            set_override(conn, "picture.background", "cutout", config_file)
            before = revision()
            conn.execute(
                "INSERT INTO image_masks(image_id,master_path,model,status)"
                " VALUES(?,'masters/p.png','birefnet_lite_matting','running')",
                (image_id,),
            )
            assert revision() == before
            conn.execute(
                "UPDATE image_masks SET status='done',revision=revision+1,mask_path='masks/p.png'"
                " WHERE image_id=?",
                (image_id,),
            )
            assert revision() != before
            set_override(conn, "picture.background", "gunzo", config_file)
            before = revision()
            conn.execute(
                "UPDATE images SET render=? WHERE id=?",
                ('{"card_style":"legacy_bordered"}', image_id),
            )
            assert revision() != before
    finally:
        reader.close()


@pytest.mark.parametrize("mode", ["club", "status"])
@pytest.mark.parametrize("end", ["normal", "send-error", "cancel", "read-error"])
def test_scoped_stream_closes_connection_on_exit(career, config_file, end, mode, monkeypatch):
    deps = AppDependencies(AppContext(career, config_file))
    reader = ClubStreamReader(deps) if mode == "club" else StreamReader(deps, mode, False)
    opened = []

    if end == "read-error":

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic read failure")

        monkeypatch.setattr(live, "club_revision" if mode == "club" else "dashboard_revision", fail)

    async def content():
        try:
            await run_in_threadpool(reader.read)
        finally:
            opened.append(reader.conn)
            assert not reader.conn.in_transaction
        yield "data: ready\n\n"

    async def scenario():
        async def receive():
            raise AssertionError("ASGI 2.4 does not listen for disconnects")

        with CancelScope() as scope:

            async def send(message):
                if message["type"] == "http.response.body":
                    if end == "send-error":
                        raise OSError("synthetic disconnect")
                    if end == "cancel":
                        scope.cancel()
                        await anyio.lowlevel.checkpoint()

            response = ClubStreamResponse(content(), reader)
            await response({"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)

    if end == "send-error":
        with pytest.raises(ClientDisconnect):
            run(scenario)
    elif end == "read-error":
        with pytest.raises(RuntimeError, match="synthetic read failure"):
            run(scenario)
    else:
        run(scenario)
    assert reader.closed and reader.conn is None
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")


@pytest.mark.parametrize("view", [False, True])
def test_status_stream_matches_fresh_reads_and_owns_connections(config_file, monkeypatch, view):
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    deps = AppDependencies(AppContext(path, config_file))
    opened, trace = [], []
    connect = deps.connect

    def traced():
        conn = connect()
        opened.append(conn)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(deps, "connect", traced)
    first, second = (StreamReader(deps, "status", view) for _ in range(2))
    ticks = 0

    def tick():
        nonlocal ticks
        # Replay the original per-tick open and snapshot in a fresh connection.
        with closing(connect()) as fresh, fresh:
            fresh.execute("BEGIN")
            expected = live.snapshot(deps.ctx, fresh, deps.live_extra(), mode="status", view=view)
            expected["status"]["portrait_instance"] = deps.thumbnail_namespace
        start = len(trace)
        assert first.read() == second.read() == expected
        ticks += 2
        assert len(opened) == 2 and opened[0] is not opened[1]
        assert all(not conn.in_transaction for conn in opened)
        statements = trace[start:]
        assert statements.count("PRAGMA user_version") == 2
        assert statements.count("PRAGMA journal_mode") == 2
        assert sum("TOTAL(id)" in sql for sql in statements) == 2
        for start in (i for i, sql in enumerate(statements) if sql == "BEGIN"):
            assert statements[start + 1 : start + 3] == [
                "PRAGMA user_version",
                "PRAGMA journal_mode",
            ]
        return expected["status"]

    try:
        with closing(db.connect(path)) as writer:
            empty = tick()
            assert empty["career"] is None and empty["review"] == 0
            assert tick() == empty
            run_sync(writer, snapshot([player(1001)]), settings, save_file="career.fm")
            active = tick()
            assert active["career"] == 1 and active["rev"] != empty["rev"]
            with db.transaction(writer):
                writer.execute("UPDATE jobs SET status='done' WHERE unique_id=1001")
                image_id = writer.execute(
                    """INSERT INTO images(career_id,unique_id,version,reason,group_name,model,
                       prompt,negative_prompt,seed,is_current,created_at,flagged_at)
                       VALUES(1,1001,1,'initial','a','model','','',42,1,'today','first')
                       RETURNING id"""
                ).fetchone()[0]
                # A busy writer must leave both readers on the last committed snapshot.
                assert tick() == active
            flagged = tick()
            assert flagged["review"] == 1 and flagged["rev"] != active["rev"]
            with db.transaction(writer):
                review_seen.mark_seen(writer, 1, [f"flag:{image_id}:first"])
            seen = tick()
            assert seen["review"] == 0
            writer.execute("UPDATE images SET flagged_at='again' WHERE id=?", (image_id,))
            assert tick()["review"] == 1
            writer.execute("UPDATE images SET is_current=0, restored_at='then'")
            restored = tick()
            assert restored["review"] == 0 and restored["rev"] != flagged["rev"]
            writer.execute(
                """INSERT INTO settings_history(at,label,before,after)
                   VALUES('now','edit','{}','{"staff.enabled":false}')"""
            )
            selected = tick()
            assert selected["selection_rev"] != restored["selection_rev"]
            run_sync(writer, snapshot(career="two"), settings, save_file="other.fm")
            switched = tick()
            assert switched["career"] != selected["career"]
            assert ticks == 20
            assert len(opened) == 2
            # Closing one request does not close or invalidate the other.
            first.close()
            assert first.read() is None
            assert second.read()["status"] == switched
    finally:
        first.close()
        second.close()
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


@pytest.mark.parametrize("failure", ["missing", "replaced", "during-read", "schema", "wal"])
def test_status_stream_rejects_invalid_database_before_emitting(
    career, config_file, monkeypatch, failure
):
    deps = AppDependencies(AppContext(career, config_file))
    reader = StreamReader(deps, "status", True)
    try:
        assert reader.read() is not None
        conn = reader.conn
        assert conn is not None
        trace = []
        conn.set_trace_callback(trace.append)
        if failure == "schema":
            with closing(db.connect(career)) as writer:
                writer.execute(f"PRAGMA user_version={db.LATEST_VERSION + 1}")
        elif failure == "wal":
            # SQLite refuses a live journal-mode change while another connection
            # holds WAL. Simulate a connection reporting a non-WAL database.
            with closing(sqlite3.connect(":memory:", isolation_level=None)) as other:
                other.execute(f"PRAGMA user_version={db.LATEST_VERSION}")
                other.set_trace_callback(trace.append)
                reader.conn = other
                assert reader.read() is None and not other.in_transaction
            reader.conn = conn
        elif failure == "during-read":
            with monkeypatch.context() as patch:
                patch.setattr(reader, "_identity", Mock(side_effect=[reader.identity, (0, 0)]))
                assert reader.read() is None
            assert any("TOTAL(id)" in sql for sql in trace)
        else:
            monkeypatch.setattr(
                reader, "_identity", lambda: None if failure == "missing" else (0, 0)
            )
        if failure not in ("wal", "during-read"):
            assert reader.read() is None
        assert not conn.in_transaction
        if failure != "during-read":
            assert not any("TOTAL(id)" in sql for sql in trace)
    finally:
        reader.close()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    if failure == "schema":
        replacement = StreamReader(deps, "status", True)
        try:
            assert replacement.read() is None
            assert replacement.conn is None
        finally:
            replacement.close()
        with closing(sqlite3.connect(career, isolation_level=None)) as writer:
            assert db.schema_version(writer) == db.LATEST_VERSION + 1
            writer.execute(f"PRAGMA user_version={db.LATEST_VERSION}")
        recovered = StreamReader(deps, "status", True)
        try:
            assert recovered.read() is not None
        finally:
            recovered.close()


@pytest.mark.parametrize("missing", [True, False])
def test_status_stream_checks_identity_on_open(career, config_file, monkeypatch, missing):
    deps = AppDependencies(AppContext(career, config_file))
    reader = StreamReader(deps, "status", True)
    trace = []
    opened = []
    connect = deps.connect

    def traced():
        conn = connect()
        opened.append(conn)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(deps, "connect", traced)
    identity = reader._identity()
    monkeypatch.setattr(
        reader, "_identity", Mock(side_effect=[None] if missing else [identity, (0, 0)])
    )
    try:
        assert reader.read() is None
        assert len(opened) == (0 if missing else 1)
        assert trace == []
    finally:
        reader.close()
    for conn in opened:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


@pytest.mark.parametrize("mode", ["status", None, "pictures"])
def test_stream_endpoint_keeps_event_order_and_closes_direct_iterator(
    career, config_file, monkeypatch, mode
):
    deps = AppDependencies(AppContext(career, config_file))
    endpoint = create_router(deps).routes[0].endpoint
    opened = []
    connect = deps.connect

    def tracked():
        conn = connect()
        opened.append(conn)
        return conn

    monkeypatch.setattr(deps, "connect", tracked)
    monkeypatch.setattr(live, "TICK_SECONDS", 0)
    monkeypatch.setattr(live, "PING_SECONDS", float("inf"))

    async def scenario(writer):
        request = Request({"type": "http", "headers": [], "query_string": b""})
        checks = 0

        async def disconnect():
            nonlocal checks
            checks += 1
            if checks == 3:
                writer.execute(
                    "UPDATE sync_runs SET error='synthetic warning', finished_at='2030-01-01'"
                )
            return checks == 4

        request.is_disconnected = disconnect
        response = await endpoint(request, mode=mode, view=False)
        messages = [message async for message in response.body_iterator]
        assert checks == 4
        initial_topics = (
            ["status", "log", "pictures", "manager"]
            if mode is None
            else ["status"]
            if mode == "status"
            else ["status", "pictures"]
        )
        topics = [message.splitlines()[0] for message in messages[1:]]
        assert messages[0].startswith("retry:")
        assert topics == [f"event: {topic}" for topic in initial_topics] + (
            ["event: status", "event: log"] if mode is None else ["event: status"]
        )
        assert parts("".join(messages))["status"]["sync_warn"]
        # One translator connection plus either one stream connection or three fresh reads.
        assert len(opened) == (2 if mode == "status" else 4)
        for conn in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")
        opened.clear()
        fallback = await endpoint(request, mode=mode, view=False, once=True)
        assert json.loads(fallback.body) == parts("".join(messages))
        assert len(opened) == 2
        for conn in opened:
            with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                conn.execute("SELECT 1")

    with closing(db.connect(career)) as writer:
        run(scenario, writer)


def test_edits_between_render_and_subscribe_are_not_lost(career, config_file):
    settings = load_settings(defaults_path=config_file)
    with (
        client_for(config_file, career, token_path=None) as client,
        closing(db.connect(career)) as writer,
    ):

        def render(path):
            return re.search(r'data-topic="([^"]+)" data-rev="([^"]+)"', client.get(path).text)[2]

        def read(mode):
            return client.get("/events", params={"mode": mode, "once": 1, "view": 1}).json()

        gallery = render("/gallery")
        assert client.get("/gallery/part").headers["X-View-Career"] == "1"
        manager = render("/manager")
        with db.transaction(writer):
            writer.execute("UPDATE jobs SET status='done' WHERE unique_id=3401")
            writer.execute("""INSERT INTO images(career_id,unique_id,version,reason,group_name,
                model,prompt,negative_prompt,seed,is_current,created_at,flagged_at)
                VALUES(1,3401,1,'initial','a','model','private portrait','','42',1,'today','review')""")
        after_draw = read("pictures")
        assert after_draw["pictures"]["rev"] != gallery and after_draw["status"]["review"] == 1
        assert read("manager")["manager"]["rev"] != manager
        gallery, manager = render("/gallery"), render("/manager")
        writer.execute("""INSERT INTO manager_studio(career_id,unique_id,gender,appearance_prompt,outfit_prompt,updated_at)
            VALUES(1,3401,'man','private reference','','edited')""")
        updated = read("manager")
        assert updated["manager"]["rev"] != manager and "private reference" not in json.dumps(
            updated
        )
        assert read("pictures")["pictures"]["rev"] == gallery
        writer.execute("UPDATE images SET is_current=0, restored_at='restored'")
        assert read("pictures")["pictures"]["rev"] != gallery
        prior = read("sidebar")["status"]["career"]
        run_sync(writer, snapshot(career="new"), settings, save_file="other.fm")
        switched = read("log")["status"]["career"]
        assert switched != prior
        assert client.get("/gallery/part").headers["X-View-Career"] == str(switched)


def test_fast_card_probe_completion_reaches_legacy_and_scoped_dashboard(config_file, monkeypatch):
    settings = load_settings(defaults_path=config_file)
    # Make completion between guide construction and the end of the render deterministic.
    monkeypatch.setattr(CardProbe, "start", lambda probe: probe.get())
    with client_for(
        config_file,
        settings.paths.db_path,
        hardware=lambda: Hardware("test card", 16 * 1024**3),
        token_path=None,
    ) as client:

        def revision():
            return re.search(r'data-topic="status" data-rev="([^"]+)"', client.get("/").text)[1]

        first = revision()
        legacy = client.get("/events?view=1&once=1").json()["status"]["rev"]
        scoped = client.get("/events?view=1&mode=status&once=1").json()["status"]["rev"]
        assert first != scoped
        assert legacy == scoped == revision()


def test_browser_subscription_modes_and_reconciliation():
    run_quiet(
        ["node", str(TESTS / "integration/web/live_topics.cjs")], cwd=ROOT, check=True, timeout=30
    )


def test_manager_card_updates_and_read_recovery():
    run_quiet(
        ["node", str(TESTS / "integration/web/manager_card_updates.cjs")],
        cwd=ROOT,
        check=True,
        timeout=30,
    )


def test_dashboard_revision_tracks_publication_alone(career, config_file):
    from kitshot.persistence import publication

    ctx = AppContext(career, config_file)
    with closing(db.connect(career)) as conn:

        def revision():
            return live.snapshot(ctx, conn, mode="status")["status"]["rev"]

        active = load_career(conn)
        publication.finish(conn)
        baseline = revision()
        publication.mark_pending(conn)
        assert revision() != baseline
        publication.finish(conn)
        assert revision() == baseline
        publication.mark_worker_due(conn, active.id)
        assert revision() != baseline
        generation = publication.worker_generation(conn, active.id)
        publication.clear_worker_due(conn, active.id, generation)
        assert revision() == baseline


def test_queue_topic_tracks_same_second_priority_and_worker_changes(career, config_file):
    worker = WorkerStatus(
        state="idle",
        detail="",
        current=None,
        paused=False,
        gpu_fault=False,
        generate_now=False,
        models_loaded=False,
        done=0,
        failed=0,
        last_error=None,
        log=(),
    )
    control = Mock(status=Mock(return_value=worker))
    ctx = AppContext(career, config_file, worker=control)
    with closing(db.connect(career)) as conn:
        original = live.snapshot(ctx, conn, mode="queue")
        assert list(original) == ["status", "queue"]
        conn.execute("UPDATE jobs SET rank=rank-1, revision=revision+1 WHERE status='queued'")
        moved = live.snapshot(ctx, conn, mode="queue")
        assert original["queue"] != moved["queue"]
        assert original["status"] == moved["status"]
        control.status.return_value = replace(worker, resident_model="synthetic")
        resident = live.snapshot(ctx, conn, mode="queue")
        assert moved["queue"] != resident["queue"]
        set_override(conn, "display.hide_abilities", False, defaults_path=config_file)
        assert live.snapshot(ctx, conn, mode="queue")["queue"] != resident["queue"]
        for key, value in (
            ("schedule.auto_groups", ["a"]),
            ("schedule.generate_while_fm_running", True),
        ):
            before = live.snapshot(ctx, conn, mode="queue")
            set_override(conn, key, value, defaults_path=config_file)
            after = live.snapshot(ctx, conn, mode="queue")
            assert after["queue"] != before["queue"]
            assert after["status"] == before["status"]
        conn.execute("UPDATE sync_runs SET finished_at='2030-01-01'")
        assert live.snapshot(ctx, conn, mode="queue")["queue"] != after["queue"]
    reader = StreamReader(AppDependencies(ctx), "queue", True)
    try:
        assert list(reader.read()) == ["status", "queue"]
    finally:
        reader.close()


@pytest.mark.parametrize("mode", ["status", "queue"])
def test_active_jobs_revision_cache_tracks_commits_and_worker(
    career, config_file, monkeypatch, mode
):
    worker = WorkerStatus(
        state="idle",
        detail="",
        current=None,
        paused=False,
        gpu_fault=False,
        generate_now=False,
        models_loaded=False,
        done=0,
        failed=0,
        last_error=None,
        log=(),
    )
    control = Mock(status=Mock(return_value=worker))
    ctx = AppContext(career, config_file, worker=control)
    deps = AppDependencies(ctx)
    reader = StreamReader(deps, mode, True)
    trace = []
    opened = []
    connect = deps.connect

    def traced():
        conn = connect()
        opened.append(conn)
        conn.set_trace_callback(trace.append)
        return conn

    monkeypatch.setattr(deps, "connect", traced)

    def scans():
        return sum("SELECT j.id, j.unique_id, j.status, j.manual" in sql for sql in trace)

    def tick():
        result = reader.read()
        assert len(opened) == 1 and not opened[0].in_transaction
        with closing(connect()) as fresh, fresh:
            fresh.execute("BEGIN")
            expected = live.snapshot(
                ctx, fresh, deps.live_extra() if mode == "status" else None, mode=mode, view=True
            )
            expected[mode]["portrait_instance"] = deps.thumbnail_namespace
        assert result == expected
        return result

    try:
        with closing(db.connect(career)) as writer:
            baseline = tick()
            assert scans() == 1
            assert opened[0].execute("PRAGMA query_only").fetchone()[0] == 1
            assert tick() == baseline
            assert scans() == 1

            control.status.return_value = replace(worker, resident_model="synthetic")
            resident = tick()
            assert resident[mode]["rev"] != baseline[mode]["rev"]
            assert scans() == 1

            # A commit after the snapshot is pinned must be observed on the next tick.
            sidebar = live.sidebar

            def commit_during_read(*args, **kwargs):
                side = sidebar(*args, **kwargs)
                assert (
                    writer.execute(
                        "UPDATE jobs SET rank=rank-1, revision=revision+1 WHERE status='queued'"
                    ).rowcount
                    > 0
                )
                return side

            with monkeypatch.context() as patch:
                patch.setattr(live, "sidebar", commit_during_read)
                assert reader.read() == resident
            assert scans() == 1
            moved = tick()
            assert moved[mode]["rev"] != resident[mode]["rev"]
            assert scans() == 2
            assert tick() == moved
            assert scans() == 2

            # A new reader gets its own cache, even with the same dependencies.
            other = StreamReader(deps, mode, True)
            try:
                assert other.read() == moved
                assert len(opened) == 2 and scans() == 3
            finally:
                other.close()
    finally:
        reader.close()
