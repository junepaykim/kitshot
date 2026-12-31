"""Scoped initial HTML, SSE and fallback use the same committed fragment revision."""

from __future__ import annotations

import json
import re
from contextlib import closing
from unittest.mock import Mock

import pytest
from factories import player, snapshot, staff_member
from support.paths import ROOT, TESTS
from support.web import client_for

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.platform.procs import run_quiet
from kitshot.runtime.contracts import SyncStatus
from kitshot.setup.hardware import Hardware
from kitshot.web import live, queries
from kitshot.web.context import AppContext
from kitshot.web.dependencies import AppDependencies, CardProbe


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
            ["status", mode] if mode in ("manager", "log", "pictures") else ["status"]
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
        ("/club", "sidebar"),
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

    side, counts = live.sidebar, queries.counts

    def see_side(*args, **kwargs):
        side_calls.append(1)
        return side(*args, **kwargs)

    def see_counts(*args, **kwargs):
        counts_calls.append(1)
        return counts(*args, **kwargs)

    monkeypatch.setattr(AppDependencies, "connect", traced)
    monkeypatch.setattr(live, "sidebar", see_side)
    monkeypatch.setattr(queries, "counts", see_counts)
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
