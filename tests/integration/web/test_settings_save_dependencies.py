"""Sparse autosave feedback against the real form, database and freshly rendered settings."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from html import unescape
from pathlib import Path

import pytest
from factories import ABROAD, NEWGEN, RIVAL, RIVAL_2, media_person, player, snapshot, staff_member
from fastapi.testclient import TestClient
from jinja2 import Environment
from support.config import write_config
from support.web import autosave, client_for

from kitshot.persistence import db, publication
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.web import settings_feedback, settings_panels, settings_view
from kitshot.web.context import AppContext
from kitshot.web.dependencies import AppDependencies
from kitshot.web.routes import settings as routes

ADV = {"X-Settings-View": "advanced"}
BASIC = {"X-Settings-View": "basic"}


def career(config: Path, *, extra: int = 0) -> Path:
    database = load_settings(defaults_path=config).paths.db_path
    records = [
        player(NEWGEN + i, ca=60 + 10 * i, pa=100 + 10 * i, club_id=(RIVAL, RIVAL_2)[i % 2])
        for i in range(10)
    ]
    records += [player(40000 + i, club_id=ABROAD) for i in range(extra)]
    with closing(db.connect(database)) as conn:
        run_sync(
            conn,
            snapshot(records, staff=[staff_member(3000, age=30)], media=[media_person(3100)]),
            load_settings(conn, config),
            save_file="fixture.fm",
        )
        publication.finish(conn)
    return database


@pytest.fixture
def client(config_file: Path) -> Iterator[TestClient]:
    with client_for(config_file, career(config_file)) as c:
        yield c


def revision(html: str) -> str:
    return re.search(r'data-selection-rev="([^"]+)"', html)[1]


@pytest.mark.parametrize("size", [0, 3000])
def test_unrelated_edits_do_constant_feedback_work(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, size: int
) -> None:
    database = career(config_file, extra=size)
    with client_for(config_file, database) as c:
        stamp = revision(c.get("/settings/basic").text)
        sql = []
        templates = []
        connect = AppDependencies.connect
        get_template = Environment.get_template

        def trace(deps):
            conn = connect(deps)
            conn.set_trace_callback(sql.append)
            return conn

        def observe(env, name, *args, **kwargs):
            templates.append(name)
            return get_template(env, name, *args, **kwargs)

        def unrelated(*args, **kwargs):
            pytest.fail("unrelated autosave entered a roster or model feedback builder")

        monkeypatch.setattr(AppDependencies, "connect", trace)
        monkeypatch.setattr(Environment, "get_template", observe)
        for name in ("age_columns", "cutoff_view", "tier_summary", "storage_view"):
            monkeypatch.setattr(settings_feedback, name, unrelated)
        monkeypatch.setattr(settings_panels, "cutout_context", unrelated)
        monkeypatch.setattr(AppContext, "inspect_models", unrelated)
        monkeypatch.setattr(AppContext, "setup", unrelated)
        for key, v, view in (
            ("display.theme", "dark", BASIC),
            ("style.palette_mode", "free", BASIC),
            ("render.vae_tiling", "on", BASIC),
            ("schedule.poll_seconds", "61", ADV),
        ):
            sql.clear()
            templates.clear()
            d = autosave(c, headers={**view, "X-Settings-Selection": stamp}, **{key: v})
            assert d["ok"] and d["changed"] and d["can_undo"] and not d["can_redo"]
            assert d["selection_before"] == stamp
            stamp = d["selection_rev"]
            assert d["reload"] == (key == "display.theme")
            assert d["parts"] == d["effective"] == {}
            assert ("_settings_history.html" in templates) == (view == ADV)
            assert ("history_html" in d) == (view == ADV)
            assert not any(
                re.search(r"\b(players|jobs|images|league_stats|traits)\b", q, re.IGNORECASE)
                for q in sql
            )
        d = autosave(c, headers=ADV, **{"schedule.poll_seconds": "61"})
        assert d["ok"] and not d["changed"] and "history_html" not in d
        assert d["parts"] == d["effective"] == {} and d["can_undo"]


def effective(page: str) -> dict[str, str]:
    return dict(re.findall(r'data-effective="([^"]+)">([^<]*)<', unescape(page)))


def tier_counts(markup: str) -> list[int]:
    body = markup.split("data-tier-numbers", 1)[1].split("<template", 1)[0]
    return [int(n.replace(",", "")) for n in re.findall(r"<strong>([0-9,]+)</strong>", body)]


def scope_previews(markup: str) -> list[str]:
    previews = re.findall(r'<template data-scope-preview="[^"]+">.*?</template>', markup, re.DOTALL)
    assert previews
    return previews


def test_sparse_feedback_matches_fresh_mounted_panels(client: TestClient) -> None:
    page = client.get("/settings/advanced").text
    changes = [
        {"my_club.round_eyes": "0.3"},
        {"eligibility.football": "all"},
        {"groups.a.candidates": "4"},
        {"newgen.fallback_min_unique_id": "2002000001"},
        {"cutoffs.share.c_ca": "40"},
        {"cutoffs.scope": "my_club"},
        {"preset.reach": "more"},
        {"preset.quality": "low_6gb"},
        {"render.tagger_keep_on_gpu": "on"},
        {"preset.quality": "high"},
        {"age.staff.mode": "manual"},
        {"shift.age.staff": "1"},
        {"cutoffs.mode": "manual"},
        {"display.hide_abilities": "on"},
        {"cutoffs.mode": "auto"},
        {"style.model": "realvis", "staff.enabled": ""},
        {"media.journalists": "", "cutoffs.everywhere.a_ca": "173", "age.staff.W03": "27"},
        {"cutoffs.everywhere.a_ca": "173"},
    ]
    for fields in changes:
        previous = page
        d = autosave(client, headers={**ADV, "X-Settings-Selection": revision(page)}, **fields)
        assert d["ok"], d
        page = client.get("/settings/advanced").text
        assert revision(page) == d["selection_rev"]
        updated = effective(previous) | d["effective"]
        assert all(updated.get(key) == text for key, text in effective(page).items())
        before_counts = tier_counts(previous)
        counts = tier_counts(page)
        tier = d["parts"].get("tier-summary")
        if tier is None:
            assert counts == before_counts
            assert d["selection_before"] == revision(previous)
            assert scope_previews(previous) == scope_previews(page)
        else:
            assert tier_counts(tier) == counts
            if counts != before_counts:
                for before, after in zip(before_counts, counts, strict=True):
                    if before != after:
                        assert (
                            f'<span class="muted">{before}</span> → <strong>{after}</strong>'
                            in tier
                        )
            assert scope_previews(tier) == scope_previews(page)
        for name, pattern in (
            ("everywhere-summary", r'<summary data-part="everywhere-summary">(.*?)</summary>'),
            ("role-model-status", r'<div data-part="role-model-status"[^>]*>(.*?)</div>'),
        ):
            assert (
                d["parts"].get(name, re.search(pattern, previous, re.DOTALL)[1])
                == re.search(pattern, page, re.DOTALL)[1]
            )
        if "age.staff.mode" in fields:
            assert d["reload"] and d["fields"]["age.staff.W03"]["value"] == 29
        if "shift.age.staff" in fields:
            assert d["fields"]["age.staff.W03"]["value"] == 30
            assert all(key.startswith("ages.staff.") for key in d["effective"])
        if "display.hide_abilities" in fields:
            assert "CA/PA hidden" in d["effective"].values()
        if "preset.quality" in fields:
            assert d["parts"] == d["effective"] == {}
            assert d["presets"]["quality"] == fields["preset.quality"]
    assert not d["changed"] and d["parts"] == d["effective"] == {}


def test_basic_and_lazy_only_refresh_owned_feedback(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_storage(*args, **kwargs):
        pytest.fail("unmounted Storage queried")

    monkeypatch.setattr(settings_feedback, "storage_view", no_storage)
    d = autosave(
        client,
        headers=BASIC,
        **{
            "preset.reach": "more",
            "style.staff_model": "realvis",
            "style.journalist_model": "animagine",
        },
    )
    assert set(d["parts"]) == {"tier-summary", "role-model-status"} and d["effective"] == {}
    assert "history_html" not in d and d["can_undo"]
    d = autosave(
        client,
        headers={**ADV, "X-Settings-Panels": "cutoffs,targets"},
        **{"style.staff_model": "zimage_turbo", "media.journalists": ""},
    )
    assert set(d["parts"]) == {"tier-summary"}
    assert "history_html" in d and d["fields"]["media.journalists"]["value"] is False
    quality = client.get("/settings/advanced/panels/quality").text
    for role, value in (("staff", "zimage_turbo"), ("journalist", "animagine")):
        assert re.findall(
            rf'<input type="radio" name="style\.{role}_model" value="(\w+)"[^>]*\bchecked\b',
            quality,
        ) == [value]
    assert 'data-role-model-target="media.journalists">' in quality
    d = autosave(
        client, headers={**ADV, "X-Settings-Panels": "unknown"}, **{"style.staff_model": "same"}
    )
    assert d["ok"] and "role-model-status" in d["parts"]


def test_stale_and_missing_hints_are_response_only(client: TestClient) -> None:
    initial = client.get("/settings/advanced?panels=1").text
    old = revision(initial)
    first = autosave(client, headers=ADV, **{"cutoffs.scope": "my_club"})
    d = autosave(
        client, headers={**BASIC, "X-Settings-Selection": old}, **{"style.palette_mode": "free"}
    )
    assert d["ok"] and d["reload"] and d["fields"]["style.palette_mode"]["value"] == "free"
    assert "selection_before" not in d
    d = autosave(
        client, headers={**ADV, "X-Settings-History": "0-0"}, **{"schedule.poll_seconds": "61"}
    )
    assert d["changed"] and d["reload"]
    legacy = autosave(client, **{"cutoffs.scope": "all"})
    assert "history_html" in legacy and legacy["effective"] and "tier-summary" in legacy["parts"]
    assert first["can_undo"] and legacy["can_undo"]


def test_unknown_feedback_dependency_refreshes_all_views() -> None:
    f = settings_view.affected_feedback({"new_feature.choice"}, moved=False)
    assert f.tiers and f.cutoffs and f.everywhere and f.roles and f.storage
    assert f.age_tables == settings_view.TABLES


def state(database: Path) -> tuple:
    with closing(db.connect(database)) as conn:
        return (
            [tuple(r) for r in conn.execute("SELECT key,value FROM settings ORDER BY key")],
            [
                tuple(r)
                for r in conn.execute(
                    "SELECT id,label,before,after,report,undone FROM settings_history ORDER BY id"
                )
            ],
            [tuple(r) for r in conn.execute("SELECT * FROM settings_history_values ORDER BY id")],
            [
                tuple(r)
                for r in conn.execute(
                    "SELECT unique_id,group_name,tracked FROM players ORDER BY unique_id"
                )
            ],
            [
                tuple(r)
                for r in conn.execute(
                    "SELECT unique_id,kind,group_name,status,reason,revision FROM jobs ORDER BY id"
                )
            ],
            publication.pending(conn),
        )


def test_mutations_match_no_script_and_invalid_requests_are_atomic(tmp_path: Path) -> None:
    for path in (tmp_path / "normal", tmp_path / "sparse"):
        path.mkdir()
    cf1, cf2 = (write_config(tmp_path / name) for name in ("normal", "sparse"))
    db1, db2 = career(cf1), career(cf2)
    with client_for(cf1, db1) as normal, client_for(cf2, db2) as sparse:
        for fields in (
            {"preset.reach": "more"},
            {"render.tagger_keep_on_gpu": ""},
            {"preset.quality": "low_6gb"},
            {"cutoffs.my_club.first_team": "-", "picture.background": "cutout"},
            {"display.language": "ko"},
        ):
            resp = normal.post(
                "/settings", data={"action": "apply-some", "next": "/settings/advanced", **fields}
            )
            assert resp.status_code == 303
            result = autosave(sparse, headers=BASIC, **fields)
            assert result["ok"] and result["changed"], (fields, result)
            assert state(db1) == state(db2)
            if "picture.background" in fields:
                assert state(db2)[-1]
            if "display.language" in fields:
                assert result["reload"] and "저장" in result["message"]
        for action in ("undo", "redo", "defaults"):
            for c in (normal, sparse):
                assert c.post("/settings", data={"action": action}).status_code == 303
            assert state(db1) == state(db2)
        before = state(db2)
        for fields in (
            {"style.model": "realvis", "age.staff.end": "32"},
            {"cutoffs.share.c_ca": "bad"},
            {"preset.quality": "invalid"},
            {"shift.age.staff": "invalid"},
        ):
            assert not autosave(sparse, headers=BASIC, **fields)["ok"]
        for header in ({"Origin": "https://other.invalid"}, {"X-CSRF-Token": "incorrect"}):
            resp = sparse.post(
                "/settings/save", data={"display.theme": "dark"}, headers={**BASIC, **header}
            )
            assert resp.status_code == 403
        assert state(db2) == before


def test_concurrent_selection_commit_cannot_bless_cached_previews(
    client: TestClient, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initial = revision(client.get("/settings/basic").text)
    save = routes.settings_history.save
    database = load_settings(defaults_path=config_file).paths.db_path

    def concurrent_save(*args, **kwargs):
        # A second window commits after the route checked our original revision.
        with closing(db.connect(database)) as other:
            save(other, {"cutoffs.scope": "my_club"}, defaults_path=config_file)
        return save(*args, **kwargs)

    monkeypatch.setattr(routes.settings_history, "save", concurrent_save)
    saved = autosave(
        client, headers={**BASIC, "X-Settings-Selection": initial}, **{"style.palette_mode": "free"}
    )
    assert saved["ok"] and saved["changed"] and saved["reload"]
    assert saved["parts"] == {} and "selection_before" not in saved
    page = client.get("/settings/basic").text
    assert saved["selection_rev"] == revision(page) != initial
    assert re.search(r'name="cutoffs.scope" value="my_club"[^>]* checked', page)


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("edit", ["worker", "scope", "sync", "career", "undo"])
def test_save_distinguishes_worker_writes_from_changes_to_the_displayed_view(
    client: TestClient, config_file: Path, monkeypatch: pytest.MonkeyPatch, when: str, edit: str
) -> None:
    save = routes.settings_history.save
    database = load_settings(defaults_path=config_file).paths.db_path
    assert autosave(client, headers=BASIC, **{"groups.a.candidates": "4"})["changed"]
    initial = revision(client.get("/settings/basic").text)

    def other_commit():
        with closing(db.connect(database)) as conn:
            if edit == "worker":
                assert (
                    conn.execute(
                        "UPDATE jobs SET revision=revision+1 WHERE id=(SELECT MIN(id) FROM jobs)"
                    ).rowcount
                    == 1
                )
            elif edit == "scope":
                save(conn, {"cutoffs.scope": "my_club"}, defaults_path=config_file)
            elif edit == "sync":
                conn.execute(
                    "INSERT INTO sync_runs(career_id,started_at,finished_at,save_file) "
                    "VALUES(1,'today','later','fixture.fm')"
                )
            elif edit == "career":
                conn.execute(
                    "INSERT INTO careers(key,display_name,fingerprint,created_at,updated_at,last_save_mtime) "
                    "VALUES('second','Second','synthetic','now','now',1e15)"
                )
            else:
                routes.settings_history.undo(conn, defaults_path=config_file)

    def interleaved(*args, **kwargs):
        if when == "before":
            other_commit()
        outcome = save(*args, **kwargs)
        if when == "after":
            other_commit()
        return outcome

    # The route ought to stay sparse even with an active worker. Both commits happen on
    # actual connections outside the application write transaction at controlled times.
    with monkeypatch.context() as m:
        m.setattr(routes.settings_history, "save", interleaved)
        m.setattr(
            settings_feedback, "tier_summary", lambda *args: pytest.fail("unexpected tier scan")
        )
        result = autosave(
            client,
            headers={**BASIC, "X-Settings-Selection": initial},
            **{"schedule.poll_seconds": "61"},
        )
    assert result["ok"] and result["changed"]
    assert result["reload"] is (edit != "worker")
    assert "selection_before" not in result and result["parts"] == {}
    page = client.get("/settings/basic").text
    assert result["selection_rev"] == revision(page)
    if edit == "worker":
        following = autosave(
            client,
            headers={**BASIC, "X-Settings-Selection": result["selection_rev"]},
            **{"schedule.poll_seconds": "62"},
        )
        assert following["changed"] and not following["reload"] and following["parts"] == {}


def test_basic_sparse_feedback_matches_its_own_full_render(client: TestClient) -> None:
    page = client.get("/settings/basic").text
    for fields in (
        {"groups.a.candidates": "4"},
        {"preset.reach": "more"},
        {"style.model": "realvis"},
    ):
        previous = page
        result = autosave(
            client, headers={**BASIC, "X-Settings-Selection": revision(previous)}, **fields
        )
        assert result["ok"] and result["effective"] == {}
        page = client.get("/settings/basic").text
        tier = result["parts"].get("tier-summary", previous)
        assert tier_counts(tier) == tier_counts(page)
        assert scope_previews(tier) == scope_previews(page)
        notice = r'<div data-part="role-model-status"[^>]*>(.*?)</div>'
        assert (
            result["parts"].get("role-model-status", re.search(notice, previous, re.DOTALL)[1])
            == (re.search(notice, page, re.DOTALL)[1])
        )


def test_missing_panel_cannot_claim_preview_reuse(client: TestClient) -> None:
    stamp = revision(client.get("/settings/advanced").text)
    d = autosave(
        client,
        headers={**ADV, "X-Settings-Panels": "targets", "X-Settings-Selection": stamp},
        **{"cutoffs.scope": "my_club"},
    )
    assert d["ok"] and not d["parts"] and d["selection_rev"] != stamp
    assert "selection_before" not in d


@pytest.mark.parametrize("view", [None, "unknown", "basic", "advanced"])
def test_response_view_negotiates_legacy_feedback_without_changing_dependencies(view) -> None:
    headers = {"X-Settings-Panels": "quality"}
    if view is not None:
        headers["X-Settings-View"] = view
    response = settings_view.SaveResponseView.from_headers(headers)
    legacy = view in (None, "unknown")
    assert response.legacy == legacy
    assert response.basic == (view == "basic")
    assert response.panels == (
        {"basic"} if view == "basic" else {"quality"} if view == "advanced" else set(routes.TABS)
    )
    # Headerless clients refresh previews even for a no-op, except the appearance modes.
    feedback = response.feedback({"schedule.poll_seconds"}, set(), moved=False)
    assert feedback.tiers == feedback.cutoffs == feedback.everywhere == feedback.roles == legacy
    assert feedback.age_tables == (settings_view.TABLES if legacy else ())
    assert not feedback.storage
    assert response.include_history(changed=False, refresh_shell=False) == legacy
    appearance = response.feedback({"style.palette_mode"}, set(), moved=False)
    assert not any((appearance.tiers, appearance.cutoffs, appearance.roles, appearance.storage))
    unknown = response.feedback({"new_family.field"}, {"new_family.field"}, moved=False)
    assert unknown.tiers and unknown.cutoffs and unknown.everywhere and unknown.roles
    assert unknown.storage and unknown.age_tables == settings_view.TABLES


def test_extracted_routes_keep_paths_methods_and_response_types(config_file: Path) -> None:
    from fastapi.routing import APIRoute, iter_route_contexts

    from kitshot.web.app import AppContext, create_app
    from kitshot.web.presentation import Presentation, create_templates
    from kitshot.web.routes import cutout, hardware

    database = career(config_file)
    ctx = AppContext(database, config_file)
    deps = AppDependencies(ctx)
    presentation = Presentation(deps, create_templates())
    expected = [
        ("/settings/cutout/status", "GET", "HTMLResponse", "cutout_status", cutout),
        ("/settings/cutout/{action}", "POST", "JSONResponse", "cutout_action", cutout),
        ("/settings/advanced/panels/{panel}", "GET", "HTMLResponse", "settings_panel", routes),
        ("/settings", "GET", "HTMLResponse", "settings_get", routes),
        ("/settings/basic", "GET", "HTMLResponse", "settings_basic", routes),
        ("/settings/advanced", "GET", "HTMLResponse", "settings_advanced", routes),
        ("/hardware", "GET", "HTMLResponse", "hardware_page", hardware),
        ("/settings/auto-configure", "POST", "JSONResponse", "auto_configure", hardware),
        ("/settings", "POST", "HTMLResponse", "settings_post", routes),
        ("/settings/save", "POST", "JSONResponse", "settings_save", routes),
    ]
    contract = [
        (path, (method,), response, name, owner.__name__)
        for path, method, response, name, owner in expected
    ]

    def surface(route):
        response = getattr(route.response_class, "value", route.response_class)
        return (
            route.path,
            tuple(sorted(route.methods)),
            response.__name__,
            route.name,
            route.endpoint.__module__,
        )

    router = routes.create_router(deps, presentation)
    assert all(isinstance(route, APIRoute) for route in router.routes)
    assert [surface(route) for route in router.routes] == contract

    app = create_app(ctx)
    app_routes = list(iter_route_contexts(app.routes))
    paths = {path for path, *_ in expected}
    assert [
        surface(route)
        for route in app_routes
        if isinstance(route.original_route, APIRoute) and route.path in paths
    ] == contract
    for route in router.routes:
        params = {key: key for key in route.param_convertors}
        assert app.url_path_for(route.name, **params) == route.url_path_for(route.name, **params)


def test_hardware_uses_the_same_history_and_app_local_model_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.setup.hardware import Hardware
    from kitshot.web import guide

    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    cf1, cf2 = write_config(first), write_config(second)
    db1, db2 = career(cf1), career(cf2)
    calls = []
    original = guide.model_lock

    def observe(deps):
        lock = original(deps)
        calls.append(lock)
        return lock

    monkeypatch.setattr(guide, "model_lock", observe)
    with (
        client_for(cf1, db1, hardware=lambda: Hardware("Card A", 8 * 1024**3)) as a,
        client_for(cf2, db2, hardware=lambda: Hardware("Card B", 16 * 1024**3)) as b,
    ):
        assert "Card A" in a.get("/hardware").text
        assert "Card B" in b.get("/hardware").text
        calls.clear()
        assert autosave(a, headers=BASIC, **{"groups.a.detail_size": "x1.5"})["ok"]
        before = state(db1)
        untouched = state(db2)
        # All three actions share the CSRF boundary, including a token from another app.
        for path in ("/settings/auto-configure", "/settings/cutout/download", "/settings/save"):
            assert (
                b.post(path, headers={"X-CSRF-Token": a.headers["X-CSRF-Token"]}).status_code == 403
            )
        assert state(db2) == untouched
        response = a.post("/settings/auto-configure", data={"next": "/settings/basic"})
        assert response.status_code == 303 and response.headers["location"].startswith(
            "/settings/basic?msg="
        )
        configured = state(db1)
        assert configured != before
        assert state(db2) == untouched
        assert a.post("/settings", data={"action": "undo"}).status_code == 303
        assert state(db1)[0] == before[0]
        assert a.post("/settings", data={"action": "redo"}).status_code == 303
        assert state(db1)[0] == configured[0]
        assert autosave(b, headers=ADV, **{"display.theme": "dark"})["ok"]
        assert len(calls) == 5
        assert all(lock is calls[0] for lock in calls[:4])
        assert calls[4] is not calls[0]


def test_feedback_uses_committed_outcome_inside_read_transaction(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build = settings_feedback.save_response_data
    database = career(config_file)
    feedback_connections = []
    wakes = []
    monkeypatch.setattr(AppDependencies, "wake", lambda self: wakes.append(self))

    def observe(presentation, texts, conn, outcome, defaults, touched, need, view, t, **kwargs):
        assert conn.in_transaction
        assert len(wakes) == 1
        assert outcome.changed and touched == {"groups.a.candidates"}
        # A separate reader can see both the new setting and history entry already
        # committed. The feedback owns no writer or worker notification.
        with closing(db.connect(database)) as other:
            assert load_settings(other, config_file).values["groups.a.candidates"] == 4
            assert other.execute("SELECT COUNT(*) FROM settings_history").fetchone()[0] == 1
        before = conn.total_changes
        data = build(presentation, texts, conn, outcome, defaults, touched, need, view, t, **kwargs)
        assert conn.total_changes == before and conn.in_transaction
        feedback_connections.append(conn)
        return data

    monkeypatch.setattr(routes, "save_response_data", observe)
    with client_for(config_file, database) as client:
        data = autosave(client, headers=ADV, **{"groups.a.candidates": "4"})
    assert data["changed"] and data["history_count"] == 1
    assert data["fields"] == {"groups.a.candidates": {"value": 4, "text": "4", "changed": True}}
    assert len(wakes) == len(feedback_connections) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        feedback_connections[0].execute("SELECT 1")
