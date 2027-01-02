"""HTTP compatibility and isolation between independently composed web applications."""

from __future__ import annotations

import io
import os
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from factories import player, snapshot
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from jinja2 import Environment
from PIL import Image
from support.config import write_config
from support.desktop import FakeSyncer, FakeWorker
from support.template_cache import TemplateCodeCache
from support.web import BASE, form_token

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime.policy import BUSY_TIMEOUT_MS
from kitshot.setup.hardware import Hardware
from kitshot.web.app import AppContext, create_app
from kitshot.web.routes import assets
from kitshot.web.routes import settings as settings_routes
from kitshot.web.thumb_cache import ThumbCache


def test_concurrent_thumbnail_misses_publish_the_same_complete_image(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    data_dir = settings.paths.data_dir
    master = Path("masters/portrait.png")
    source = data_dir / master
    source.parent.mkdir(parents=True)
    Image.new("RGB", (150, 200), "red").save(source)
    with closing(db.connect(db_path)) as conn:
        conn.execute(
            "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
            " VALUES(1,'career','Career','test','2025-01-01','2025-01-01')"
        )
        image_id = conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,"
            " prompt,negative_prompt,seed,created_at,master_path)"
            " VALUES(1,1001,1,'initial','a','fake','','',7,'2025-01-01',?) RETURNING id",
            (master.as_posix(),),
        ).fetchone()[0]
        set_overrides(conn, {"picture.background": "studio"})

    app = create_app(AppContext(db_path, config_file))
    cache = ThumbCache(data_dir / "thumb-cache")
    url = f"/pictures/{image_id}?size=96"
    both_encoded = threading.Barrier(2)
    encoded = []
    render_thumb = assets.render_thumb

    def overlapping_encode(path: Path, size: int | None, **options: Any) -> bytes:
        body = render_thumb(path, size, **options)
        if (path, size) == (source, 96):
            encoded.append(body)
            both_encoded.wait(timeout=5)
        return body

    monkeypatch.setattr(assets, "render_thumb", overlapping_encode)
    with TestClient(app, base_url=BASE) as client:
        with ThreadPoolExecutor(max_workers=2) as pool:
            requests = [pool.submit(client.get, url) for _ in range(2)]
            first, second = (request.result(timeout=10) for request in requests)
        assert first.status_code == second.status_code == 200
        assert encoded == [first.content, second.content]
        assert first.content == second.content
        etag = first.headers["etag"]
        assert etag == second.headers["etag"]
        for response in (first, second):
            assert response.headers["content-type"] == "image/webp"
            assert int(response.headers["content-length"]) == len(response.content)
            with Image.open(io.BytesIO(response.content)) as thumb:
                thumb.load()
                assert thumb.size == (72, 96) and thumb.format == "WEBP"

        # Both misses served a complete image; only one file contributes to the byte budget.
        [generation] = [path for path in cache.root.iterdir() if path.is_dir()]
        [entry] = generation.iterdir()
        assert entry.suffix == ".webp" and etag == f'"{entry.stem}"'
        assert entry.read_bytes() == first.content
        assert cache.state()["sizes"] == {generation.name[1:]: len(first.content)}

        unexpected_get = Mock(side_effect=AssertionError("revalidation looked up the thumbnail"))
        monkeypatch.setattr(ThumbCache, "get", unexpected_get)
        conditional = client.get(url, headers={"If-None-Match": etag})
        assert conditional.status_code == 304 and conditional.content == b""
        assert conditional.headers["etag"] == etag
        unexpected_get.assert_not_called()


def test_http_surface_and_slash_redirects(config_file: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    app = create_app(AppContext(settings.paths.db_path, config_file))
    routes = list(iter_route_contexts(app.routes))
    assert [(r.path, r.name) for r in routes if not isinstance(r.original_route, APIRoute)] == [
        ("/static", "static")
    ]
    surface = []
    connections = []
    for route in routes:
        if isinstance(route.original_route, APIRoute):
            response_class = getattr(route.response_class, "value", route.response_class)
            surface.append(
                (tuple(sorted(route.methods)), route.path, route.name, response_class.__name__)
            )
            assert route.status_code is None
            connections.extend(
                dep.call for dep in route.dependant.dependencies if dep.name == "conn"
            )
    assert connections and all(connection is connections[0] for connection in connections)
    assert surface == [
        (("GET",), "/", "dashboard", "HTMLResponse"),
        (("GET",), "/status", "status", "HTMLResponse"),
        (("POST",), "/worker/{action}", "worker_action", "JSONResponse"),
        (("POST",), "/sync", "sync_now", "JSONResponse"),
        (("GET",), "/club", "club", "HTMLResponse"),
        (("POST",), "/club/player/{uid}/toggle", "club_toggle", "JSONResponse"),
        (("POST",), "/club/action", "club_action", "JSONResponse"),
        (("POST",), "/club/policy", "club_policy", "JSONResponse"),
        (("POST",), "/club/kit", "club_kit", "JSONResponse"),
        (("GET",), "/manager", "my_manager", "HTMLResponse"),
        (("GET",), "/manager/part", "manager_part", "HTMLResponse"),
        (("GET",), "/manager/presets", "presets", "JSONResponse"),
        (("POST",), "/manager/presets", "create_preset", "JSONResponse"),
        (("POST",), "/manager/presets/{preset_id:int}/delete", "delete_preset", "JSONResponse"),
        (("DELETE",), "/manager/presets/{preset_id:int}", "delete_preset", "JSONResponse"),
        (("POST",), "/manager/{uid:int}/preview", "prompt_preview", "JSONResponse"),
        (("POST",), "/manager/{uid:int}/{action}", "manager_action", "JSONResponse"),
        (("GET",), "/manager/{uid:int}/imports/{digest}.png", "archived_upload", "JSONResponse"),
        (("GET",), "/manager/{uid}/portrait.png", "download", "JSONResponse"),
        (("GET",), "/log", "log", "HTMLResponse"),
        (("GET",), "/log/part", "log_part", "HTMLResponse"),
        (("GET",), "/log/report", "log_report", "PlainTextResponse"),
        (("GET",), "/log/bug-report/preview", "preview_report", "JSONResponse"),
        (("POST",), "/log/bug-report", "submit_report", "JSONResponse"),
        (("POST",), "/folders/open", "open_folder", "JSONResponse"),
        (("POST",), "/setup/folder", "setup_folder", "JSONResponse"),
        (("POST",), "/setup/browse", "setup_browse", "JSONResponse"),
        (("POST",), "/setup/model-folder", "setup_model_folder", "JSONResponse"),
        (
            ("POST",),
            "/setup/model-folder/browse",
            "setup_model_folder_browse",
            "JSONResponse",
        ),
        (("POST",), "/setup/model-folder/reset", "setup_model_folder_reset", "JSONResponse"),
        (("POST",), "/setup/guide", "setup_guide_closed", "JSONResponse"),
        (("POST",), "/setup/models", "setup_models", "JSONResponse"),
        (("GET",), "/gallery", "gallery", "HTMLResponse"),
        (("GET",), "/gallery/part", "gallery_part", "HTMLResponse"),
        (("POST",), "/gallery/remove", "gallery_remove", "JSONResponse"),
        (("POST",), "/gallery/new-picture", "gallery_new_picture", "JSONResponse"),
        (("POST",), "/gallery/new-face", "gallery_new_face", "JSONResponse"),
        (("POST",), "/gallery/undo", "gallery_undo", "JSONResponse"),
        (("GET",), "/players", "players", "HTMLResponse"),
        (("POST",), "/players/action", "players_action", "JSONResponse"),
        (("GET",), "/players/{uid}", "player", "HTMLResponse"),
        (("POST",), "/players/{uid}/{action}", "player_action", "JSONResponse"),
        (("GET",), "/custom-portraits/search", "search", "JSONResponse"),
        (("GET",), "/custom-portraits/{uid}/image", "image", "Response"),
        (("POST",), "/custom-portraits/preview", "preview", "Response"),
        (("POST",), "/custom-portraits/{uid}", "save", "JSONResponse"),
        (("POST",), "/custom-portraits/{uid}/remove", "remove", "JSONResponse"),
        (("GET",), "/queue", "queue", "HTMLResponse"),
        (("GET",), "/queue/part", "part", "HTMLResponse"),
        (("GET",), "/queue/search", "search", "HTMLResponse"),
        (("POST",), "/queue/action", "action", "JSONResponse"),
        (("GET",), "/review", "review", "HTMLResponse"),
        (("GET",), "/settings/cutout/status", "cutout_status", "HTMLResponse"),
        (("POST",), "/settings/cutout/{action}", "cutout_action", "JSONResponse"),
        (("GET",), "/settings/advanced/panels/{panel}", "settings_panel", "HTMLResponse"),
        (("GET",), "/settings", "settings_get", "HTMLResponse"),
        (("GET",), "/settings/basic", "settings_basic", "HTMLResponse"),
        (("GET",), "/settings/advanced", "settings_advanced", "HTMLResponse"),
        (("GET",), "/hardware", "hardware_page", "HTMLResponse"),
        (("POST",), "/settings/auto-configure", "auto_configure", "JSONResponse"),
        (("POST",), "/settings", "settings_post", "HTMLResponse"),
        (("POST",), "/settings/save", "settings_save", "JSONResponse"),
        (("GET",), "/settings/portrait-plugin/status", "display_status", "HTMLResponse"),
        (("POST",), "/settings/portrait-plugin/select", "select", "JSONResponse"),
        (("POST",), "/settings/portrait-plugin/browse", "browse", "JSONResponse"),
        (("POST",), "/settings/portrait-plugin/preview", "preview", "HTMLResponse"),
        (("POST",), "/settings/portrait-plugin/confirm", "confirm", "JSONResponse"),
        (("POST",), "/settings/portrait-plugin/local", "local", "JSONResponse"),
        (("POST",), "/update/check", "check", "JSONResponse"),
        (("POST",), "/update/later", "later", "JSONResponse"),
        (("POST",), "/update/reveal", "reveal", "JSONResponse"),
        (("POST",), "/whats-new/seen", "whats_new_seen", "JSONResponse"),
        (("POST",), "/update/install", "install", "HTMLResponse"),
        (("POST",), "/storage/models", "storage_models", "JSONResponse"),
        (("POST",), "/storage/portraits/cleanup", "storage_cleanup", "JSONResponse"),
        (("POST",), "/storage/portraits/retry", "storage_retry", "JSONResponse"),
        (("GET",), "/storage/portraits/holds", "storage_holds", "JSONResponse"),
        (("POST",), "/storage/portraits/hold", "storage_hold", "JSONResponse"),
        (("POST",), "/storage/portraits/hold/bulk", "storage_hold_bulk", "JSONResponse"),
        (("GET",), "/pictures/{image_id}/download", "download_archive", "JSONResponse"),
        (("GET",), "/pictures/{image_id}", "picture", "JSONResponse"),
        (("GET",), "/files", "files", "JSONResponse"),
        (("GET",), "/events", "events", "JSONResponse"),
    ]
    with TestClient(app, base_url=BASE, follow_redirects=False) as client:
        client.headers["X-CSRF-Token"] = form_token(client, "/")
        for method, path in (
            ("GET", "/club"),
            ("GET", "/gallery"),
            ("GET", "/players"),
            ("GET", "/review"),
            ("GET", "/settings"),
            ("GET", "/settings/advanced"),
            ("POST", "/club/action"),
            ("POST", "/club/policy"),
            ("POST", "/gallery/remove"),
            ("POST", "/gallery/new-picture"),
            ("POST", "/gallery/new-face"),
            ("POST", "/gallery/undo"),
            ("POST", "/players/action"),
            ("POST", "/settings/save"),
        ):
            response = client.request(method, path + "/")
            assert response.status_code == 307
            assert response.headers["location"] == BASE + path
        # /action is a static batch POST; the GET still binds the typed player ID.
        assert client.get("/players/action").status_code == 422
        assert client.post("/players/action").status_code == 303


@dataclass
class CardProbe:
    name: str
    calls: int = 0

    def __call__(self) -> Hardware:
        self.calls += 1
        return Hardware(name=f"{self.name} card {self.calls}", total_bytes=8 * 2**30)


def test_apps_keep_tokens_data_services_and_hardware_separate(tmp_path: Path) -> None:
    workers = [FakeWorker(), FakeWorker()]
    syncers = [FakeSyncer(), FakeSyncer()]
    probes = [CardProbe("First"), CardProbe("Second")]
    clients = []
    settings = []
    pictures = []
    with ExitStack() as stack:
        for index, name in enumerate(("First", "Second")):
            root = tmp_path / name
            root.mkdir()
            config = write_config(root)
            current = load_settings(defaults_path=config)
            settings.append(current)
            conn = db.connect(current.paths.db_path)
            try:
                run_sync(
                    conn,
                    snapshot([player(1001, name=f"{name} Player")]),
                    current,
                    save_file="career.fm",
                )
                set_overrides(conn, {"display.language": ("en", "ko")[index]}, defaults_path=config)
            finally:
                conn.close()
            masters = current.paths.data_dir / "masters"
            masters.mkdir(parents=True, exist_ok=True)
            picture = masters / "portrait.png"
            Image.new("RGB", (24, 32), (index * 200, 40, 60)).save(picture)
            pictures.append(picture.read_bytes())
            app = create_app(
                AppContext(
                    current.paths.db_path,
                    config,
                    workers[index],
                    syncers[index],
                    hardware=probes[index],
                )
            )
            clients.append(
                stack.enter_context(TestClient(app, base_url=BASE, follow_redirects=False))
            )

        tokens = [form_token(client, "/") for client in clients]
        assert tokens[0] != tokens[1]
        for index, client in enumerate(clients):
            client.headers["X-CSRF-Token"] = tokens[index]
            page = client.get("/players").text
            language = ("en", "ko")[index]
            assert f'<html lang="{language}"' in page
            assert ("First Player" in page) == (index == 0)
            assert ("Second Player" in page) == (index == 1)
            assert (
                client.post(
                    "/worker/pause", headers={"X-CSRF-Token": tokens[1 - index]}
                ).status_code
                == 403
            )
            assert (
                client.get("/files", params={"path": "masters/portrait.png"}).content
                == pictures[index]
            )
            thumb = client.get("/files", params={"path": "masters/portrait.png", "size": 96})
            assert thumb.status_code == 200
            assert list((settings[index].paths.data_dir / "thumb-cache").glob("g*/*.webp"))
        assert workers[0].calls == workers[1].calls == []

        assert clients[0].post("/worker/pause").status_code == 303
        assert workers[0].calls == ["pause"]
        assert workers[1].calls == []
        assert clients[1].post("/sync").status_code == 303
        assert syncers[0].starts == 0
        assert syncers[1].starts == 1

        for index, client in enumerate(clients):
            for _ in range(2):
                page = client.get("/hardware")
                assert page.status_code == 200
                assert f"{probes[index].name} card 1" in page.text
                assert f"{probes[1 - index].name} card" not in page.text
            assert probes[index].calls == 1
        assert "First card 2" in clients[0].get("/hardware?again=1").text
        assert "Second card 1" in clients[1].get("/hardware").text
        assert [probe.calls for probe in probes] == [2, 1]
        # Constructing/rendering the second app must not replace the first template token.
        assert [form_token(client, "/") for client in clients] == tokens


def test_request_connections_close_after_reads_mutations_and_errors(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(defaults_path=config_file)
    app = create_app(AppContext(settings.paths.db_path, config_file))
    connections: list[sqlite3.Connection] = []
    connect = db.connect

    def tracked_connect(path: str | Path, **kwargs: int) -> sqlite3.Connection:
        assert path == settings.paths.db_path
        assert kwargs["busy_timeout_ms"] == BUSY_TIMEOUT_MS
        conn = connect(path, **kwargs)
        connections.append(conn)
        return conn

    monkeypatch.setattr(db, "connect", tracked_connect)
    with TestClient(
        app, base_url=BASE, follow_redirects=False, raise_server_exceptions=False
    ) as client:
        client.headers["X-CSRF-Token"] = form_token(client, "/")
        for method, path, data, expected in (
            ("GET", "/status", None, 200),
            ("GET", "/players/1001", None, 409),
            ("GET", "/hardware", None, 200),
            ("GET", "/settings/advanced/panels/targets", None, 200),
            ("GET", "/settings/advanced/panels/unknown", None, 404),
            ("POST", "/settings/save", {"groups.a.candidates": "2"}, 200),
            ("POST", "/settings/save", {"groups.a.candidates": "invalid"}, 200),
            ("POST", "/settings", {"action": "unknown"}, 400),
            ("POST", "/settings", {"action": "apply-some", "groups.a.candidates": "invalid"}, 200),
        ):
            before = len(connections)
            response = client.request(method, path, data=data)
            assert response.status_code == expected
            assert len(connections) == before + 1
            for conn in connections:
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    conn.execute("SELECT 1")

        def fail(*args, **kwargs):
            raise RuntimeError("synthetic settings presentation failure")

        # Both a panel read and committed autosave enter their read transaction
        # before calling presentation. Even a rendering exception closes it.
        for helper, method, path, data in (
            ("advanced_context", "GET", "/settings/advanced/panels/targets", None),
            ("save_response_data", "POST", "/settings/save", {"groups.a.candidates": "4"}),
        ):
            with monkeypatch.context() as patch:
                patch.setattr(settings_routes, helper, fail)
                before = len(connections)
                assert client.request(method, path, data=data).status_code == 500
                assert len(connections) == before + 1
                with pytest.raises(sqlite3.ProgrammingError, match="closed"):
                    connections[-1].execute("SELECT 1")
        with closing(connect(settings.paths.db_path)) as conn:
            assert load_settings(conn, config_file).values["groups.a.candidates"] == 4
            assert conn.execute("SELECT COUNT(*) FROM settings_history").fetchone()[0] == 2


def test_installed_app_reads_updated_templates_and_static_hash_on_restart(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.web import app, presentation

    resources = tmp_path / "web"
    directory = resources / "templates"
    directory.mkdir(parents=True)
    static = resources / "static"
    static.mkdir()
    monkeypatch.setattr(app, "HERE", resources)
    monkeypatch.setattr(presentation, "HERE", resources)
    monkeypatch.setattr(presentation, "PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("KITSHOT_TEMPLATE_RELOAD", raising=False)
    ctx = AppContext(load_settings(defaults_path=config_file).paths.db_path, config_file)
    page = directory / "club.html"
    asset = static / "app.js"

    def stage(version):
        page.write_text(version + " {{ static_version }} {{ csrf_token }}")
        asset.write_text(version)
        return presentation.static_version(static)

    old_hash = stage("old")
    with TestClient(create_app(ctx), base_url=BASE) as first:
        old = first.get("/club")
        old_token = old.template.environment.globals["csrf_token"]
        assert old.text == f"old {old_hash} {old_token}"
        new_hash = stage("updated")
        assert new_hash != old_hash
        with TestClient(create_app(ctx), base_url=BASE) as second:
            new = second.get("/club")
            new_token = new.template.environment.globals["csrf_token"]
            assert new_token != old_token
            assert new.text == f"updated {new_hash} {new_token}"
            assert new.template.filename == str(page)
            assert second.get("/static/app.js").text == "updated"
            assert first.get("/club").text == old.text


class TestTemplateCodeReuse:
    @pytest.fixture
    def web_template_code_cache(self) -> TemplateCodeCache:
        return TemplateCodeCache(max_entries=2)

    def test_reuse_invalidation_and_cold_control(
        self, tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from kitshot.web import app, presentation

        ctx = AppContext(load_settings(defaults_path=config_file).paths.db_path, config_file)
        original = tmp_path / "original"
        relocated = tmp_path / "relocated"
        source = '{{ "<b>first</b>" }} {{ 1234|num }} {{ csrf_token }}'
        for resources in (original, relocated):
            (resources / "templates").mkdir(parents=True)
            (resources / "static").mkdir()
            (resources / "templates" / "club.html").write_text(source, encoding="utf-8")

        compile_template = Environment.compile
        compiled = Mock(side_effect=compile_template)

        def tracked_compile(self, *args, **kwargs):
            return compiled(self, *args, **kwargs)

        monkeypatch.setattr(Environment, "compile", tracked_compile)
        monkeypatch.setattr(app, "HERE", original)
        monkeypatch.setattr(presentation, "HERE", original)
        monkeypatch.setenv("KITSHOT_TEMPLATE_RELOAD", "1")
        monkeypatch.setenv("KITSHOT_TEST_JINJA_CACHE", "1")

        def check(client: TestClient, expected: str, filename: Path, compiles: int):
            before = compiled.call_count
            response = client.get("/club")
            assert response.status_code == 200
            token = response.template.environment.globals["csrf_token"]
            assert response.text == f"{expected} {token}"
            assert response.template.filename == str(filename)
            assert compiled.call_count - before == compiles
            return response.template

        original_page = original / "templates" / "club.html"
        escaped = "&lt;b&gt;first&lt;/b&gt; 1,234"
        with (
            TestClient(create_app(ctx), base_url=BASE) as first,
            TestClient(create_app(ctx), base_url=BASE) as second,
        ):
            first_template = check(first, escaped, original_page, 1)
            second_template = check(second, escaped, original_page, 0)
            assert second_template.environment is not first_template.environment
            assert second_template.globals["csrf_token"] != first_template.globals["csrf_token"]
            assert check(first, escaped, original_page, 0) is first_template

            create_templates = app.create_templates

            def unescaped_templates():
                templates = create_templates()
                templates.env.autoescape = False
                return templates

            with monkeypatch.context() as patch:
                patch.setattr(app, "create_templates", unescaped_templates)
                with TestClient(create_app(ctx), base_url=BASE) as unescaped:
                    check(unescaped, "<b>first</b> 1,234", original_page, 1)

            def changed_filter_templates():
                templates = create_templates()
                templates.env.filters["num"] = lambda number: f"changed-{number}"
                return templates

            with monkeypatch.context() as patch:
                patch.setattr(app, "create_templates", changed_filter_templates)
                for _ in range(2):
                    with TestClient(create_app(ctx), base_url=BASE) as filtered:
                        check(filtered, "&lt;b&gt;first&lt;/b&gt; changed-1234", original_page, 1)

            with monkeypatch.context() as patch:
                patch.setattr(app, "HERE", relocated)
                patch.setattr(presentation, "HERE", relocated)
                with TestClient(create_app(ctx), base_url=BASE) as moved:
                    check(moved, escaped, relocated / "templates" / "club.html", 1)

            # The original code was least recently used when the new location was loaded.
            with TestClient(create_app(ctx), base_url=BASE) as restarted:
                check(restarted, escaped, original_page, 1)

            old_time = original_page.stat().st_mtime
            original_page.write_text(source.replace("first", "updated"), encoding="utf-8")
            os.utime(original_page, (old_time + 5, old_time + 5))
            updated = "&lt;b&gt;updated&lt;/b&gt; 1,234"
            check(first, updated, original_page, 1)
            check(second, updated, original_page, 0)

        for control in ("0", None):
            if control is None:
                monkeypatch.delenv("KITSHOT_TEST_JINJA_CACHE")
            else:
                monkeypatch.setenv("KITSHOT_TEST_JINJA_CACHE", control)
            with TestClient(create_app(ctx), base_url=BASE) as cold:
                template = check(cold, updated, original_page, 1)
                assert template.environment.bytecode_cache is None
                check(cold, updated, original_page, 0)


def test_simultaneous_dashboard_fills_with_equal_career_and_revision_are_app_local(
    tmp_path, monkeypatch
):
    from kitshot.datasource.photos import PhotoIndex, PhotoScan
    from kitshot.persistence import photo_index
    from kitshot.web.queries import dashboard as dashboard_reads

    clients, writers, expected, keys = [], [], [], []
    with ExitStack() as stack, ThreadPoolExecutor(2) as pool:
        for index in range(2):
            root = tmp_path / str(index)
            root.mkdir()
            cfg = write_config(root)
            settings = load_settings(defaults_path=cfg)
            writer = stack.enter_context(closing(db.connect(settings.paths.db_path)))
            career = run_sync(
                writer, snapshot([player(1001)]), settings, save_file="career.fm"
            ).career.id
            assert career == 1
            writer.execute(
                "UPDATE players SET group_name=?, tracked=?, youth_team=?, pin=? WHERE career_id=1 AND unique_id=1001",
                ("a", 1, 0, "a") if index == 0 else ("c", 0, 1, "c"),
            )
            with db.transaction(writer):
                photo_index.store(
                    writer,
                    PhotoScan(
                        {"configs": {}},
                        PhotoIndex(frozenset({1001 if index == 0 else 9999}), frozenset()),
                    ),
                )
            if index == 1:
                writer.execute(
                    "INSERT INTO custom_portraits(career_id,unique_id,digest,published,png) VALUES(1,1001,'second',1,x'00')"
                )
            writers.append(writer)
            keys.append(photo_index.dashboard_revision(writer, career))
            expected.append(dashboard_reads.counts(writer, career))
            clients.append(
                stack.enter_context(
                    TestClient(create_app(AppContext(settings.paths.db_path, cfg)), base_url=BASE)
                )
            )

        assert keys[0] == keys[1]
        assert expected[0]["with_photo"] == 1 and expected[1]["with_photo"] == 0
        assert expected[0]["pictures"] == 0 and expected[1]["published"] == 1
        assert expected[0]["tracked"] != expected[1]["tracked"]

        # Produce uncached full-page and fragment HTTP references, without warming either app.
        def references():
            with monkeypatch.context() as patch:
                patch.setattr(
                    dashboard_reads.DashboardRosterCache,
                    "counts",
                    lambda self, conn, cid: photo_index.player_counts(
                        conn, cid, include_groups=True
                    ),
                )
                return [
                    {path: client.get(path).text for path in ("/", "/status")} for client in clients
                ]

        html = references()
        aggregate = photo_index.player_counts
        rendezvous = threading.Barrier(2)

        def overlapping(conn, cid, **kwargs):
            if kwargs.get("include_groups"):
                rendezvous.wait(timeout=10)
            return aggregate(conn, cid, **kwargs)

        def request_pair(paths):
            pending = [
                pool.submit(client.get, path) for client, path in zip(clients, paths, strict=True)
            ]
            for i, f in enumerate(pending):
                response = f.result(timeout=15)
                assert response.status_code == 200 and response.context["career"].id == 1
                assert response.context["counts"] == expected[i]
                assert response.text == html[i][paths[i]]

        with monkeypatch.context() as patch:
            patch.setattr(photo_index, "player_counts", overlapping)
            request_pair(("/", "/status"))
        request_pair(("/status", "/"))
        writers[0].execute("UPDATE players SET group_name='b' WHERE career_id=1 AND unique_id=1001")
        expected[0] = dashboard_reads.counts(writers[0], 1)
        html = references()
        assert photo_index.dashboard_revision(writers[0], 1) != keys[0]
        assert photo_index.dashboard_revision(writers[1], 1) == keys[1]
        request_pair(("/", "/status"))
        request_pair(("/status", "/"))
