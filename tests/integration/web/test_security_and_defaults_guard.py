# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Refactoring guards (Wave 0): every state-changing route refuses a request without the
page's token, from another origin or for another host; hidden CA and PA leave nothing on
the pages that changes with them; the shipped defaults boot unchanged."""

from __future__ import annotations

import re
import shutil
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID

import pytest
from factories import MY_CLUB, NEWGEN, RIVAL, player, snapshot
from fastapi.routing import APIRoute, iter_route_contexts
from fastapi.testclient import TestClient
from support.config import write_config
from support.web import BASE, client_for, form_token, synced

from kitshot.persistence import db
from kitshot.persistence.settings import DEFAULTS_PATH, load_settings
from kitshot.pipeline.sync import run_sync
from kitshot.web.app import AppContext, create_app

NO_TOKEN = "Invalid form token; reload the page and try again."
CROSS_SITE = "cross-site request refused"
NOT_LOOPBACK = "Kitshot only answers on a loopback host"
PATH_VALUES = {"uid": "1001", "action": "pause", "image_id": "1"}


def _unsafe_paths(app: object) -> list[str]:
    paths = set()
    for route in iter_route_contexts(app.routes):  # type: ignore[attr-defined]
        if isinstance(route.original_route, APIRoute) and route.methods - {"GET", "HEAD"}:
            paths.add(re.sub(r"\{(\w+)\}", lambda m: PATH_VALUES[m[1]], route.path))
    return sorted(paths)


@pytest.fixture
def app_client(config_file: Path) -> Iterator[tuple[TestClient, str, list[str]]]:
    settings = load_settings(defaults_path=config_file)
    app = create_app(AppContext(settings.paths.db_path, config_file))
    paths = _unsafe_paths(app)
    with TestClient(app, base_url=BASE, follow_redirects=False) as client:
        yield client, form_token(client, "/"), paths


def test_every_unsafe_route_refuses_a_request_without_the_pages_token(
    app_client: tuple[TestClient, str, list[str]],
) -> None:
    client, token, paths = app_client
    assert len(paths) >= 24
    assert {
        "/settings/save", "/club/player/1001/toggle", "/club/action", "/club/policy",
        "/players/action", "/players/1001/pause", "/custom-portraits/1001",
        "/custom-portraits/1001/remove", "/custom-portraits/preview", "/storage/models",
        "/update/install", "/worker/pause", "/sync",
    } <= set(paths)  # fmt: skip
    for path in paths:
        refused = [
            client.post(path, data={"x": "1"}),
            client.post(path, data={"csrf_token": "wrong"}),
            client.post(path, headers={"X-CSRF-Token": "wrong"}),
            client.post(path, files={"csrf_token": (None, token)})
            if path.startswith("/custom-portraits/")
            else client.post(path, json={"csrf_token": token}),
        ]
        for response in refused:
            assert (response.status_code, response.text) == (403, NO_TOKEN), path
        for headers in (
            {"Origin": "http://evil.example"},
            {"Origin": "http://127.0.0.1:9999"},
            {"Origin": "null"},
            {"Sec-Fetch-Site": "cross-site"},
        ):
            response = client.post(path, headers={"X-CSRF-Token": token, **headers})
            assert (response.status_code, response.text) == (403, CROSS_SITE), (path, headers)
        for host in ("evil.example:8765", "127.0.0.1.evil.example"):
            response = client.post(path, headers={"X-CSRF-Token": token, "Host": host})
            assert (response.status_code, response.text) == (403, NOT_LOOPBACK), (path, host)
    # The same token from this origin passes, so the refusals above are the guard's.
    ok = client.post("/whats-new/seen", headers={"X-CSRF-Token": token, "Origin": BASE})
    assert ok.status_code != 403


ALPHA, BETA = NEWGEN + 1, NEWGEN + 2


def _twins(alpha: tuple[int, int], beta: tuple[int, int]) -> list:
    return [
        player(1001, name="Mine Player", club_id=MY_CLUB, age=29),
        player(ALPHA, name="Alpha Twin", club_id=RIVAL, ca=alpha[0], pa=alpha[1], age=20),
        player(BETA, name="Beta Twin", club_id=RIVAL, ca=beta[0], pa=beta[1], age=20),
    ]


CLOCK = re.compile(r"\b\d{4}-\d\d-\d\d \d\d:\d\d\b")
"""When a job or picture last changed, to the minute (player.html): the wall clock, which
may pass a minute between the two worlds."""


def _shown(client: TestClient, path: str, root: Path) -> str:
    """The page's main content, without the per-process form token, the world's folder and
    the clock's minute."""
    page = client.get(path)
    assert page.status_code == 200, path
    text = page.text[page.text.index("<main") : page.text.index("</main>")]
    for spelling in (str(root), root.as_posix()):
        text = text.replace(spelling, "<root>")
    text = CLOCK.sub("<time>", text)
    return re.sub(r'name="csrf_token" value="[^"]+"', "", text)


def test_hidden_abilities_leave_nothing_that_changes_with_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Hold the independent app-instance marker fixed so all rendered bytes remain comparable.
    namespace = UUID(int=1)
    monkeypatch.setattr("kitshot.web.dependencies.uuid4", lambda: namespace)
    pages = []
    swapped = {"one": ((187, 193), (183, 197)), "two": ((183, 197), (187, 193))}
    for name, (alpha, beta) in swapped.items():
        (tmp_path / name).mkdir()
        config = write_config(tmp_path / name, hide_abilities=True)
        db_path = synced(config, _twins(alpha, beta))
        client = client_for(config, db_path)
        try:
            pages.append(
                [
                    _shown(client, path, tmp_path / name)
                    for path in (
                        "/players?shown=everyone",
                        "/players?shown=everyone&sort=ca&pa_min=199",
                        f"/players/{ALPHA}",
                        f"/players/{BETA}",
                        "/club",
                        "/gallery",
                    )
                ]
            )
        finally:
            client.close()
    one, two = pages
    assert one == two
    players = one[0]
    assert players.index("Alpha Twin") < players.index("Beta Twin")
    assert not re.search(r"(?<![\w.])(183|187|193|197)(?![\w.])", "".join(one))


def test_the_shipped_defaults_boot_as_they_are(tmp_path: Path) -> None:
    folder = tmp_path / "config"
    folder.mkdir()
    defaults = folder / "default.toml"
    shutil.copyfile(DEFAULTS_PATH, defaults)
    assert defaults.read_bytes() == DEFAULTS_PATH.read_bytes()
    # The local file beside a defaults file sets the paths, as config/local.toml does.
    (folder / "local.toml").write_text(
        "[paths]\n"
        f"fm_user_dir = '{tmp_path / 'fm'}'\n"
        f"fm_install_dir = '{tmp_path / 'fm-install'}'\n"
        f"data_dir = '{tmp_path / 'data'}'\n",
        encoding="utf-8",
    )
    settings = load_settings(defaults_path=defaults)
    assert settings.paths.data_dir == tmp_path / "data"
    assert settings.display.hide_abilities is True
    assert settings.facepacks.ignore_at_my_club is False
    assert (settings.style.model, settings.style.player_gender, settings.style.framing) == (
        "realvis",
        "in_game",
        "face",
    )
    assert (settings.picture.aspect, settings.picture.background) == ("1:1", "studio")
    conn: sqlite3.Connection = db.connect(settings.paths.db_path)
    try:
        settings = load_settings(conn, defaults)
        run_sync(conn, snapshot(_twins((190, 195), (185, 200))), settings, save_file="career.fm")
    finally:
        conn.close()
    app = create_app(AppContext(settings.paths.db_path, defaults))
    with TestClient(app, base_url=BASE, follow_redirects=False) as client:
        for path in ("/", "/players", "/club", "/gallery", "/review", "/settings", "/log"):
            assert client.get(path).status_code == 200, path
        players = client.get("/players?shown=everyone").text
        assert "Alpha Twin" in players and ">CA<" not in players and ">PA<" not in players
    assert settings.paths.db_path.is_relative_to(tmp_path)
