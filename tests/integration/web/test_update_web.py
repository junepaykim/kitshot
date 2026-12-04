"""The update offer on the pages (Phase 13): the dashboard's card, Settings' About rows, the
switch, and Check now / Later / Update now. The releases list is made up; nothing is fetched."""

from __future__ import annotations

import re
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from html import unescape
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from fastapi.testclient import TestClient
from support.web import KOREAN_WINDOWS, client_for, form_token

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import settings_history
from kitshot.runtime.update_service import UpdateService
from kitshot.setup import update


class Releases:
    def __init__(self, *tags: str) -> None:
        self.tags = list(tags)
        self.error: str | None = None
        self.calls = 0

    def __call__(self, url: str) -> Any:
        self.calls += 1
        if self.error:
            raise update.UpdateError(self.error)
        return [
            {"tag_name": t, "draft": False, "prerelease": False,
             "html_url": f"https://github.com/junepaykim/kitshot/releases/tag/{t}"}
            for t in self.tags
        ]  # fmt: skip


class Env:
    def __init__(self, config_file: Path, tmp_path: Path, *, checkout: bool = False) -> None:
        self.config = config_file
        settings = load_settings(defaults_path=config_file)
        self.db_path = settings.paths.db_path
        db.connect(self.db_path).close()
        root = tmp_path / "app"
        root.mkdir(parents=True)
        (root / "pyproject.toml").write_text(
            '[project]\nname = "kitshot"\nversion = "0.9.0"\n', encoding="utf-8"
        )
        if checkout:
            (root / ".git").mkdir()
        self.releases = Releases("v1.0.0")
        self.installs: list[str] = []

        def enabled() -> bool:
            conn = db.connect(self.db_path)
            try:
                return load_settings(conn, config_file).updates.check
            finally:
                conn.close()

        self.updates = UpdateService(
            settings.paths.data_dir, enabled, root=root, fetch=self.releases
        )

    def client(self, *, can_install: bool = False) -> TestClient:
        def install() -> None:
            self.installs.append("Start.bat --update")

        return client_for(
            self.config,
            self.db_path,
            updates=self.updates,
            install_update=install if can_install else None,
        )


@pytest.fixture
def env(config_file: Path, tmp_path: Path) -> Iterator[Env]:
    yield Env(config_file, tmp_path)


def card(client: TestClient, **kw: Any) -> str | None:
    page = unescape(client.get("/", **kw).text)
    m = re.search(r'<section class="card update" id="update">(.*?)</section>', page, re.DOTALL)
    return m[1] if m else None


def test_no_card_until_a_newer_release_is_known(env: Env) -> None:
    with env.client() as client:
        assert card(client) is None
        env.releases.tags = ["v0.9.0"]
        env.updates.check_now()
        assert card(client) is None


def test_the_dashboard_offers_a_newer_release(env: Env) -> None:
    env.updates.check_now()
    with env.client(can_install=True) as client:
        shown = card(client)
        assert shown is not None
        assert "Kitshot 1.0.0 is out" in shown and "You have 0.9.0." in shown
        assert 'href="https://github.com/junepaykim/kitshot/releases/tag/v1.0.0"' in shown
        assert 'action="/update/install"' in shown and "Update now" in shown
        korean = card(client, headers=KOREAN_WINDOWS)
        assert korean is not None and "지금 업데이트" in korean and "나중에" in korean


def test_without_the_desktop_app_it_says_how_to_update(config_file: Path, tmp_path: Path) -> None:
    env = Env(config_file, tmp_path)
    env.updates.check_now()
    with env.client() as client:
        shown = card(client)
        assert shown is not None and "/update/install" not in shown
        assert "Start.bat --update" in shown
    checkout = Env(config_file, tmp_path / "git", checkout=True)
    checkout.updates.check_now()
    with checkout.client() as client:
        shown = card(client)
        assert shown is not None and "git pull" in shown


def side_control(page: str) -> str:
    m = re.search(r'<div data-part="side-update">(.*?)</aside>', page, re.DOTALL)
    assert m is not None
    return m[1]


def post_update(client: TestClient, action: str, **form: str) -> dict[str, Any]:
    response = client.post(f"/update/{action}", headers={"Accept": "application/json"}, data=form)
    assert response.status_code == 200
    result = response.json()
    assert result["parts"].keys() == {"side-update", "update-card", "update-state"}
    return result


@pytest.mark.parametrize("path", ["/", "/gallery", "/players", "/settings/advanced"])
def test_manual_check_from_each_page_updates_its_parts(env: Env, path: str) -> None:
    with env.client(can_install=True) as client:
        page = client.get(path).text
        control = side_control(page)
        assert ">v0.9.0</" in control and "Check for updates" in control
        assert 'action="/update/check"' in control and f'name="next" value="{path}"' in control
        assert 'data-busy="Checking…"' in control and re.search(
            r'side-update-note muted">\s*</div>', control
        )
        assert ('data-part="update-card"' in page) == (path == "/")
        assert ('<tbody data-part="update-state">' in page) == (path == "/settings/advanced")
        result = post_update(client, "check", next=path)
        assert result["ok"] and result["state"] == "available"
        assert result["message"] == "Kitshot 1.0.0 is available."
        parts = result["parts"]
        control = parts["side-update"]
        assert 'href="/#update" title="Kitshot 1.0.0 is out"' in control
        assert "● v1.0.0" in control and "Update available" in control
        assert 'action="/update/install"' in parts["update-card"]
        assert "Kitshot 1.0.0 is available" in parts["update-state"]
        assert "업데이트 가능" in side_control(client.get(path, headers=KOREAN_WINDOWS).text)
        assert card(client) is not None


def test_a_checkout_keeps_the_check_button(config_file: Path, tmp_path: Path) -> None:
    env = Env(config_file, tmp_path, checkout=True)
    env.updates.check_now()
    with env.client() as client:
        line = side_control(client.get("/players").text)
    assert "v0.9.0" in line and "badge" not in line and 'action="/update/check"' in line
    assert "Update available" in line


def test_current_release_then_failure_and_retry(env: Env) -> None:
    with env.client() as client:
        env.releases.tags = ["v0.9.0"]
        result = post_update(client, "check", next="/gallery?sort=name")
        assert result["state"] == "latest" and result["ok"]
        assert result["message"] == "Kitshot 0.9.0 is the newest version."
        parts = result["parts"]
        assert "Up to date" in parts["side-update"] and 'title="Checked ' in parts["side-update"]
        assert 'name="next" value="/gallery?sort=name"' in parts["side-update"]
        assert not parts["update-card"].strip() and "up to date" in parts["update-state"]
        checked_at = env.updates.status().checked_at
        env.releases.error = 'offline "now"'
        result = post_update(client, "check")
        assert result["state"] == "failed" and "could not ask GitHub" in result["error"]
        parts = result["parts"]
        assert 'title="offline &#34;now&#34;"' in parts["side-update"]
        assert "Check failed" in parts["side-update"] and "Check again" in parts["side-update"]
        assert "could not check" in parts["update-state"] and not parts["update-card"].strip()
        status = env.updates.status()
        assert status.latest == "0.9.0" and status.checked_at == checked_at
        env.releases.error = None
        result = post_update(client, "check")
        assert result["state"] == "latest" and "Check failed" not in result["parts"]["side-update"]


def test_later_reveal_and_manual_recheck_in_place(env: Env) -> None:
    with env.client() as client:
        post_update(client, "check")
        for action, calls, message in [
            ("reveal", 1, ""),
            ("check", 2, "Kitshot 1.0.0 is available."),
        ]:
            result = post_update(client, "later", version="1.0.0")
            assert result["ok"] and result["state"] == "deferred"
            parts = result["parts"]
            assert not parts["update-card"].strip()
            assert 'action="/update/reveal"' in parts["side-update"]
            assert 'name="next" value="/#update"' in parts["side-update"]
            assert (
                "● v1.0.0" in parts["side-update"]
                and "Show the update again" in parts["side-update"]
            )
            assert "Put off" in parts["side-update"] and "Put off" in parts["update-state"]
            assert "Kitshot 1.0.0 is available" in parts["update-state"]
            result = post_update(client, action)
            assert result["state"] == "available" and env.releases.calls == calls
            assert result["message"] == message
            assert 'id="update"' in result["parts"]["update-card"]
            assert "Put off" not in result["parts"]["update-state"]
        client.post("/update/later", data={"version": "1.0.0"})
        reveal = client.post("/update/reveal")
        assert reveal.status_code == 303 and reveal.headers["location"] == "/#update"
        assert card(client) is not None and env.releases.calls == 2


def test_failed_recheck_keeps_newer_release_and_install_action(env: Env) -> None:
    with env.client(can_install=True) as client:
        post_update(client, "check")
        env.releases.error = "offline"
        result = post_update(client, "check")
        assert "could not ask GitHub" in result["error"] and result["state"] == "available"
        parts = result["parts"]
        assert 'action="/update/install"' in parts["update-card"]
        assert 'href="/#update" title="Kitshot 1.0.0 is out · offline"' in parts["side-update"]
        assert 'Update available · <span class="bad">Check failed' in parts["side-update"]
        assert ' · <span class="bad">could not check</span>' in parts["update-state"]
        assert (
            "Kitshot 1.0.0 is available" in parts["update-state"]
            and "offline" in parts["update-state"]
        )
        parts = post_update(client, "later")["parts"]
        assert 'Put off · <span class="bad">Check failed' in parts["side-update"]
        assert 'Put off · <span class="bad">could not check</span>' in parts["update-state"]
        assert 'title="Show the update again · offline"' in parts["side-update"]


def test_two_manual_requests_share_one_check(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    fetching, joined = threading.Event(), threading.Event()

    def slow(url: str) -> Any:
        fetching.set()
        assert joined.wait(10)
        return env.releases(url)

    env.updates.check_now()
    env.updates.later()
    monkeypatch.setattr(env.updates, "_fetch", slow)
    with env.client() as client, ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(post_update, client, "check")
        assert fetching.wait(10)
        control = side_control(client.get("/").text)
        assert "Checking…" in control and " disabled" in control and "Put off" in control
        flight = env.updates._flight
        assert flight is not None
        result = flight.result.result

        def wait_for_result():
            joined.set()
            return result(timeout=10)

        monkeypatch.setattr(flight.result, "result", wait_for_result)
        second = post_update(client, "check")
        assert first.result(timeout=10) == second
        assert second["state"] == "available" and env.releases.calls == 2  # initial + shared


def test_pages_and_log_report_reuse_current_update_setting(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    with env.client() as client:
        monkeypatch.setattr(env.updates, "enabled", lambda: pytest.fail("settings read twice"))
        for path in ("/club", "/", "/settings/basic", "/settings/advanced", "/hardware", "/log"):
            page = client.get(path)
            assert page.status_code == 200, path
            assert "v0.9.0" in page.text, path
        report = client.get("/log/report")
        assert report.status_code == 200
        assert "installed" in report.text


def test_later_puts_the_offer_off(env: Env) -> None:
    env.updates.check_now()
    with env.client(can_install=True) as client:
        assert 'name="version" value="1.0.0"' in card(client)
        form = {"next": "/", "version": "1.0.0"}
        response = client.post("/update/later", data=form)
        assert response.status_code == 303 and response.headers["location"] == "/"
        assert card(client) is None
        env.releases.tags.append("v1.1.0")
        env.updates.check_now()
        client.post("/update/later", data=form)  # an older dashboard tab
        assert card(client) is not None


def test_forms_work_with_only_the_rendered_token(env: Env) -> None:
    with env.client(can_install=True) as client:
        del client.headers["X-CSRF-Token"]
        token = form_token(client, "/")
        form = {"csrf_token": token, "next": "/gallery"}
        checked = client.post("/update/check", data=form)
        assert checked.status_code == 303
        assert unquote(checked.headers["location"]) == "/gallery?msg=Kitshot 1.0.0 is available."
        later = client.post("/update/later", data={"csrf_token": token, "version": "1.0.0"})
        assert later.status_code == 303 and later.headers["location"] == "/"
        deferred = side_control(client.get("/").text)
        assert f'name="csrf_token" value="{token}"' in deferred
        reveal = client.post(
            "/update/reveal", data={"csrf_token": token, "next": "//elsewhere.test"}
        )
        assert reveal.status_code == 303 and reveal.headers["location"] == "/#update"
        assert card(client) and env.releases.calls == 1


def test_update_now_starts_the_update_and_says_so(env: Env) -> None:
    env.updates.check_now()
    with env.client(can_install=True) as client:
        response = client.post("/update/install")
        assert response.status_code == 200
        assert "Updating Kitshot" in response.text and "1.0.0" in response.text
        assert env.installs == ["Start.bat --update"]


def test_update_now_needs_the_desktop_app_and_a_newer_release(env: Env) -> None:
    with env.client() as client:
        response = client.post("/update/install")
        assert response.status_code == 303 and "cannot update itself" in unquote(
            response.headers["location"]
        )
    with env.client(can_install=True) as client:
        response = client.post("/update/install")  # nothing newer known yet
        assert response.status_code == 303 and env.installs == []
        assert "0.9.0 is the newest version" in unquote(response.headers["location"])


def test_check_now_asks_and_says_what_it_found(env: Env) -> None:
    with env.client() as client:
        response = client.post(
            "/update/check", data={"next": "/settings/advanced?lang=en&err=previous#about"}
        )
        assert response.status_code == 303
        parts = urlsplit(response.headers["location"])
        assert parts.path == "/settings/advanced" and parts.fragment == "about"
        assert parse_qs(parts.query) == {"lang": ["en"], "msg": ["Kitshot 1.0.0 is available."]}
        env.releases.error = "could not reach GitHub: timed out"
        parts = urlsplit(client.post("/update/check").headers["location"])
        assert parts.fragment == "about"
        error = parse_qs(parts.query)["err"][0]
        assert "could not ask GitHub" in error and "timed out" not in error
        # The error itself is under Technical details in About this run.
        page = unescape(client.get("/settings/advanced").text)
        assert "could not reach GitHub: timed out" in page


def test_check_now_without_a_checker_says_so(config_file: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    with client_for(config_file, settings.paths.db_path, token_path="/") as client:
        response = client.post("/update/check")
        assert "does not look for updates" in unquote(response.headers["location"])
        for action in ("check", "later", "reveal"):
            reply = client.post(f"/update/{action}", headers={"Accept": "application/json"})
            assert reply.json() == {"error": "Kitshot does not look for updates here."}
        page = unescape(client.get("/settings/advanced").text)
        assert "Check for updates now" not in page and 'id="update"' not in client.get("/").text


def test_settings_show_the_version_and_the_switch(env: Env) -> None:
    with env.client() as client:
        page = unescape(client.get("/settings/advanced").text)
        assert re.search(r"<th>Version</th><td>0\.9\.0</td>", page)
        assert "not checked yet" in page and "Check for updates now" in page
        assert 'name="updates.check"' in page and "Look for a newer Kitshot once a day" in page
        env.updates.check_now()
        page = unescape(client.get("/settings/advanced").text)
        assert "Kitshot 1.0.0 is available" in page and "checked " in page


def test_the_switch_turns_the_check_off(env: Env) -> None:
    conn = db.connect(env.db_path)
    try:
        settings_history.save(conn, {"updates.check": False}, defaults_path=env.config)
    finally:
        conn.close()
    assert not env.updates.enabled()
    with env.client() as client:
        page = unescape(client.get("/settings/advanced").text)
        assert "not looked for (switched off below)" in page
        # Check now still asks: the user asked.
        location = unquote(client.post("/update/check").headers["location"])
        assert "Kitshot 1.0.0 is available" in location


def test_posts_need_the_form_token(env: Env) -> None:
    env.updates.check_now()
    with env.client(can_install=True) as client:
        del client.headers["X-CSRF-Token"]
        for path in ("/update/install", "/update/later", "/update/check", "/update/reveal"):
            assert client.post(path).status_code == 403
        assert env.installs == []
