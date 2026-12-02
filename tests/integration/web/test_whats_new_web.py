"""What's new on the pages: opened once after an update, never on a first install, while
setting up or with the switch off; /whats-new/seen remembers it apart from the settings."""

from __future__ import annotations

import re
from html import unescape
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from support.web import KOREAN_WINDOWS, client_for, response_form_token

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import settings_history
from kitshot.runtime.update_service import UpdateService
from kitshot.web import whats_new

DIALOG = re.compile(r'<dialog class="whats-new" id="whats-new"[^>]*>', re.DOTALL)


class Env:
    def __init__(self, config_file: Path, tmp_path: Path, version: str) -> None:
        self.config = config_file
        settings = load_settings(defaults_path=config_file)
        self.db_path = settings.paths.db_path
        self.data_dir = settings.paths.data_dir
        db.connect(self.db_path).close()
        self.root = tmp_path / "app"
        self.root.mkdir(parents=True, exist_ok=True)
        self.fm = tmp_path / "fm"
        self.fm.mkdir(exist_ok=True)  # FM27's folder is there: set up
        self.install(version)

    def install(self, version: str) -> None:
        (self.root / "pyproject.toml").write_text(
            f'[project]\nname = "kitshot"\nversion = "{version}"\n', encoding="utf-8"
        )

    def client(self, *, token: bool = True) -> TestClient:
        updates = UpdateService(self.data_dir, lambda: False, root=self.root, fetch=lambda url: [])
        client = client_for(self.config, self.db_path, updates=updates, token_path=None)
        if token:
            client.headers["X-CSRF-Token"] = response_form_token(
                client.get("/settings"), script=True
            )
        return client

    def connect(self):  # type: ignore[no-untyped-def]
        return db.connect(self.db_path)

    def show_setting(self) -> bool:
        conn = self.connect()
        try:
            return load_settings(conn, self.config).updates.show_whats_new
        finally:
            conn.close()


def dialog(client: TestClient, path: str = "/players", **kw: object) -> str | None:
    page = unescape(client.get(path, **kw).text)  # type: ignore[arg-type]
    m = DIALOG.search(page)
    return m[0] if m else None


def opens(client: TestClient, path: str = "/players") -> bool:
    found = dialog(client, path)
    return found is not None and "data-auto" in found


@pytest.fixture
def env(config_file: Path, tmp_path: Path) -> Env:
    return Env(config_file, tmp_path, "0.2.0")


def upgraded(env: Env, to: str = "0.3.0") -> None:
    """0.2.0 was seen, then this folder became `to`."""
    with env.client():
        pass
    assert whats_new.last_seen(env.data_dir) == "0.2.0"
    env.install(to)


def test_a_first_install_records_the_version_without_opening(env: Env) -> None:
    with env.client() as client:
        assert not opens(client)
        assert dialog(client) is not None  # the version in the sidebar still opens it
        assert "data-whats-new-open" in client.get("/players").text
    assert whats_new.last_seen(env.data_dir) == "0.2.0"


def test_an_upgrade_opens_it_once_until_seen(env: Env) -> None:
    upgraded(env)
    with env.client() as client:
        assert opens(client) and opens(client)  # until it is closed
        page = unescape(client.get("/players").text)
        assert "What's new in v0.3.0" in page and "Fewer extreme close-ups." in page
        assert "새로운 점" in unescape(client.get("/players", headers=KOREAN_WINDOWS).text)
        assert client.post("/whats-new/seen").status_code == 204
        assert not opens(client)
        assert dialog(client) is not None
    assert whats_new.last_seen(env.data_dir) == "0.3.0"
    assert env.show_setting() is True


def test_a_jump_folds_the_skipped_releases(config_file: Path, tmp_path: Path) -> None:
    env = Env(config_file, tmp_path, "0.1.0")
    with env.client():
        pass
    assert whats_new.last_seen(env.data_dir) == "0.1.0"
    env.install("0.3.0")
    with env.client() as client:
        page = unescape(client.get("/players").text)
    assert 'class="wn-older"' in page and "v0.2.0" in page


def test_closing_with_the_box_ticked_turns_the_switch_off(env: Env) -> None:
    upgraded(env)
    with env.client() as client:
        assert client.post("/whats-new/seen", data={"auto": "0"}).status_code == 204
        assert env.show_setting() is False
        env.install("0.4.0")  # newer notes, but the switch is off
    with env.client() as client:
        assert not opens(client)
        assert "data-wn-hide checked" in (unescape(client.get("/players").text))
    assert whats_new.last_seen(env.data_dir) == "0.4.0"  # recorded quietly


def test_the_switch_off_never_opens_it(env: Env) -> None:
    conn = env.connect()
    try:
        settings_history.save(conn, {"updates.show_whats_new": False}, defaults_path=env.config)
    finally:
        conn.close()
    upgraded(env)
    with env.client() as client:
        assert not opens(client)


def test_not_while_setting_up(env: Env) -> None:
    upgraded(env)
    env.fm.rmdir()  # FM27's folder has gone: setup asks for it again
    with env.client() as client:
        assert not opens(client)
    assert whats_new.last_seen(env.data_dir) == "0.2.0"  # waits for a later page
    env.fm.mkdir()
    with env.client() as client:
        assert opens(client)


def test_seen_needs_the_csrf_token(env: Env) -> None:
    upgraded(env)
    with env.client(token=False) as client:
        assert client.post("/whats-new/seen").status_code == 403
    assert whats_new.last_seen(env.data_dir) == "0.2.0"


def test_reset_and_undo_do_not_bring_it_back(env: Env) -> None:
    upgraded(env)
    with env.client() as client:
        client.post("/whats-new/seen", data={"auto": "0"})
        conn = env.connect()
        try:
            settings_history.undo(conn, defaults_path=env.config)
            assert env.show_setting() is True
            settings_history.save_defaults(conn, defaults_path=env.config)
        finally:
            conn.close()
        assert not opens(client)
    assert whats_new.last_seen(env.data_dir) == "0.3.0"


def test_the_setting_is_on_the_system_tab(env: Env) -> None:
    with env.client() as client:
        page = unescape(client.get("/settings/advanced").text)
    assert 'name="updates.show_whats_new"' in page
    assert "Show what's new after an update" in page


def test_a_downgrade_keeps_the_newer_version_seen(env: Env) -> None:
    upgraded(env, "0.3.0")
    with env.client() as client:
        client.post("/whats-new/seen")
    env.install("0.2.0")
    with env.client() as client:
        assert not opens(client)
    assert whats_new.last_seen(env.data_dir) == "0.3.0"


def test_the_bundled_notes_have_both_languages() -> None:
    notes = whats_new.bundled_notes()
    assert notes, "kitshot/data/whats_new.toml is empty or unreadable"
    for release in notes:
        assert release.lines("en") and release.lines("ko"), release.version
        assert [k for k, _ in release.lines("en")] == [k for k, _ in release.lines("ko")]


def test_v040_upgrade_renders_all_note_groups_in_both_languages(
    config_file: Path, tmp_path: Path
) -> None:
    env = Env(config_file, tmp_path, "0.3.0")
    with env.client():
        pass
    env.install("0.4.0")
    with env.client() as client:
        assert opens(client)
        en = unescape(client.get("/players").text)
        ko = unescape(client.get("/players", headers=KOREAN_WINDOWS).text)
    for page, heading, highlights in (
        (
            en,
            "Three highlights at a glance",
            [
                "New My Club page",
                "Upload your own portraits",
                "Much faster image generation",
            ],
        ),
        (
            ko,
            "바쁜 현대인을 위한 3줄 요약",
            [
                "내 구단 페이지 추가",
                "개인 선수 화면에서 사진 직접 등록 기능 추가",
                "이미지 생성 속도 대폭 증가",
            ],
        ),
    ):
        body = page.split('<div class="wn-body">', 1)[1]
        first_group = re.search(r"<h3>(.*?)</h3>\s*<ul>(.*?)</ul>", body, re.DOTALL)
        assert first_group and first_group[1] == heading
        assert re.findall(r"<li>(.*?)</li>", first_group[2]) == highlights
    for heading in ("What's new in v0.4.0", "New", "Improved", "Default changes", "Fixed", "Notes"):
        assert f">{heading}" in en or heading in en
    for heading in ("v0.4.0 새로운 점", "새 기능", "개선", "기본 설정 변경", "수정", "참고 사항"):
        assert heading in ko
