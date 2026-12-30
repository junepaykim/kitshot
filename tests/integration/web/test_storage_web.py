"""Settings' Storage card (user, 2026-11-29): Kitshot's model files with their sizes on the
System tab, Delete for one the selected picture style does not use, its unfinished downloads
for one it uses, and nothing while a download runs. The tests' picture style is Animagine
(support/config.py), so RealVisXL is the model not in use."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient
from support.web import KOREAN_WINDOWS, settings_client

from kitshot.core.settings_values import FOUND
from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.settings import load_paths
from kitshot.setup import cleanup, models
from kitshot.setup.models import DownloadStatus, HubCache
from kitshot.web.presentation import HtmlText, create_templates
from kitshot.web.storage_view import StorageView, folder_origin


def make_repo(hub: Path, repo: str, size: int, *, partial: int = 0) -> Path:
    folder = HubCache(hub).repo_dir(repo)
    (folder / "snapshots" / "abc").mkdir(parents=True)
    (folder / "refs").mkdir()
    (folder / "refs" / "main").write_text("abc", encoding="utf-8")
    (folder / "snapshots" / "abc" / "model.safetensors").write_bytes(b"x" * size)
    (folder / "blobs").mkdir()
    if partial:
        (folder / "blobs" / "f00d.incomplete").write_bytes(b"p" * partial)
    return folder


@dataclass
class FakeDownload:
    running: bool = False

    def status(self) -> DownloadStatus:
        return DownloadStatus(running=self.running)

    @contextmanager
    def idle_guard(self) -> Iterator[bool]:
        yield not self.running


@pytest.fixture
def hub(tmp_path: Path) -> Path:
    root = tmp_path / "hub"
    make_repo(root, models.ANIMAGINE, 7_000_000, partial=2_000_000)
    make_repo(root, models.REALVIS, 6_000_000)
    make_repo(root, models.IP_ADAPTER, 3_000_000)
    make_repo(root, models.TAGGER, 1_000_000)
    make_repo(root, "openai/clip-vit-large-patch14", 9_000_000)
    return root


@pytest.fixture
def download() -> FakeDownload:
    return FakeDownload()


@pytest.fixture
def client(config_file: Path, hub: Path, download: FakeDownload) -> Iterator[TestClient]:
    c = settings_client(config_file, model_cache=lambda: HubCache(hub), download=download)
    yield c
    c.close()


def card(page: str) -> str:
    found = re.search(r'<div class="card" id="storage">.*?\n</div>', page, re.DOTALL)
    assert found is not None
    return found[0]


def rows(part: str) -> dict[str, str]:
    """Each model's row by its English name."""
    found = re.findall(r"<tr>\s*<th>(.*?)</th>(.*?)</tr>", part, re.DOTALL)
    return {name.split(",")[0]: html for name, html in found}


def message(response: Any) -> tuple[str, str]:
    location = unquote(response.headers["location"]).split("#", 1)[0]
    kind = "err" if "err=" in location else "msg"
    return kind, location.split(f"{kind}=", 1)[1]


@pytest.mark.parametrize("language", ["en", "ko"])
def test_folder_origins_are_concise(language: str) -> None:
    t = Translator(language)
    assert folder_origin(FOUND, t) == t("settings.folders.found")
    assert folder_origin("config/default.toml", t) == t("settings.folders.config")
    assert folder_origin("config/local.toml", t) == t("settings.folders.custom")


@pytest.mark.parametrize("downloading", [False, True])
def test_model_folder_origin_and_download_lock_markup(downloading: bool) -> None:
    t = Translator("en")
    storage = StorageView(
        cache="D:/example-models/hub",
        models=[],
        downloading=downloading,
        folder="D:/example-models",
        origin="example/default.toml",
        origin_label=folder_origin("example/default.toml", t),
        can_browse=True,
        can_open=True,
    )
    markup = (
        create_templates()
        .get_template("_storage.html")
        .render(
            t=HtmlText(t),
            tr=t,
            storage=storage,
            csrf_token="test-token",
        )
    )
    assert 'title="example/default.toml">Set in config file</span>' in markup
    assert ">example/default.toml<" not in markup
    assert ('name="model_folder" value="D:/example-models"' in markup) is not downloading
    assert ('formaction="/setup/model-folder/reset"' in markup) is not downloading
    assert ('formaction="/setup/model-folder/browse"' in markup) is not downloading
    assert 'action="/folders/open"' in markup


def test_the_system_tab_lists_kitshots_model_files_with_their_sizes(client: TestClient) -> None:
    part = card(client.get("/settings/advanced").text)
    found = rows(part)
    assert list(found) == [
        "Animagine XL 4.0",
        "RealVisXL V5.0",
        "IP-Adapter plus-face",
        "WD EVA02 tagger",
        "Model folder",  # where they are (FEAT-015)
    ]  # not the other program's model in the same cache
    assert "9 MB" in found["Animagine XL 4.0"]  # its unfinished downloads included
    assert "2 MB unfinished" in found["Animagine XL 4.0"]
    assert "6 MB" in found["RealVisXL V5.0"]
    # The tests draw with Animagine: it, IP-Adapter and the tagger are in use; RealVisXL can go.
    for name in ("Animagine XL 4.0", "IP-Adapter plus-face", "WD EVA02 tagger"):
        assert "Used for Players · Staff · Journalists" in found[name]
        assert 'value="remove"' not in found[name]
    assert "Used for" not in found["RealVisXL V5.0"]
    assert 'value="remove"' in found["RealVisXL V5.0"]
    assert "data-confirm=" in found["RealVisXL V5.0"]
    assert 'value="partial"' in found["Animagine XL 4.0"]
    assert "Hugging Face&#39;s default" in part or "Hugging Face's default" in part
    assert "you can choose to delete Python, the models and the pictures" in part


def test_the_card_is_in_korean_on_korean_windows(client: TestClient) -> None:
    part = card(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert "저장 공간" in part and "선수 · 스태프 · 기자에 사용" in part and "지우기" in part


def test_no_card_where_this_process_has_no_model_files(config_file: Path) -> None:
    with settings_client(config_file) as c:
        assert 'id="storage"' not in c.get("/settings/advanced").text


def test_delete_a_model_the_style_does_not_use(client: TestClient, hub: Path) -> None:
    r = client.post(
        "/storage/models",
        data={"repo": models.REALVIS, "action": "remove", "next": "/settings/advanced#storage"},
    )
    assert r.status_code == 303
    assert message(r) == ("msg", "Deleted RealVisXL V5.0, the image model: 6 MB freed.")
    assert r.headers["location"].endswith("#storage")
    assert not HubCache(hub).repo_dir(models.REALVIS).exists()
    assert HubCache(hub).repo_dir(models.ANIMAGINE).is_dir()
    assert "RealVisXL V5.0" not in card(client.get("/settings/advanced").text)


def test_a_model_in_use_is_not_deleted(client: TestClient, hub: Path) -> None:
    for repo in (models.ANIMAGINE, models.IP_ADAPTER, models.TAGGER):
        r = client.post("/storage/models", data={"repo": repo, "action": "remove"})
        assert message(r)[0] == "err"
        assert "The selected picture style uses" in message(r)[1]
        assert HubCache(hub).repo_dir(repo).is_dir()


def test_cutout_protects_its_model_and_updates_the_open_storage_card(
    client: TestClient, hub: Path
) -> None:
    repo = models.CUTOUT_FILE.repo
    folder = make_repo(hub, repo, 100)
    name = "BiRefNet Lite Matting · transparent portrait backgrounds"
    assert 'value="remove"' in rows(card(client.get("/settings/advanced").text))[name]

    for background, removable in (("cutout", False), ("gunzo", False), ("studio", True)):
        saved = client.post("/settings/save", data={"picture.background": background}).json()
        assert saved["ok"]
        row = rows(card(saved["parts"]["storage"]))[name]
        assert ('value="remove"' in row) is removable
        assert ("In use" in row) is not removable
        response = client.post("/storage/models", data={"repo": repo, "action": "remove"})
        assert message(response)[0] == ("msg" if removable else "err")
        assert folder.is_dir() is not removable


def test_unfinished_downloads_of_a_model_in_use_can_go(client: TestClient, hub: Path) -> None:
    r = client.post("/storage/models", data={"repo": models.ANIMAGINE, "action": "partial"})
    assert message(r) == (
        "msg",
        "Deleted the unfinished downloads of Animagine XL 4.0, the image model: 2 MB freed.",
    )
    folder = HubCache(hub).repo_dir(models.ANIMAGINE)
    assert list((folder / "blobs").iterdir()) == []
    assert (folder / "snapshots" / "abc" / "model.safetensors").is_file()


def test_nothing_is_deleted_while_a_download_runs(
    client: TestClient, hub: Path, download: FakeDownload
) -> None:
    download.running = True
    part = card(client.get("/settings/advanced").text)
    assert "<form" not in part
    for action in ("remove", "partial"):
        r = client.post("/storage/models", data={"repo": models.REALVIS, "action": action})
        assert message(r) == ("err", "Wait for the download to finish, then delete.")
    assert HubCache(hub).repo_dir(models.REALVIS).is_dir()


@pytest.mark.parametrize(
    "form",
    [
        {"repo": "openai/clip-vit-large-patch14", "action": "remove"},
        {"repo": "../../etc", "action": "remove"},
        {"repo": models.REALVIS, "action": "everything"},
    ],
)
def test_only_kitshots_models_and_known_actions(
    client: TestClient, hub: Path, form: dict[str, str]
) -> None:
    assert client.post("/storage/models", data=form).status_code == 404
    assert HubCache(hub).repo_dir("openai/clip-vit-large-patch14").is_dir()


def test_deleting_needs_the_pages_token(client: TestClient, hub: Path) -> None:
    del client.headers["X-CSRF-Token"]
    r = client.post("/storage/models", data={"repo": models.REALVIS, "action": "remove"})
    assert r.status_code == 403
    assert HubCache(hub).repo_dir(models.REALVIS).is_dir()


def test_a_file_that_cannot_be_deleted_says_to_restart(
    client: TestClient, hub: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.setup import cleanup

    def in_use(*_: object, **__: object) -> None:
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(cleanup, "remove_tree", in_use)
    r = client.post("/storage/models", data={"repo": models.REALVIS, "action": "remove"})
    kind, text = message(r)
    assert kind == "err" and "Quit Kitshot, start it again" in text
    assert "cannot access" not in text  # the error itself goes to the log


def test_storage_uses_roles_on_initial_render_and_after_both_override_autosaves(
    client: TestClient, hub: Path
) -> None:
    make_repo(hub, models.ZIMAGE_TURBO, 1_000)
    saved = client.post(
        "/settings/save",
        data={
            "style.model": "realvis",
            "style.staff_model": "animagine",
            "style.journalist_model": "animagine",
        },
    ).json()
    assert saved["ok"]
    for html in (saved["parts"]["storage"], client.get("/settings/advanced").text):
        current = rows(card(html))
        assert ">Used for Players</span>" in current["RealVisXL V5.0"]
        assert "Used for Staff · Journalists" in current["Animagine XL 4.0"]
        assert "Used for Players · Staff · Journalists" in current["IP-Adapter plus-face"]
        assert "Used for Players · Staff · Journalists" in current["WD EVA02 tagger"]
        assert "Used for" not in current["Z-Image-Turbo"]
        assert 'value="remove"' in current["Z-Image-Turbo"]

    saved = client.post("/settings/save", data={"style.journalist_model": "zimage_turbo"}).json()
    assert saved["ok"]
    current = rows(card(saved["parts"]["storage"]))
    assert ">Used for Staff</span>" in current["Animagine XL 4.0"]
    assert "Staff · Journalists" not in current["Animagine XL 4.0"]
    assert ">Used for Journalists</span>" in current["Z-Image-Turbo"]
    assert "Used for Players · Staff" in current["IP-Adapter plus-face"]
    assert "Journalists" not in current["IP-Adapter plus-face"]
    assert "Used for Players · Staff · Journalists" in current["WD EVA02 tagger"]

    saved = client.post(
        "/settings/save",
        data={"style.staff_model": "same"},
        headers=KOREAN_WINDOWS,
    ).json()
    assert saved["ok"]
    current = card(saved["parts"]["storage"])
    assert "선수 · 스태프에 사용" in current and "기자에 사용" in current
    assert 'value="partial"' not in current  # Animagine is now removable as a whole.


def test_stale_storage_remove_is_refused_for_disabled_target_and_shared_dependencies(
    client: TestClient, hub: Path
) -> None:
    make_repo(hub, models.ZIMAGE_TURBO, 1_000)
    saved = client.post("/settings/save", data={"style.model": "zimage_turbo"}).json()
    assert saved["ok"]
    initial = rows(card(saved["parts"]["storage"]))
    # Save the old delete form fields before another Settings request assigns RealVisXL again.
    stale_forms = []
    for name in ("RealVisXL V5.0", "IP-Adapter plus-face"):
        form = initial[name]
        assert 'value="remove"' in form and "data-confirm=" in form
        stale_forms.append(dict(re.findall(r'name="(csrf_token|repo|next)" value="([^"]+)"', form)))

    saved = client.post(
        "/settings/save",
        data={"style.staff_model": "realvis", "staff.enabled": "", "media.press_officers": ""},
    ).json()
    assert saved["ok"]
    current = rows(card(saved["parts"]["storage"]))
    for name in ("RealVisXL V5.0", "IP-Adapter plus-face"):
        assert ">Used for Staff</span>" in current[name]
        assert 'value="remove"' not in current[name]

    for form in stale_forms:
        assert set(form) == {"csrf_token", "repo", "next"}
        response = client.post("/storage/models", data={**form, "action": "remove"})
        assert response.status_code == 303 and message(response)[0] == "err"
        assert HubCache(hub).repo_dir(form["repo"]).is_dir()

    saved = client.post("/settings/save", data={"style.staff_model": "same"}).json()
    assert saved["ok"]
    current = rows(card(saved["parts"]["storage"]))
    assert "Used for Players · Staff · Journalists" in current["Z-Image-Turbo"]
    assert 'value="remove"' in current["IP-Adapter plus-face"]
    assert 'value="remove"' not in current["WD EVA02 tagger"]
    for form in stale_forms:
        assert (
            message(client.post("/storage/models", data={**form, "action": "remove"}))[0] == "msg"
        )
        assert not HubCache(hub).repo_dir(form["repo"]).exists()


def test_full_storage_delete_excludes_settings_writes_until_the_files_are_removed(
    client: TestClient, config_file: Path, hub: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    remove_model = cleanup.remove_model
    seen = []

    def remove_with_competing_write(cache: HubCache, repo: str) -> None:
        with (
            closing(db.connect(load_paths(config_file).db_path, busy_timeout_ms=0)) as other,
            pytest.raises(sqlite3.OperationalError, match="locked"),
            db.transaction(other),
        ):
            pytest.fail("Settings acquired a write lock during model deletion")
        seen.append(repo)
        remove_model(cache, repo)

    monkeypatch.setattr(cleanup, "remove_model", remove_with_competing_write)
    response = client.post("/storage/models", data={"repo": models.REALVIS, "action": "remove"})
    assert message(response)[0] == "msg" and seen == [models.REALVIS]
    assert not HubCache(hub).repo_dir(models.REALVIS).exists()
    saved = client.post("/settings/save", data={"style.staff_model": "realvis"}).json()
    assert saved["ok"]
