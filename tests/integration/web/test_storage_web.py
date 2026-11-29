"""Settings' Storage card (user, 2026-11-29): Kitshot's model files with their sizes on the
System tab, Delete for one the selected picture style does not use, its unfinished downloads
for one it uses, and nothing while a download runs. The tests' picture style is Animagine
(support/config.py), so RealVisXL is the model not in use."""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
from factories import NEWGEN, RIVAL, player
from fastapi.testclient import TestClient
from support.web import BASE, KOREAN_WINDOWS, fake_worker, synced

from kitshot.setup import models
from kitshot.setup.models import DownloadStatus, HubCache
from kitshot.web.app import AppContext, create_app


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


@pytest.fixture
def hub(tmp_path: Path) -> Path:
    root = tmp_path / "hub"
    make_repo(root, models.ANIMAGINE, 7_000_000, partial=2_000_000)
    make_repo(root, models.REALVIS, 6_000_000)
    make_repo(root, models.IP_ADAPTER, 3_000_000)
    make_repo(root, models.TAGGER, 1_000_000)
    make_repo(root, "openai/clip-vit-large-patch14", 9_000_000)
    return root


def make_client(config_file: Path, **kw: Any) -> TestClient:
    world = [player(1001, name="Mine"), player(NEWGEN + 2, ca=90, pa=152, club_id=RIVAL)]
    db_path = synced(config_file, world)
    ctx = AppContext(db_path, config_file, fake_worker(config_file, db_path), **kw)
    c = TestClient(create_app(ctx), base_url=BASE, follow_redirects=False)
    token = re.search(r'name="csrf_token" value="([^"]+)"', c.get("/settings").text)
    assert token is not None
    c.headers["X-CSRF-Token"] = token[1]
    return c


@pytest.fixture
def download() -> FakeDownload:
    return FakeDownload()


@pytest.fixture
def client(config_file: Path, hub: Path, download: FakeDownload) -> Iterator[TestClient]:
    c = make_client(config_file, model_cache=lambda: HubCache(hub), download=download)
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


def test_the_system_tab_lists_kitshots_model_files_with_their_sizes(client: TestClient) -> None:
    part = card(client.get("/settings/advanced").text)
    found = rows(part)
    assert list(found) == [
        "Animagine XL 4.0",
        "RealVisXL V5.0",
        "IP-Adapter plus-face",
        "WD EVA02 tagger",
    ]  # not the other program's model in the same cache
    assert "9 MB" in found["Animagine XL 4.0"]  # its unfinished downloads included
    assert "2 MB unfinished" in found["Animagine XL 4.0"]
    assert "6 MB" in found["RealVisXL V5.0"]
    # The tests draw with Animagine: it, IP-Adapter and the tagger are in use; RealVisXL can go.
    for name in ("Animagine XL 4.0", "IP-Adapter plus-face", "WD EVA02 tagger"):
        assert "In use" in found[name]
        assert 'value="remove"' not in found[name]
    assert "In use" not in found["RealVisXL V5.0"]
    assert 'value="remove"' in found["RealVisXL V5.0"]
    assert "data-confirm=" in found["RealVisXL V5.0"]
    assert 'value="partial"' in found["Animagine XL 4.0"]
    assert "you can choose to delete Python, the models and the pictures" in part


def test_the_card_is_in_korean_on_korean_windows(client: TestClient) -> None:
    part = card(client.get("/settings/advanced", headers=KOREAN_WINDOWS).text)
    assert "저장 공간" in part and "사용 중" in part and "지우기" in part


def test_no_card_where_this_process_has_no_model_files(config_file: Path) -> None:
    with make_client(config_file) as c:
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

    for background, removable in (("cutout", False), ("studio", True)):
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
