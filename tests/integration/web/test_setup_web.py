"""First-run setup and hardware settings in the web UI (Phase 10), through FastAPI's client.

The exit test, without a browser: with no folder set or found, the UI asks for it, refuses a
wrong folder, takes the right one and syncs without a restart; the models download after one
confirmation; Auto-configure changes nothing on a 16 GB card, and on a faked 8 GB card applies
the low preset, which one Undo puts back.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
import textwrap
from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from factories import player, snapshot
from fastapi.testclient import TestClient
from support.config import old_style
from support.web import KOREAN_WINDOWS, client_for, fake_worker

from kitshot.core.records import Snapshot
from kitshot.persistence import db, masks
from kitshot.persistence.settings import DEFAULTS_PATH, load_settings, set_overrides
from kitshot.runtime.sync_service import SyncService
from kitshot.runtime.worker_service import WorkerService
from kitshot.setup import model_catalog, models
from kitshot.setup.hardware import Hardware
from kitshot.setup.models import (
    ConfiguredModelsStatus,
    DownloadStatus,
    HubCache,
    ModelDownload,
    ModelsStatus,
    files_for,
)

GIB = 2**30


class FakeSource:
    def load(self, path: Path) -> Snapshot:
        return snapshot([player(1001, name="Mine Player", age=29)], file_name=path.name)


class Poller:
    def __init__(self) -> None:
        self.woken = 0

    def wake(self) -> None:
        self.woken += 1

    def status(self) -> None:
        return None


@dataclass
class Download:
    """Stands in for models.ModelDownload."""

    started: int = 0
    now: DownloadStatus = field(default_factory=DownloadStatus)
    models: list[str] = field(default_factory=list)
    """The single model of each single-model or cutout download."""
    plans: list[ModelsStatus | ConfiguredModelsStatus] = field(default_factory=list)

    def start(self, model: str) -> bool:
        return self._start((model,), 1000, 3)

    def start_approved(self, snapshot: ModelsStatus | ConfiguredModelsStatus) -> bool:
        keys = (
            snapshot.active_models
            if isinstance(snapshot, ConfiguredModelsStatus)
            else (snapshot.model,)
        )
        if not self._start(keys, snapshot.missing_bytes, len(snapshot.missing)):
            return False
        self.plans.append(snapshot)
        return True

    def _start(self, keys: tuple[str, ...], total: int, files: int) -> bool:
        if self.now.running:
            return False
        self.started += 1
        model = keys[0] if len(keys) == 1 else None
        if model is not None:
            self.models.append(model)
        self.now = DownloadStatus(
            running=True, model=model, model_keys=keys, total_bytes=total, files=files
        )
        return True

    def status(self) -> DownloadStatus:
        return self.now


@dataclass
class Env:
    client: TestClient
    config: Path
    tmp: Path
    syncer: SyncService
    poller: Poller
    asked: list[int]

    def settings(self) -> Any:
        return load_settings(defaults_path=self.config)

    def conn(self) -> sqlite3.Connection:
        return db.connect(self.settings().paths.db_path)

    def one(self, sql: str, *args: Any) -> Any:
        c = self.conn()
        try:
            row = c.execute(sql, args).fetchone()
            return None if row is None else row[0]
        finally:
            c.close()

    def follow(self, response: Any) -> str:
        assert response.status_code == 303, response.text
        page = self.client.get(response.headers["location"])
        assert page.status_code == 200
        return page.text


def write_config(tmp: Path) -> Path:
    """The defaults with FM27's user folder empty (not set), and nothing found on this PC (the
    tests' `no_folder_detection`)."""
    text = old_style(DEFAULTS_PATH.read_text(encoding="utf-8"))
    text = text.replace('data_dir = "data"', f'data_dir = "{(tmp / "data").as_posix()}"')
    config = tmp / "config" / "test.toml"
    config.parent.mkdir()
    config.write_text(text, encoding="utf-8")
    return config


def fm27(root: Path) -> Path:
    """An FM27 folder with one save, written a while ago (so it has settled)."""
    folder = root / "Documents" / "Sports Interactive" / "Football Manager 27"
    (folder / "games").mkdir(parents=True)
    save = folder / "games" / "career.fm"
    save.write_bytes(b"save")
    os.utime(save, (1_700_000_000, 1_700_000_000))
    return folder


def make_env(
    tmp: Path,
    *,
    models_status: Callable[[str], models.ModelsStatus] | None = None,
    download: Download | ModelDownload | None = None,
    card: Hardware | None = None,
    browse: Callable[[str | None], str | None] | None = None,
) -> Env:
    config = write_config(tmp)
    settings = load_settings(defaults_path=config)
    worker = fake_worker(config, settings.paths.db_path)
    syncer = SyncService(settings.paths.db_path, FakeSource, defaults_path=config)
    poller = Poller()
    asked: list[int] = []

    def ask() -> Hardware:
        asked.append(1)
        assert card is not None
        return card

    client = client_for(
        config,
        settings.paths.db_path,
        worker,
        syncer=syncer,
        poller=poller,
        token_path="/",
        models=models_status,
        download=download,
        hardware=ask if card is not None else None,
        browse=browse,
        # The folders are real temporary ones, so this system's path rules (Windows's on
        # Windows); Linux's elsewhere, WSL included, as before.
        platform="windows" if os.name == "nt" else "linux",
    )
    return Env(client, config, tmp, syncer, poller, asked)


@pytest.fixture
def env(tmp_path: Path) -> Env:
    return make_env(tmp_path)


# --- 10a: FM27's folder ---------------------------------------------------------------------


def test_without_a_folder_every_page_says_so_and_the_dashboard_asks(env: Env) -> None:
    text = env.client.get("/").text
    # The first-run guide (Phase 12f) asks for it as its first step.
    assert "Getting started" in text and "<strong>FM27's folder</strong>" in text
    assert 'action="/setup/folder"' in text
    assert "Browse…" not in text and "Browse cannot open a window from here" in text
    for url in ("/players", "/review", "/settings"):
        assert "FM27's folder was not found." in env.client.get(url).text, url


def test_a_wrong_folder_is_refused_and_named(env: Env) -> None:
    wrong = env.tmp / "Football Manager 26"
    wrong.mkdir()
    r = env.client.post("/setup/folder", data={"folder": str(wrong), "next": "/"})
    text = env.follow(r)
    assert "Not FM27&#39;s folder" in text and "has no games folder" in text
    assert f'value="{wrong}"' in text  # kept in the box, to correct
    assert not (env.config.parent / "local.toml").exists()
    assert env.settings().paths.fm_user_dir is None
    text = env.follow(env.client.post("/setup/folder", data={"folder": "", "next": "/"}))
    assert "Enter FM27&#39;s folder" in text


def test_the_right_folder_is_saved_and_synced_without_a_restart(env: Env) -> None:
    folder = fm27(env.tmp)
    r = env.client.post("/setup/folder", data={"folder": str(folder / "games"), "next": "/"})
    assert r.status_code == 303 and r.headers["location"].startswith("/?msg=")
    env.syncer.join(10)
    text = env.client.get(r.headers["location"]).text
    assert "That is FM27&#39;s games folder" in text and "Reading the newest save now" in text
    local = env.config.parent / "local.toml"
    assert f"fm_user_dir = '{folder}'" in local.read_text(encoding="utf-8")
    s = env.settings()
    assert s.paths.fm_user_dir == folder and s.paths.origins["paths.fm_user_dir"] == str(local)
    assert env.poller.woken == 1
    # The sync ran straight away, from the new folder, with no restart.
    status = env.syncer.status()
    assert status.error is None and (status.message or "").startswith("Synced career.fm")
    assert env.one("SELECT COUNT(*) FROM careers") == 1
    # The dashboard words what it did from its numbers, not the English line (Phase 17e).
    queued = env.one("SELECT COUNT(*) FROM jobs WHERE status = 'queued'")
    assert queued > 0 and status.numbers["queued"] == queued
    page = env.client.get("/").text
    assert f'<span class="badge">{queued:,} queued</span>' in page
    assert "Synced career.fm" not in page
    assert "Set up:" not in env.client.get("/").text
    assert "Set up:" not in env.client.get("/players").text


def test_with_the_folder_in_its_usual_place_nothing_asks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = fm27(tmp_path)
    monkeypatch.setattr(
        "kitshot.persistence.settings.detect_folder",
        lambda key: folder if key == "paths.fm_user_dir" else None,
    )
    env = make_env(tmp_path)
    assert "Set up:" not in env.client.get("/").text
    assert "found on this PC" in env.client.get("/settings/advanced").text


def test_a_folder_that_was_moved_is_asked_for_again(env: Env) -> None:
    (env.config.parent / "local.toml").write_text(
        f"[paths]\nfm_user_dir = '{env.tmp / 'moved away'}'\n", encoding="utf-8"
    )
    assert "is not there any more" in env.client.get("/").text
    assert "is not there any more" in env.client.get("/players").text


def test_the_folder_can_be_changed_from_settings(env: Env) -> None:
    first = fm27(env.tmp / "one")
    second = fm27(env.tmp / "two")
    env.follow(env.client.post("/setup/folder", data={"folder": str(first), "next": "/settings"}))
    env.syncer.join(10)
    page = env.client.get("/settings/advanced").text
    assert f'value="{first}"' in page and 'action="/setup/folder"' in page
    r = env.client.post("/setup/folder", data={"folder": str(second), "next": "/settings"})
    assert r.headers["location"].startswith("/settings?msg=")
    env.syncer.join(10)
    assert env.settings().paths.fm_user_dir == second
    text = (env.config.parent / "local.toml").read_text(encoding="utf-8")
    assert str(second) in text and str(first) not in text


def test_the_local_files_other_keys_are_kept(env: Env) -> None:
    local = env.config.parent / "local.toml"
    local.write_text(
        "# mine\n[paths]\nfm_install_dir = '/games/FM27'\nfm_user_dir = '/old'\n", encoding="utf-8"
    )
    folder = fm27(env.tmp)
    env.follow(env.client.post("/setup/folder", data={"folder": str(folder), "next": "/"}))
    env.syncer.join(10)
    assert local.read_text(encoding="utf-8") == (
        f"# mine\n[paths]\nfm_install_dir = '/games/FM27'\nfm_user_dir = '{folder}'\n"
    )


def test_setup_posts_need_the_form_token(env: Env) -> None:
    folder = fm27(env.tmp)
    del env.client.headers["X-CSRF-Token"]
    r = env.client.post("/setup/folder", data={"folder": str(folder)})
    assert r.status_code == 403
    r = env.client.post(
        "/setup/folder",
        data={"folder": str(folder), "csrf_token": "x"},
        headers={"Origin": "http://evil.example"},
    )
    assert r.status_code == 403
    assert not (env.config.parent / "local.toml").exists()


def test_browse_opens_the_dialog_on_this_pc(tmp_path: Path) -> None:
    folder = fm27(tmp_path)
    answers = iter([None, str(folder)])
    starts: list[str | None] = []

    def browse(start: str | None) -> str | None:
        starts.append(start)
        return next(answers)

    env = make_env(tmp_path, browse=browse)
    assert "Browse…" in env.client.get("/").text
    text = env.follow(env.client.post("/setup/browse", data={"folder": "", "next": "/"}))
    assert "No folder chosen." in text and env.settings().paths.fm_user_dir is None
    text = env.follow(env.client.post("/setup/browse", data={"folder": "C:/x", "next": "/"}))
    env.syncer.join(10)
    assert env.settings().paths.fm_user_dir == folder
    assert starts == [None, "C:/x"]


def test_browse_where_no_dialog_can_open(env: Env) -> None:
    text = env.follow(env.client.post("/setup/browse", data={"next": "/"}))
    assert "Browse is not available here" in text


# --- 10b: the models --------------------------------------------------------------------------


def download_confirmation(page: str) -> dict[str, str]:
    match = re.search(r'name="download_token" value="([0-9a-f]{64})"', page)
    assert match is not None
    return {"confirm": "download", "download_token": match.group(1)}


@pytest.fixture
def upstream_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """The original-path cache and child fixtures write upstream files only."""
    monkeypatch.setattr(model_catalog, "COMPACT_PINS", {})


def test_missing_models_ask_for_one_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_catalog: None
) -> None:
    hub = HubCache(tmp_path / "hub")
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    download = Download()
    folder = fm27(tmp_path)
    env = make_env(tmp_path, models_status=lambda m: models.status(m, hub), download=download)
    env.follow(env.client.post("/setup/folder", data={"folder": str(folder), "next": "/"}))
    env.syncer.join(10)

    text = env.client.get("/").text
    assert "<strong>Picture models</strong>" in text and "Download 11.6 GB" in text
    assert str(hub.root) in text and "Free space there" in text
    assert (
        "Model files are missing for Animagine XL 4.0 (11.6 GB)" in env.client.get("/players").text
    )
    # Nothing starts without the confirmation (AGENTS.md hard rule 4).
    text = env.follow(env.client.post("/setup/models", data={}))
    assert "Not downloaded" in text and download.started == 0
    assert 'name="model" value="animagine"' not in text
    yes = download_confirmation(text)
    csrf = env.client.headers.pop("X-CSRF-Token")
    assert env.client.post("/setup/models", data=yes).status_code == 403
    env.client.headers["X-CSRF-Token"] = csrf
    assert download.started == 0
    text = env.follow(env.client.post("/setup/models", data=yes))
    assert "Downloading the models (11.6 GB)" in text and download.models == ["animagine"]
    [snapshot] = download.plans
    assert snapshot.missing == files_for("animagine") and snapshot.cache == hub.root
    assert "<progress" in env.client.get("/status").text
    text = env.follow(env.client.post("/setup/models", data=yes))
    assert "running already" in text and download.started == 1

    # Finished: the files are there, the panel says so once and the banner goes.
    for f in files_for("animagine"):
        repo = hub.repo_dir(f.repo)
        (repo / "refs").mkdir(parents=True, exist_ok=True)
        (repo / "refs" / "main").write_text("c0", encoding="utf-8")
        (repo / "snapshots" / "c0" / f.filename).parent.mkdir(parents=True, exist_ok=True)
        (repo / "snapshots" / "c0" / f.filename).write_bytes(b"x")
    download.now = DownloadStatus(finished=True, total_bytes=1000, done_bytes=1000)
    assert re.search(
        r"<strong>Picture models</strong>\s*Downloaded\.", env.client.get("/status").text
    )
    assert "Set up:" not in env.client.get("/players").text


def test_not_enough_space_disables_the_download(tmp_path: Path) -> None:
    space = 10**12

    def available(model: str) -> models.ModelsStatus:
        files = files_for(model)
        return models.ModelsStatus(model, tmp_path, files, files, free_bytes=space)

    download = Download()
    env = make_env(tmp_path, models_status=available, download=download)
    yes = download_confirmation(env.client.get("/status").text)
    space = 10**9  # changed after the page was rendered, while the manifest stays the same
    text = env.client.get("/status").text
    assert "Not enough free space" in text and "disabled" in text
    assert download_confirmation(text) == yes
    text = env.follow(env.client.post("/setup/models", data=yes))
    assert "Not enough free space" in text and download.started == 0


def put_files(hub: HubCache, model: str) -> None:
    for f in files_for(model):
        target = hub.repo_dir(f.repo) / "snapshots" / "c0" / f.filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x")
        (hub.repo_dir(f.repo) / "refs").mkdir(exist_ok=True)
        (hub.repo_dir(f.repo) / "refs" / "main").write_text("c0", encoding="utf-8")


def test_cutout_requires_separate_download_and_batch_actions(tmp_path: Path) -> None:
    from support.web import synced

    download = Download()
    ready = False

    def model_status(key: str) -> models.ModelsStatus:
        files = files_for(key)
        return models.ModelsStatus(key, tmp_path, files, () if ready else files, free_bytes=10**12)

    env = make_env(tmp_path, models_status=model_status, download=download)
    synced(env.config, [player(1001)])
    settings = env.settings()
    master = settings.paths.data_dir / "masters" / "current.webp"
    master.parent.mkdir(exist_ok=True)
    master.write_bytes(b"test master")
    with closing(env.conn()) as conn:
        career_id = db.active_career_id(conn)
        conn.execute(
            "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
            "negative_prompt,seed,master_path,check_result,is_current,created_at)"
            " VALUES (?,1001,1,'initial','a','test','p','n',1,'masters/current.webp',?,1,'now')",
            (career_id, '{"passed":true}'),
        )
    from unittest.mock import patch

    with patch.object(WorkerService, "wake") as drawing_worker:
        save = env.client.post("/settings/save", data={"picture.background": "cutout"})
        drawing_worker.assert_not_called()
    assert save.json()["ok"] and not download.models
    assert env.poller.woken == 1
    page = env.client.get("/settings/basic").text
    assert 'formaction="/settings/cutout/download"' in page and "89 MB" in page
    batch = {"career_id": str(career_id), "next": "/settings/basic"}
    env.client.post("/settings/cutout/batch", data=batch)
    env.client.post("/settings/cutout/download", data={"confirm": "no"})
    assert not download.models and env.one("SELECT COUNT(*) FROM image_masks") == 0
    approval = re.search(r'name="cutout_download_token" value="([0-9a-f]{64})"', page)
    assert approval is not None
    env.client.post(
        "/settings/cutout/download",
        data={"confirm": "download", "cutout_download_token": approval[1]},
    )
    assert download.models == [masks.MODEL]
    assert "Downloading" in env.client.get("/settings/cutout/status").text
    ready = True
    download.now = DownloadStatus(finished=True, model=masks.MODEL)
    assert "Convert existing portraits (1)" in env.client.get("/settings/cutout/status").text
    env.client.post("/settings/cutout/batch", data={"career_id": str(career_id + 1)})
    assert env.one("SELECT COUNT(*) FROM image_masks") == 0
    for _ in range(2):
        response = env.client.post("/settings/cutout/batch", data=batch)
        assert response.status_code == 303
    assert env.one("SELECT COUNT(*) FROM image_masks WHERE status='queued'") == 1
    assert "Convert existing portraits (0)" in env.client.get("/settings/cutout/status").text
    env.client.post("/settings/save", data={"picture.background": "studio"})
    assert 'formaction="/settings/cutout/batch"' not in env.client.get("/settings/basic").text
    assert env.poller.woken == 2
    for action in ("undo", "redo"):
        assert env.client.post("/settings", data={"action": action}).status_code == 303
    assert env.poller.woken == 4
    # The 건조폼 card uses the same masks.
    env.client.post("/settings/save", data={"picture.background": "gunzo"})
    assert 'formaction="/settings/cutout/batch"' in env.client.get("/settings/basic").text


@pytest.mark.parametrize("drift", ["destination", "missing", "catalog", "space", "before_start"])
def test_cutout_download_rechecks_rendered_proposal(tmp_path: Path, drift: str) -> None:
    from kitshot.setup.model_download import DownloadPlanChanged

    download = Download()
    current = ModelsStatus(
        masks.MODEL, tmp_path / "A", files_for(masks.MODEL), files_for(masks.MODEL), 10**12
    )

    def model_status(key: str) -> ModelsStatus:
        if key == masks.MODEL:
            return current
        return ModelsStatus(key, tmp_path / "A", files_for(key), files_for(key), 10**12)

    env = make_env(tmp_path, models_status=model_status, download=download)
    env.client.post("/settings/save", data={"picture.background": "cutout"})
    page = env.client.get("/settings/basic").text
    assert str(current.cache) in page and current.files[0].label in page
    match = re.search(r'name="cutout_download_token" value="([0-9a-f]{64})"', page)
    assert match is not None
    approval = {"confirm": "download", "cutout_download_token": match[1]}
    before = env.settings()
    original_start = download.start_approved
    if drift == "destination":
        current = replace(current, cache=tmp_path / "B")
    elif drift == "missing":
        current = replace(current, missing=())
    elif drift == "catalog":
        files = (replace(current.files[0], size=current.files[0].size + 1),)
        current = replace(current, files=files, missing=files)
    elif drift == "space":
        current = replace(current, free_bytes=0)
    else:
        from unittest.mock import Mock

        download.start_approved = Mock(side_effect=DownloadPlanChanged("cache changed"))
    response = env.client.post("/settings/cutout/download", data=approval)
    assert response.status_code == 303
    assert "Review them and confirm again" in env.follow(response)
    assert download.started == 0 and env.settings() == before
    if drift == "missing":
        ready_page = env.client.get("/settings/basic").text
        assert 'formaction="/settings/cutout/download"' not in ready_page
        assert 'name="cutout_download_token"' not in ready_page
        response = env.client.post(
            "/settings/cutout/download",
            data={**approval, "cutout_download_token": models.cutout_download_token(current)},
        )
        assert "Review them and confirm again" in env.follow(response)
        assert download.started == 0 and env.settings() == before
        return
    download.start_approved = original_start
    current = replace(current, free_bytes=10**12)
    match = re.search(
        r'name="cutout_download_token" value="([0-9a-f]{64})"',
        env.client.get("/settings/cutout/status").text,
    )
    assert match is not None
    approval["cutout_download_token"] = match[1]
    assert "Downloading the models" in env.follow(
        env.client.post("/settings/cutout/download", data=approval)
    )
    assert "running already" in env.follow(
        env.client.post("/settings/cutout/download", data=approval)
    )
    assert download.plans == [current]
    assert env.settings() == before


def test_only_the_selected_models_files_are_offered(tmp_path: Path) -> None:
    """Phase 15e: with Animagine's files here, choosing RealVisXL offers its files alone; the
    confirmation binds the model shown, so a changed model needs a fresh confirmation."""
    hub = HubCache(tmp_path / "hub")
    download = Download()
    env = make_env(tmp_path, models_status=lambda m: models.status(m, hub), download=download)
    env.follow(env.client.post("/setup/folder", data={"folder": str(fm27(tmp_path)), "next": "/"}))
    env.syncer.join(10)
    old = download_confirmation(env.client.get("/status").text)
    put_files(hub, "animagine")
    text = env.client.get("/status").text
    assert re.search(r"<strong>Picture models</strong>\s*Downloaded\.", text)  # all here
    assert "Set up:" not in env.client.get("/players").text

    conn = env.conn()
    set_overrides(conn, {"style.model": "realvis"}, env.config)
    text = env.client.get("/status").text
    assert "<strong>Picture models</strong>" in text and "Download 6.9 GB" in text
    assert "SG161222/RealVisXL_V5.0" in text and "RealVisXL V5.0, the image model" in text
    assert "h94/IP-Adapter" not in text and "The rest is here already." in text
    yes = download_confirmation(text)
    assert yes != old
    assert "Model files are missing for RealVisXL V5.0 (6.9 GB)" in env.client.get("/players").text

    # The old tab, an absent token and tampered tokens cannot start a transfer.
    for rejected in (
        old,
        {"confirm": "download"},
        {**yes, "download_token": "0" * 64},
        {**yes, "download_token": "한" * 64},
    ):
        text = env.follow(env.client.post("/setup/models", data=rejected))
        assert "Review the current download details on the dashboard and confirm again." in text
        assert download.started == 0
    text = env.follow(env.client.post("/setup/models", data=yes))
    assert "Downloading the models (6.9 GB)" in text and download.models == ["realvis"]
    [snapshot] = download.plans
    assert snapshot.missing == tuple(f for f in files_for("realvis") if f.repo == models.REALVIS)
    assert snapshot.cache == hub.root

    set_overrides(conn, {"style.model": "animagine"}, env.config)
    conn.close()
    assert "Set up:" not in env.client.get("/players").text  # back to the model that is here


@pytest.mark.parametrize(
    ("staff", "changes"),
    [
        ("animagine", {"style.staff_model": "realvis", "style.journalist_model": "animagine"}),
        ("same", {"style.staff_model": "animagine"}),
    ],
    ids=["swap_with_same_active_keys", "equivalent_explicit_pin"],
)
def test_download_confirmation_detects_raw_role_changes_with_the_same_model_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    staff: str,
    changes: dict[str, str],
) -> None:
    hub = HubCache(tmp_path / "hub")
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    download = Download()
    env = make_env(tmp_path, models_status=lambda m: models.status(m, hub), download=download)
    with closing(env.conn()) as conn:
        before = set_overrides(
            conn, {"style.staff_model": staff, "style.journalist_model": "realvis"}, env.config
        )
        old = download_confirmation(env.client.get("/status").text)
        after = set_overrides(conn, changes, env.config)
    compact = model_catalog.compact_files("animagine")
    expected = models.unique_files((*(compact or files_for("animagine")), *files_for("realvis")))
    shown = models.status_for_style(before.style, hub)
    assert shown == models.status_for_style(after.style, hub)
    assert shown.files == shown.missing == expected
    for stale in (old, {**old, "model_terms": "accept"}):
        text = env.follow(env.client.post("/setup/models", data=stale))
        assert "Review the current download details on the dashboard and confirm again." in text
        assert download.started == 0 and not download.plans
    new = download_confirmation(text)
    assert old != new
    if compact:
        assert 'name="model_terms" value="accept" required' in text
        refused = env.follow(env.client.post("/setup/models", data=new))
        assert "Review and accept the model license and use terms before downloading." in refused
        assert download.started == 0 and not download.plans
        new = {**new, "model_terms": "accept"}
    env.follow(env.client.post("/setup/models", data=new))
    assert download.started == 1 and download.now.model_keys == ("animagine", "realvis")
    [plan] = download.plans
    assert plan == shown
    assert plan.missing == expected and plan.cache == hub.root


def test_dashboard_names_missing_secondary_models_and_separates_cutout_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_catalog: None
) -> None:
    hub = HubCache(tmp_path / "hub")
    put_files(hub, "realvis")
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    download = Download()
    env = make_env(tmp_path, models_status=lambda m: models.status(m, hub), download=download)
    env.follow(env.client.post("/setup/folder", data={"folder": str(fm27(tmp_path)), "next": "/"}))
    env.syncer.join(10)
    with closing(env.conn()) as conn:
        set_overrides(
            conn,
            {
                "style.model": "realvis",
                "style.staff_model": "animagine",
                "style.journalist_model": "zimage_turbo",
                "staff.enabled": False,
                "media.journalists": False,
            },
            env.config,
        )
    page = env.client.get("/status").text
    confirmation = download_confirmation(page)
    assert "Download all missing files (39.8 GB)" in page
    assert (
        "Kitshot needs 39.8 GB from Hugging Face to set up Animagine XL 4.0, Z-Image-Turbo." in page
    )
    assert "h94/IP-Adapter" not in page
    assert (
        "Model files are missing for Animagine XL 4.0, Z-Image-Turbo (39.8 GB)"
        in env.client.get("/players").text
    )
    korean = env.client.get("/status", headers=KOREAN_WINDOWS).text
    assert "누락된 파일 모두 내려받기 (39.8 GB)" in korean
    assert "Animagine XL 4.0, Z-Image-Turbo에 필요한 모델 파일" in korean

    download.now = DownloadStatus(
        running=True,
        model=masks.MODEL,
        index=1,
        files=1,
        current="cutout weights",
        error="a cutout-only problem",
    )
    page = env.client.get("/status").text
    assert (
        "cutout weights" not in page
        and "a cutout-only problem" not in page
        and "<progress" not in page
    )
    assert "The download is running already" in page and "disabled" in page
    text = env.follow(env.client.post("/setup/models", data=confirmation))
    assert "The download is running already" in text and download.started == 0

    download.now = DownloadStatus()
    env.follow(env.client.post("/setup/models", data=confirmation))
    [plan] = download.plans
    assert isinstance(plan, ConfiguredModelsStatus)
    assert plan.missing_models == ("animagine", "zimage_turbo")
    assert plan.missing_bytes == 39_789_493_345 and len(plan.missing) == 36
    download.now.current = plan.missing[8].label
    download.now.index = 9
    download.now.done_bytes = (plan.missing_bytes + 3) // 4
    page = env.client.get("/status").text
    assert "Downloading file 9 of 36" in page and 'value="25"' in page
    assert "9.9 GB of 39.8 GB" in page and download.now.current in page


def test_dashboard_confirmed_batch_uses_one_child_and_retries_only_the_remainder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_catalog: None
) -> None:
    hub = HubCache(tmp_path / "hub")
    put_files(hub, "realvis")
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    trace = tmp_path / "transfers.jsonl"
    interrupted = tmp_path / "interrupted"
    command = tmp_path / "fake_fetch.py"
    command.write_text(
        textwrap.dedent(f"""
        import json, os, sys
        from pathlib import Path
        from kitshot.cli import main
        from kitshot.setup import model_catalog, model_download, models

        model_catalog.COMPACT_PINS.clear()
        trace = Path({str(trace)!r})
        marker = Path({str(interrupted)!r})
        os.environ['HF_HUB_OFFLINE'] = '1'
        cache = models.HubCache(models.hub_cache_root())
        calls = 0
        def record(value):
            with trace.open('a', encoding='utf-8') as stream:
                print(json.dumps(value), file=stream)
        def fetch(f, progress):
            global calls
            calls += 1
            if calls == 2 and not marker.exists():
                marker.touch()
                raise ConnectionError('fake transfer interrupted')
            repo = cache.repo_dir(f.repo)
            target = repo / 'snapshots' / 'c0' / f.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b'x')
            (repo / 'refs').mkdir(exist_ok=True)
            (repo / 'refs' / 'main').write_text('c0', encoding='utf-8')
            record(f.label)
        model_download.hf_fetch = fetch
        models.free_space = lambda _: 10**12
        record(sys.argv[1:])
        sys.exit(main(['models', '--child', *sys.argv[1:]], out=sys.stdout))
        """),
        encoding="utf-8",
    )
    wakes: list[bool] = []
    download = ModelDownload(
        [sys.executable, str(command)],
        cache_dir=lambda: tmp_path,
        on_done=lambda: wakes.append(True),
    )
    env = make_env(tmp_path, models_status=lambda m: models.status(m, hub), download=download)
    with closing(env.conn()) as conn:
        settings = set_overrides(
            conn,
            {
                "style.model": "realvis",
                "style.staff_model": "animagine",
                "style.journalist_model": "zimage_turbo",
            },
            env.config,
        )
    shown = models.status_for_style(settings.style, hub)
    approval = download_confirmation(env.client.get("/status").text)
    assert env.client.post("/setup/models", data=approval).status_code == 303
    download.join(10)
    assert not download.status().running and not download.status().finished
    assert "fake transfer interrupted" in (download.status().error or "") and wakes == [True]
    assert hub.has(shown.missing[0]) and not hub.has(shown.missing[1])

    stale = env.follow(env.client.post("/setup/models", data=approval))
    assert "Review the current download details on the dashboard" in stale
    assert len(trace.read_text(encoding="utf-8").splitlines()) == 2
    retry = download_confirmation(stale)
    assert retry != approval
    assert env.client.post("/setup/models", data=retry).status_code == 303
    download.join(10)
    assert download.status().finished and wakes == [True, True]
    assert download.status().files == len(shown.missing) - 1
    page = env.client.get("/status").text
    assert "Downloaded." in page and models.status_for_style(settings.style, hub).ready

    transfers = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    commands = [entry for entry in transfers if isinstance(entry, list)]
    assert len(commands) == 2 and all(
        entry[-4:] == ["--child-models", "realvis", "animagine", "zimage_turbo"]
        for entry in commands
    )
    assert [entry for entry in transfers if isinstance(entry, str)] == [
        f.label for f in shown.missing
    ]


def test_without_a_gpu_worker_the_models_are_not_part_of_the_setup(env: Env) -> None:
    assert "Picture models" not in env.client.get("/status").text
    text = env.follow(env.client.post("/setup/models", data={"confirm": "download"}))
    assert "not downloaded by this process" in text


# --- 10d: Auto-configure for my GPU -----------------------------------------------------------


def test_auto_configure_on_a_16_gb_card_changes_nothing(tmp_path: Path) -> None:
    env = make_env(tmp_path, card=Hardware("NVIDIA GeForce RTX 4080", 17_171_480_576))
    text = env.client.get("/hardware").text
    assert "NVIDIA GeForce RTX 4080" in text and "16.0 GiB" in text
    assert "12 GB or more" in text and "Nothing to change" in text
    text = env.follow(env.client.post("/settings/auto-configure"))
    assert "Nothing to change: the settings already suit the NVIDIA GeForce RTX 4080" in text
    assert env.one("SELECT COUNT(*) FROM settings_history") == 0
    assert env.asked == [1]  # the card is asked once per process


@pytest.mark.parametrize(
    ("gb", "title", "changes", "offload"),
    [(8, "8 to under 10 GB", 4, False), (6, "6 to under 8 GB", 5, True)],
)
def test_auto_configure_on_a_small_card_and_one_undo(
    tmp_path: Path, gb: int, title: str, changes: int, offload: bool
) -> None:
    env = make_env(tmp_path, card=Hardware(f"Fake {gb} GB", gb * GIB - 2**20))
    before = env.settings()
    text = env.client.get("/hardware").text
    assert title in text and f"Apply these {changes} changes" in text
    assert "Detailed group · Candidates per picture" in text
    assert "Keep the quality tagger on the GPU" in text
    text = env.follow(env.client.post("/settings/auto-configure"))
    assert f"Auto-configured for the Fake {gb} GB ({title})" in text
    c = env.conn()
    try:
        s = load_settings(c, env.config)  # with the overrides in the database
    finally:
        c.close()
    assert s.groups.a.candidates == 2 and s.groups.a.detail_size() is None
    assert s.render.vae_tiling is True
    assert s.render.unet_cpu_offload is offload
    assert s.render.tagger_keep_on_gpu is False
    # Who gets a picture is untouched.
    assert (
        s.cutoffs.everywhere["a_ca"],
        s.cutoffs.everywhere["b_pa"],
        s.cutoffs.manual["c_ca"],
    ) == (
        before.cutoffs.everywhere["a_ca"],
        before.cutoffs.everywhere["b_pa"],
        before.cutoffs.manual["c_ca"],
    )
    assert env.one("SELECT COUNT(*) FROM settings_history") == 1
    assert env.one("SELECT label FROM settings_history") == "auto-configure"
    assert "auto-configured for the graphics card" in env.client.get("/settings/advanced").text

    text = env.follow(env.client.post("/settings", data={"action": "undo"}))
    assert "Undone:" in text
    assert env.one("SELECT COUNT(*) FROM settings") == 0  # every value back to its default
    assert env.asked == [1]


def test_auto_configure_asks_the_card_again_on_request(tmp_path: Path) -> None:
    env = make_env(tmp_path, card=Hardware("Fake 10 GB", 10 * GIB))
    env.client.get("/hardware")
    env.client.get("/hardware")
    assert env.asked == [1]
    assert "1152x1472" in env.client.get("/hardware?again=1").text
    assert env.asked == [1, 1]


def test_auto_configure_without_a_cuda_card_changes_nothing(tmp_path: Path) -> None:
    env = make_env(tmp_path, card=Hardware(reason="torch finds no CUDA device"))
    text = env.client.get("/hardware").text
    assert "no CUDA graphics card" in text and "torch finds no CUDA device" in text
    assert "needs an NVIDIA card with CUDA, and none was found" in text and "Apply" not in text
    text = env.follow(env.client.post("/settings/auto-configure"))
    assert "Nothing changed: no CUDA graphics card" in text
    assert env.one("SELECT COUNT(*) FROM settings_history") == 0


def test_the_settings_page_offers_auto_configure_and_the_rendering_section(env: Env) -> None:
    text = env.client.get("/settings/advanced").text
    assert 'href="/hardware"' in text
    assert '<select name="groups.a.detail_size"' in text
    assert '<option value="smaller"' in text
    assert 'name="render.vae_tiling"' in text
