"""FEAT-015 on the pages: the model folder on the first-run guide and Settings' Storage card.

Saving checks the folder, makes it, writes config/local.toml, and restarts an idle worker's
processes; a download or a portrait being drawn blocks it. Files left in the folder used before
are named, never moved or deleted (Decision 1-A).
"""

from __future__ import annotations

import re
import tomllib
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import pytest
from factories import player
from fastapi.testclient import TestClient
from support.desktop import status
from support.web import Opener, client_for, settings_client, synced

from kitshot.core.settings_values import MODEL_CHOICES
from kitshot.persistence.settings import load_model_cache_dir, load_paths, local_path
from kitshot.runtime.contracts import WorkerStatus
from kitshot.setup import model_catalog, models
from kitshot.setup.folder_setup import write_local_path
from kitshot.setup.models import DownloadStatus, HubCache


@dataclass
class FakeDownload:
    running: bool = False
    plans: list[models.ConfiguredModelsStatus] = field(default_factory=list)
    model: str | None = None

    @contextmanager
    def idle_guard(self) -> Iterator[bool]:
        yield not self.running

    def start_approved(self, plan: models.DownloadPlan) -> bool:
        if self.running:
            return False
        self.plans.append(plan.snapshot)
        self.running = True
        return True

    def status(self) -> DownloadStatus:
        return DownloadStatus(running=self.running, model=self.model)


@dataclass
class RecyclingWorker:
    """A worker process stand-in that counts reload_environment calls."""

    now: WorkerStatus = field(default_factory=status)
    reloads: int = 0
    wakes: int = 0

    def status(self) -> WorkerStatus:
        return self.now

    def wake(self) -> None:
        self.wakes += 1

    def reload_environment(self) -> bool:
        self.reloads += 1
        return True

    def log(self, line: str, level: str = "info") -> None:
        pass


@dataclass
class World:
    client: TestClient
    config: Path
    download: FakeDownload
    worker: RecyclingWorker


def hub_for(config: Path) -> HubCache:
    return HubCache(models.hub_cache_root(model_cache_dir=load_model_cache_dir(config)))


def pages(config: Path, worker: Any, download: FakeDownload, **kw: Any) -> TestClient:
    """The app as `build_runtime` makes it: the model status and cache follow the folder now."""
    return client_for(
        config,
        synced(config, [player(1001, name="Mine")]),
        worker,
        models=lambda m: models.status(m, hub_for(config)),
        model_cache=lambda: hub_for(config),
        download=download,
        **kw,
    )


@pytest.fixture
def world(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    # The default cache, as Hugging Face's variables would say, is in the test's folder.
    monkeypatch.setenv("HF_HUB_CACHE", str(config_file.parent / "default-hub"))
    download = FakeDownload()
    worker = RecyclingWorker()
    client = pages(config_file, worker, download, open_folder=Opener())
    yield World(client, config_file, download, worker)
    client.close()


def said(response: Any) -> tuple[str, str]:
    assert response.status_code == 303, response.text
    location = unquote(response.headers["location"])
    kind = "err" if "err=" in location else "msg"
    return kind, location.split(f"{kind}=", 1)[1].split("&", 1)[0].split("#", 1)[0]


def local_value(config: Path) -> str | None:
    local = local_path(config)
    if not local.is_file():
        return None
    return tomllib.loads(local.read_text(encoding="utf-8")).get("paths", {}).get("model_cache_dir")


def make_repo(hub: Path, repo: str, size: int) -> None:
    folder = HubCache(hub).repo_dir(repo)
    (folder / "snapshots" / "abc").mkdir(parents=True)
    (folder / "snapshots" / "abc" / "model.safetensors").write_bytes(b"x" * size)


def test_a_folder_is_checked_made_saved_and_used_at_once(world: World) -> None:
    w = world
    folder = w.config.parent / "D" / "KitshotModels"
    r = w.client.post("/setup/model-folder", data={"model_folder": str(folder), "next": "/"})
    assert said(r) == ("msg", f"Model files now go in {folder}.")
    assert folder.is_dir() and local_value(w.config) == str(folder)
    assert w.worker.reloads == 1  # the next worker and companion read the new folder
    # The guide's free space and files are worked out for the new folder at once.
    page = w.client.get("/").text
    assert str(folder / "hub") in page
    # The same folder again restarts nothing.
    w.client.post("/setup/model-folder", data={"model_folder": str(folder), "next": "/"})
    assert w.worker.reloads == 1


def test_new_model_folder_rejects_the_old_download_confirmation(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    compact = model_catalog.compact_files("animagine")
    old = re.search(
        r'name="download_token" value="([0-9a-f]{64})"', world.client.get("/status").text
    )
    assert old is not None
    folder = world.config.parent / "another drive" / "models"
    response = world.client.post("/setup/model-folder", data={"model_folder": str(folder)})
    assert said(response)[0] == "msg"
    old_approval = {"confirm": "download", "download_token": old[1]}
    for stale in (old_approval, {**old_approval, "model_terms": "accept"}):
        response = world.client.post("/setup/models", data=stale)
        assert said(response) == (
            "err",
            "Review the current download details on the dashboard and confirm again.",
        )
        assert not world.download.plans

    page = world.client.get("/status").text
    new = re.search(r'name="download_token" value="([0-9a-f]{64})"', page)
    assert new is not None and new[1] != old[1]
    approval = {"confirm": "download", "download_token": new[1]}
    if compact:
        assert 'name="model_terms" value="accept" required' in page
        pin = model_catalog.COMPACT_PINS["animagine"][0]
        assert f"https://huggingface.co/{pin.repo}/blob/{pin.revision}/LICENSE" in page
        assert f"https://huggingface.co/{pin.repo}/blob/{pin.revision}/TERMS.md" in page
        response = world.client.post("/setup/models", data=approval)
        assert said(response) == (
            "err",
            "Review and accept the model license and use terms before downloading.",
        )
        assert not world.download.plans
        approval["model_terms"] = "accept"
    response = world.client.post("/setup/models", data=approval)
    assert said(response)[0] == "msg"
    [plan] = world.download.plans
    assert plan.cache == folder / "hub"
    assert plan.missing == plan.files == (compact or models.files_for("animagine"))


def test_refusals_keep_the_text_and_the_file(world: World) -> None:
    w = world
    fm = load_paths(w.config).fm_user_dir
    assert fm is not None
    r = w.client.post("/setup/model-folder", data={"model_folder": str(fm / "models"), "next": "/"})
    kind, text = said(r)
    assert kind == "err" and "cannot go inside FM27's folder" in text
    assert f"model_folder={fm / 'models'}" in unquote(r.headers["location"])
    r = w.client.post("/setup/model-folder", data={"model_folder": "relative", "next": "/"})
    assert said(r)[0] == "err"
    assert local_value(w.config) is None and w.worker.reloads == 0


def test_nothing_changes_while_downloading_or_drawing(world: World) -> None:
    w = world
    folder = str(w.config.parent / "models")
    w.download.running = True
    r = w.client.post("/setup/model-folder", data={"model_folder": folder, "next": "/"})
    assert said(r) == ("err", "Wait for the download to finish, then change the folder.")
    assert w.client.post("/setup/model-folder/reset", data={"next": "/"}).status_code == 303
    w.download.running = False
    w.worker.now = status("running", current=object())
    r = w.client.post("/setup/model-folder", data={"model_folder": folder, "next": "/"})
    assert said(r) == ("err", "A picture is being drawn: pause first, then change the folder.")
    r = w.client.post("/setup/model-folder/browse", data={"next": "/"})
    assert said(r)[0] == "err"
    assert local_value(w.config) is None and w.worker.reloads == 0


def test_reset_goes_back_to_the_default_and_names_the_files_left_behind(
    world: World,
) -> None:
    w = world
    folder = w.config.parent / "models"
    w.client.post("/setup/model-folder", data={"model_folder": str(folder), "next": "/"})
    make_repo(folder / "hub", models.TAGGER, 2_000_000)
    make_repo(folder / "hub", "someone/else", 9_000_000)  # not Kitshot's: not counted
    r = w.client.post("/setup/model-folder/reset", data={"next": "/settings/advanced#storage"})
    kind, text = said(r)
    default = w.config.parent / "default-hub"
    assert kind == "msg"
    assert text.startswith(f"Model files go in Hugging Face's default folder again ({default}).")
    assert f"({models.gigabytes(2_000_000)}) stay in {folder / 'hub'}" in text
    assert r.headers["location"].endswith("#storage")
    assert local_value(w.config) == ""
    assert (folder / "hub" / "models--someone--else").is_dir()  # never moved or deleted
    assert w.worker.reloads == 2


def test_a_picked_hub_folder_is_corrected_with_a_note(world: World) -> None:
    w = world
    hub = w.config.parent / "old" / "hub"
    make_repo(hub, models.TAGGER, 10)
    r = w.client.post("/setup/model-folder", data={"model_folder": str(hub), "next": "/"})
    kind, text = said(r)
    assert kind == "msg" and text.startswith("That is Hugging Face's hub folder")
    assert local_value(w.config) == str(hub.parent)


def test_browse_names_the_model_folder_in_its_title(config_file: Path) -> None:
    asked: list[tuple[str | None, str | None]] = []

    def browse(start: str | None, title: str | None = None) -> str | None:
        asked.append((start, title))
        return str(config_file.parent / "picked")

    client = settings_client(config_file, browse=browse)
    r = client.post("/setup/model-folder/browse", data={"model_folder": "D:\\x", "next": "/"})
    client.close()
    assert said(r)[0] == "msg"
    assert asked == [("D:\\x", "Folder for Kitshot's model files")]
    assert local_value(config_file) == str(config_file.parent / "picked")


def test_the_storage_card_shows_the_folder_its_origin_and_the_buttons(world: World) -> None:
    page = world.client.get("/settings/advanced").text
    assert "Hugging Face&#39;s default" in page or "Hugging Face's default" in page
    assert 'action="/setup/model-folder"' in page
    assert "/setup/model-folder/reset" not in page  # nothing to reset yet
    assert 'name="name" value="models"' in page  # Open folder (Windows)
    folder = world.config.parent / "models"
    world.client.post("/setup/model-folder", data={"model_folder": str(folder), "next": "/"})
    page = world.client.get("/settings/advanced").text
    assert str(folder / "hub") in page and str(local_path(world.config)) in page
    assert "/setup/model-folder/reset" in page
    world.download.running = True
    page = world.client.get("/settings/advanced").text
    assert 'action="/setup/model-folder"' not in page  # not while downloading


def test_open_folder_shows_the_model_folder(world: World) -> None:
    opener = Opener()
    client = settings_client(world.config, open_folder=opener)
    json = {"Accept": "application/json"}
    folder = world.config.parent / "models"
    folder.mkdir()
    write_local_path(local_path(world.config), "model_cache_dir", str(folder))
    assert client.post("/folders/open", data={"name": "models"}, headers=json).json()["ok"]
    client.close()
    assert opener.opened == [folder]


def test_fm27s_folder_cannot_be_chosen_around_the_model_folder(world: World) -> None:
    w = world
    fm = w.config.parent / "Football Manager 27"
    (fm / "games").mkdir(parents=True)
    models_in = fm / "models"
    write_local_path(local_path(w.config), "model_cache_dir", str(models_in))
    r = w.client.post("/setup/folder", data={"folder": str(fm), "next": "/"})
    kind, text = said(r)
    assert kind == "err" and text.startswith(f"The model folder ({models_in}) would be inside it")
    # Nothing was written, so the pages still load.
    assert w.client.get("/settings/advanced").status_code == 200


def test_reset_works_even_when_the_settings_refuse_the_model_folder(world: World) -> None:
    w = world
    fm = load_paths(w.config).fm_user_dir
    assert fm is not None
    write_local_path(local_path(w.config), "model_cache_dir", str(fm / "models"))  # by hand
    r = w.client.post("/setup/model-folder/reset", data={"next": "/"})
    assert said(r)[0] == "msg" and local_value(w.config) == ""
    assert load_paths(w.config).model_cache_dir is None


def test_the_worker_restarts_when_the_folder_changes_even_if_the_hub_does_not(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    w = world
    folder = w.config.parent / "models"
    # Hugging Face's variables already put the hub there, but not Xet's chunks.
    monkeypatch.setenv("HF_HUB_CACHE", str(folder / "hub"))
    r = w.client.post("/setup/model-folder", data={"model_folder": str(folder), "next": "/"})
    assert said(r)[0] == "msg" and w.worker.reloads == 1


@pytest.mark.parametrize("lang", ["en", "ko"])
@pytest.mark.parametrize("failure", ["denied", "missing_drive"])
def test_cache_error_keeps_pages_and_folder_recovery_available(
    world: World, monkeypatch: pytest.MonkeyPatch, lang: str, failure: str
) -> None:
    from contextlib import closing

    from kitshot.i18n import Translator
    from kitshot.persistence import db
    from kitshot.persistence.settings import set_overrides

    with closing(db.connect(load_paths(world.config).db_path)) as conn:
        set_overrides(
            conn,
            {"style.model": "realvis", "picture.background": "cutout", "display.language": lang},
            world.config,
        )
    drive = world.config.parent / "drive"
    folder = drive / "configured"
    folder.mkdir(parents=True)
    write_local_path(local_path(world.config), "model_cache_dir", str(folder))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    page = world.client.get("/status")
    assert page.status_code == 200
    token = re.search(r'name="download_token" value="([0-9a-f]{64})"', page.text)
    assert token is not None

    read_text = Path.read_text
    stat = Path.stat

    def denied(path: Path, *args: Any, **kwargs: Any) -> str:
        if (
            path.is_relative_to(folder)
            and path.name == models.REVISION
            and path.parent.name == "refs"
        ):
            raise PermissionError("synthetic denied")
        return read_text(path, *args, **kwargs)

    def denied_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(folder) and path.name == models.CUTOUT_FILE.filename:
            raise PermissionError("synthetic denied")
        return stat(path, *args, **kwargs)

    if failure == "denied":
        monkeypatch.setattr(Path, "read_text", denied)
        monkeypatch.setattr(Path, "stat", denied_stat)
    else:
        drive.rename(drive.with_name("detached-drive"))
        monkeypatch.setattr(
            models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
        )

    t = Translator(lang)
    message = t("worker.reason.model_cache_error")
    for path in (
        "/",
        "/status",
        "/settings/basic",
        "/settings/advanced",
        "/settings/advanced/panels/quality",
        "/settings/advanced/panels/system",
        "/settings/cutout/status",
    ):
        page = world.client.get(path)
        assert page.status_code == 200, path
        assert message in page.text, path
        if "/panels/" in path:
            assert page.text.lstrip().startswith('<section class="tab-panel"')
        assert 'name="download_token"' not in page.text, path
        assert 'name="cutout_download_token"' not in page.text, path
        if path in ("/settings/advanced", "/settings/advanced/panels/system"):
            assert 'action="/setup/model-folder"' in page.text
            assert 'formaction="/setup/model-folder/reset"' in page.text
    for path, payload in (
        ("/setup/models", {"confirm": "download", "download_token": token[1]}),
        ("/settings/cutout/batch", {"career_id": "1"}),
    ):
        response = world.client.post(path, data=payload)
        assert said(response) == ("err", message)
    assert not world.download.plans

    corrected = world.config.parent / "corrected"
    response = world.client.post(
        "/setup/model-folder", data={"model_folder": str(corrected), "next": "/settings/advanced"}
    )
    assert said(response)[0] == "msg"
    assert local_value(world.config) == str(corrected)
    assert world.worker.reloads == 1
    page = world.client.get("/status")
    assert page.status_code == 200
    assert message not in page.text
    assert 'name="download_token"' in page.text


@pytest.mark.parametrize("lang", ["en", "ko"])
@pytest.mark.parametrize("failure", ["denied", "missing_drive"])
@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_cache_error_renders_actual_routes_without_http(
    config_file: Path, monkeypatch: pytest.MonkeyPatch, failure: str, lang: str, model: str
) -> None:
    from contextlib import closing

    from starlette.requests import Request

    from kitshot.i18n import Translator
    from kitshot.persistence import db
    from kitshot.persistence.settings import set_overrides
    from kitshot.web.context import AppContext, ModelStatusProvider
    from kitshot.web.dependencies import AppDependencies
    from kitshot.web.presentation import Presentation, create_templates
    from kitshot.web.routes import dashboard
    from kitshot.web.routes import settings as settings_routes

    database = synced(config_file, [player(1001, name="Mine")])
    drive = config_file.parent / "drive"
    folder = drive / "configured"
    folder.mkdir(parents=True)
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    with closing(db.connect(database)) as conn:
        settings = set_overrides(
            conn,
            {"style.model": model, "picture.background": "cutout", "display.language": lang},
            config_file,
        )
    download = FakeDownload()
    ctx = AppContext(
        database,
        config_file,
        RecyclingWorker(),
        models=ModelStatusProvider(lambda: load_model_cache_dir(config_file)),
        model_cache=lambda: hub_for(config_file),
        download=download,
    )
    deps = AppDependencies(ctx)
    templates = create_templates()
    templates.env.globals["csrf_token"] = "synthetic-token"
    presentation = Presentation(deps, templates)
    routes = (
        dashboard.create_router(deps, presentation).routes
        + settings_routes.create_router(deps, presentation).routes
    )
    read_text = Path.read_text
    stat = Path.stat

    def denied(path: Path, *args: Any, **kwargs: Any) -> str:
        if (
            path.is_relative_to(folder)
            and path.name == models.REVISION
            and path.parent.name == "refs"
        ):
            raise PermissionError("synthetic denied")
        return read_text(path, *args, **kwargs)

    def denied_stat(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.is_relative_to(folder) and path.name == models.CUTOUT_FILE.filename:
            raise PermissionError("synthetic denied")
        return stat(path, *args, **kwargs)

    if failure == "denied":
        monkeypatch.setattr(Path, "read_text", denied)
        monkeypatch.setattr(Path, "stat", denied_stat)
    else:
        drive.rename(drive.with_name("detached-drive"))
        monkeypatch.setattr(
            models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
        )
    setup = ctx.setup(settings)
    assert setup.state != "ready"
    assert setup.model_error is not None
    assert setup.models is None

    for path, args in (
        ("/", ()),
        ("/status", ()),
        ("/settings/basic", ()),
        ("/settings/advanced", ()),
        ("/settings/advanced/panels/{panel}", ("quality",)),
        ("/settings/advanced/panels/{panel}", ("system",)),
        ("/settings/cutout/status", ()),
    ):
        route = next(r for r in routes if r.path == path and "GET" in r.methods)
        request = Request(
            {
                "type": "http",
                "method": "GET",
                "path": path.replace("{panel}", args[0] if args else ""),
                "scheme": "http",
                "server": ("127.0.0.1", 80),
                "query_string": b"",
                "headers": [],
            }
        )
        with closing(db.connect(database)) as conn:
            response = route.endpoint(request, *args, conn)
        assert response.status_code == 200, path
        page = response.body.decode()
        assert Translator(lang)("worker.reason.model_cache_error") in page, path
        if args:
            assert page.lstrip().startswith('<section class="tab-panel"')
        assert 'name="download_token"' not in page, path
        assert 'name="cutout_download_token"' not in page, path
        if path == "/settings/advanced" or args == ("system",):
            assert 'action="/setup/model-folder"' in page
            assert 'formaction="/setup/model-folder/reset"' in page

    download.running = True
    download.model = models.CUTOUT_MODEL
    route = next(r for r in routes if r.path == "/settings/cutout/status")
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/settings/cutout/status",
            "scheme": "http",
            "server": ("127.0.0.1", 80),
            "query_string": b"",
            "headers": [],
        }
    )
    with closing(db.connect(database)) as conn:
        response = route.endpoint(request, conn)
    assert Translator(lang)("settings.cutout.downloading", percent=0) in response.body.decode()
    assert 'name="cutout_download_token"' not in response.body.decode()


def test_creatable_model_folder_offers_portrait_and_cutout_plans_without_http(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import closing

    from kitshot.persistence import db
    from kitshot.persistence.settings import load_settings
    from kitshot.web import guide
    from kitshot.web.context import AppContext, ModelStatusProvider
    from kitshot.web.dependencies import AppDependencies

    database = synced(config_file, [player(1001, name="Mine")])
    folder = config_file.parent / "new-models"
    write_local_path(local_path(config_file), "model_cache_dir", str(folder))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    ctx = AppContext(
        database,
        config_file,
        models=ModelStatusProvider(lambda: load_model_cache_dir(config_file)),
        download=FakeDownload(),
    )
    deps = AppDependencies(ctx)
    with closing(db.connect(database)) as conn:
        settings = load_settings(conn, config_file)
    setup = ctx.setup(settings)
    assert setup.model_error is None
    assert setup.models is not None and setup.needs_models
    assert setup.models.cache == folder / "hub"
    plan = guide.model_plan(deps, settings, settings.style.model)
    assert plan.snapshot == setup.models
    assert plan.token
    cutout = ctx.inspect_model(models.CUTOUT_MODEL, settings)
    assert cutout is not None and not cutout.ready
    assert cutout.cache == setup.models.cache
    assert not folder.exists()


def test_production_and_injected_model_providers_agree_without_http(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from kitshot.core.settings_values import StyleSettings
    from kitshot.persistence.settings import load_settings
    from kitshot.web import guide
    from kitshot.web.context import AppContext, ModelStatusProvider
    from kitshot.web.dependencies import AppDependencies

    folder = config_file.parent / "fresh models"
    current = load_settings(defaults_path=config_file)
    current = replace(
        current,
        style=StyleSettings("realvis", staff_model="animagine", journalist_model="animagine"),
        paths=replace(current.paths, model_cache_dir=folder),
    )
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(folder / "hub")
    production = ModelStatusProvider(lambda: folder)

    def injected(key: str) -> models.ModelsStatus:
        return models.status(key, cache)

    checked = []
    missing_files = HubCache.missing_files

    def record(cache, files):
        files = tuple(files)
        checked.append(files)
        return missing_files(cache, files)

    monkeypatch.setattr(HubCache, "missing_files", record)
    expected = models.resolve_download_plan(current.style, cache)
    scans = tuple(checked)
    assert scans[-1] == expected.snapshot.files
    assert scans.count(expected.snapshot.files) == 1

    class AggregateInjection:
        def __call__(self, key):
            return injected(key)

        def for_style(self, settings):
            return models.status_for_style(settings.style, cache)

    for provider in (production, AggregateInjection(), injected):
        ctx = AppContext(current.paths.db_path, config_file, models=provider)
        checked.clear()
        assert ctx.inspect_models(current) == (expected.snapshot, None)
        if provider is not injected:
            assert tuple(checked) == scans
        checked.clear()
        plan = guide.model_plan(AppDependencies(ctx), current, current.style.model)
        assert plan == expected
        if provider is not injected:
            assert tuple(checked) == scans
        checked.clear()
        assert ctx.model_plan(current, plan.token) == plan
        if provider is not injected:
            assert tuple(checked) == scans
        with pytest.raises(models.DownloadPlanChanged):
            ctx.model_plan(current, "0" * 64)
        assert plan.snapshot.active_models == ("realvis", "animagine")
        assert models.CUTOUT_FILE not in plan.snapshot.files
        assert not folder.exists()
