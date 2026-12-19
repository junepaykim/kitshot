"""Run a release or private refresh followed by a real shared runtime lifecycle."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from threading import Event

from fastapi.testclient import TestClient

from kitshot.persistence.settings import load_settings
from kitshot.runtime import composition
from kitshot.runtime.dependencies import Gpu
from kitshot.setup.portrait_plugin import PortraitPluginService
from kitshot.setup.portrait_plugin_payload import RESOURCE_PATH, read_payload
from support.config import write_config
from support.portrait_plugin import FmFixture, files_under, pin_synthetic_loader


def exercise_launch(
    tmp_path: Path,
    monkeypatch,
    *,
    active: Callable[[], Path],
    refresh: Callable[[], None],
    opt_in: bool = True,
) -> None:
    pin_synthetic_loader(monkeypatch)
    fm = FmFixture.create(tmp_path)
    fm.set_loader()
    config = write_config(tmp_path)
    config.write_text(
        config.read_text(encoding="utf-8").replace(
            (tmp_path / "fm-install").as_posix(), fm.root.as_posix()
        ),
        encoding="utf-8",
    )
    settings = load_settings(defaults_path=config)
    running = Event()
    deferred = Event()
    finished = Event()

    def process():
        if running.is_set():
            deferred.set()
            return "running"
        return "closed"

    def build(data_dir):
        service = PortraitPluginService(
            data_dir,
            detector=fm.detector(),
            load_bundle=lambda: read_payload(active() / RESOURCE_PATH),
            process_state=process,
            local_app_data=tmp_path / "local",
        )
        start = service.start
        reconcile = service.reconcile

        def checked():
            reconcile()
            finished.set()

        service.start = lambda: start(0.01)
        service.reconcile = checked
        return service

    old = build(settings.paths.data_dir)
    old.confirm(old.preview("install").id, auto_update=opt_in)
    before = files_under(fm.root)
    assert old.status().installed_version == "1.0.0"
    running.set()
    refresh()
    assert files_under(fm.root) == before
    expected = read_payload(active() / RESOURCE_PATH)
    assert expected.version == "1.1.0"
    monkeypatch.setattr(composition, "PortraitPluginService", build)
    runtime = composition.build_runtime(
        settings, Gpu(), config=config, worker=False, watch=False, browse=None
    )
    runtime.updates = None
    service = runtime.context.portrait_plugin
    assert service is not old and service.owner == old.owner
    assert service.status().auto_update == opt_in
    deferred.clear()
    try:
        runtime.start()
        if not opt_in:
            status = service.status()
            service.local_action("enable", status.scope)
        assert deferred.wait(5)
        assert files_under(fm.root) == before and not finished.is_set()
        running.clear()
        assert finished.wait(5)
        with TestClient(runtime.app, base_url="http://127.0.0.1") as client:
            response = client.get("/settings/portrait-plugin/status")
            assert (
                response.status_code == 200
                and "1.1.0" in response.text
                and "1.0.0" not in response.text
            )
            assert 'name="local_action" value="disable"' in response.text
        before[fm.target.relative_to(fm.root).as_posix()] = expected.data
        assert files_under(fm.root) == before
    finally:
        runtime.stop_updates()
        for _, stop in runtime.stop_steps():
            stop()
    identity = fm.target.stat().st_ino
    restarted = build(settings.paths.data_dir)
    restarted.reconcile()
    assert restarted.status().plugin == "current"
    assert fm.target.stat().st_ino == identity and files_under(fm.root) == before
