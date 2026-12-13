"""Installation display work belongs to the active browser owner and its selected target."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest
from support.paths import ROOT
from support.web import settings_client

from kitshot.platform.procs import run_quiet
from kitshot.setup.portrait_plugin import PluginStatus
from kitshot.web.routes import portrait_plugin

STATUS = "/settings/portrait-plugin/status"


def test_equivalent_concurrent_inspections_share_work_and_recheck_supersedes(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, joined, release = Event(), Event(), Event()
    calls = []

    class Observed(Future):
        def exception(self, timeout=None):
            if not self.done():
                joined.set()
            return super().exception(timeout)

    monkeypatch.setattr(portrait_plugin, "Future", Observed)

    class Service:
        def status(self, manual_root, configured_root):
            calls.append((manual_root, configured_root))
            if len(calls) == 1:
                started.set()
                assert release.wait(10)
            return PluginStatus(Path(configured_root), "configured", "27.1.0.1", None, "absent")

    with (
        settings_client(config_file, portrait_plugin=Service()) as c,
        ThreadPoolExecutor(2) as pool,
    ):
        f = pool.submit(c.get, STATUS)
        try:
            assert started.wait(5)
            assert c.get("/settings/advanced?panels=1").status_code == 200
            assert c.get("/settings/advanced/panels/system").status_code == 200
            same = pool.submit(c.get, STATUS)
            assert joined.wait(5)
            assert len(calls) == 1
            fresh = c.get(STATUS, headers={"X-Kitshot-Recheck": "1"})
            assert fresh.status_code == 200 and len(calls) == 2
        finally:
            release.set()
        assert f.result(5).status_code == same.result(5).status_code == 409
        assert c.get(STATUS).status_code == 200 and len(calls) == 3


def test_changed_target_and_failures_leave_status_retryable(
    config_file: Path, tmp_path: Path
) -> None:
    started, release = Event(), Event()
    selected = str(tmp_path / "other")
    calls = []

    class Service:
        def status(self, manual_root, configured_root):
            calls.append(manual_root)
            if len(calls) == 1:
                started.set()
                assert release.wait(10)
            elif len(calls) == 2:
                raise OSError("private detector detail")
            return PluginStatus(
                Path(manual_root or configured_root), "manual", None, None, "absent"
            )

    with (
        settings_client(config_file, portrait_plugin=Service()) as c,
        ThreadPoolExecutor(1) as pool,
    ):
        old = pool.submit(c.get, STATUS)
        try:
            assert started.wait(5)
            assert (
                c.post(
                    "/settings/portrait-plugin/select", data={"fm_install": selected}
                ).status_code
                == 303
            )
        finally:
            release.set()
        assert old.result(5).status_code == 409
        failed = c.get(STATUS)
        assert failed.status_code == 503 and "private detector detail" not in failed.text
        last = c.get(STATUS, params={"fm_install": "ignored", "action": "install"})
        assert last.status_code == 200 and selected in last.text
        assert calls == [None, selected, selected]
        assert not Path(selected).exists()


def test_unavailable_service_has_no_automatic_probe(config_file: Path) -> None:
    with settings_client(config_file) as c:
        page = c.get("/settings/advanced/panels/system")
        assert page.status_code == 200 and "data-plugin-read" not in page.text
        assert c.get(STATUS).status_code == 503


def test_browser_status_ownership() -> None:
    run_quiet(
        [
            "node",
            Path(__file__).with_name("plugin_status_loading.cjs"),
            ROOT / "src/kitshot/web/static/app-manager.js",
            ROOT / "src/kitshot/web/static/app-settings.js",
        ],
        check=True,
        timeout=15,
    )
