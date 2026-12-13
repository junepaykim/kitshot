"""Normal app operations must leave even an eligible, outdated FM plugin alone."""

import re
from contextlib import closing
from html import unescape
from pathlib import Path

from factories import player, snapshot
from fastapi.testclient import TestClient
from support.portrait_plugin import FmFixture, bundle, files_under

from kitshot.persistence import db
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.publish import publish_active
from kitshot.pipeline.sync import run_sync
from kitshot.runtime import composition
from kitshot.runtime.dependencies import Gpu
from kitshot.setup.portrait_plugin import PortraitPluginService


def test_runtime_settings_sync_and_publish_preserve_managed_mod(
    config_file: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    fm = FmFixture.create(tmp_path)
    fm.set_loader()
    config_file.write_text(
        config_file.read_text(encoding="utf-8").replace(
            (tmp_path / "fm-install").as_posix(), fm.root.as_posix()
        ),
        encoding="utf-8",
    )
    settings = load_settings(defaults_path=config_file)
    assert settings.paths.fm_install_dir == fm.root
    offered = bundle("1.0.0")
    service = PortraitPluginService(
        settings.paths.data_dir,
        detector=fm.detector(),
        load_bundle=lambda: offered,
        process_state=lambda: "closed",
    )
    service.confirm(service.preview("install").id)
    before = files_under(fm.root)
    offered = bundle("1.1.0", b"new reviewed fixture")
    assert "update" in service.status().actions

    monkeypatch.setattr(composition, "PortraitPluginService", lambda _: service)
    rt = composition.build_runtime(
        settings, Gpu(), config=config_file, worker=False, watch=False, browse=None
    )
    rt.updates = None
    try:
        rt.start()
        with TestClient(rt.app, base_url="http://127.0.0.1") as client:
            for page, headers in (
                ("/settings/advanced", {}),
                ("/settings/advanced/panels/system", {"X-Kitshot-Fragment": "1"}),
            ):
                shell = client.get(page)
                assert shell.status_code == 200
                link = re.search(r'<a href="([^"]+)" data-plugin-retry', shell.text)
                assert link is not None
                status = client.get(unescape(link[1]), headers=headers)
                assert status.status_code == 200
                assert ("<!doctype html>" in status.text) == (not headers)
                assert "1.1.0" in status.text and "1.0.0" in status.text
                assert '<button name="action" value="update">' in status.text
                assert '<button name="action" value="uninstall">' in status.text
                assert 'method="post" action="/settings/portrait-plugin/preview"' in status.text
                assert files_under(fm.root) == before
        with closing(db.connect(settings.paths.db_path)) as conn:
            run_sync(conn, snapshot([player(1001)]), settings, save_file="synthetic.fm")
            assert publish_active(conn, settings) is not None
    finally:
        for _, stop in rt.stop_steps():
            stop()
    assert files_under(fm.root) == before
    assert service.status().plugin == "update_available"
