"""Advanced entry, read-only panel routes and equivalence with the full-page forms."""

from __future__ import annotations

import re
from collections import Counter
from contextlib import closing
from html import unescape
from pathlib import Path
from unittest.mock import Mock

import pytest
from support.web import KOREAN_WINDOWS, autosave, client_for, players_world, synced

from kitshot.i18n import Translator
from kitshot.persistence import db
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_defaults, load_settings
from kitshot.web import settings_panels, settings_view
from kitshot.web.context import AppContext
from kitshot.web.dependencies import AppDependencies

PANELS = ("cutoffs", "quality", "targets", "appearance", "system")
ADVANCED = "/settings/advanced"


def section(html: str, name: str) -> str:
    return re.search(rf'<section class="tab-panel" id="tab-{name}".*?</section>', html, re.DOTALL)[
        0
    ]


def test_only_opened_providers_run(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = Counter()
    for module, name in (
        (settings_view, "age_columns"),
        (settings_view, "cutoff_view"),
        (settings_view, "tier_summary"),
        (settings_panels, "tier_summary"),
        (settings_panels, "storage_view"),
        (settings_panels, "cleanup_status"),
        (AppContext, "setup"),
        (AppContext, "inspect_models"),
    ):
        provider = getattr(module, name)

        def counted(*args, fn=provider, key=name, **kwargs):
            calls[key] += 1
            return fn(*args, **kwargs)

        monkeypatch.setattr(module, name, counted)
    plugin = Mock()
    plugin.status.return_value = None
    db_path = synced(config_file, players_world(), shares=True)
    with closing(client_for(config_file, db_path, portrait_plugin=plugin)) as client:
        for path in (ADVANCED + "?panels=1", "/settings?panels=1"):
            calls.clear()
            page = client.get(path)
            assert page.status_code == 200
            assert re.findall(r'data-tab-panel="(\w+)"', page.text) == ["cutoffs"]
            assert re.findall(r'data-tab="(\w+)"', page.text) == list(PANELS)
            assert calls == {"cutoff_view": 1, "tier_summary": 1, "setup": 1, "inspect_models": 1}
            plugin.status.assert_not_called()

        for name in ("appearance", "quality", "targets", "system", "unknown"):
            calls.clear()
            plugin.reset_mock()
            response = client.get(f"{ADVANCED}/panels/{name}")
            if name == "unknown":
                assert response.status_code == 404 and not calls
                plugin.status.assert_not_called()
                continue
            assert response.status_code == 200
            assert re.findall(r'data-tab-panel="(\w+)"', response.text) == [name]
            assert response.headers["X-Settings-Career"]
            assert response.headers["X-Settings-Revision"]
            assert response.headers["Cache-Control"] == "no-store"
            if name == "system":
                assert calls == {
                    "storage_view": 1,
                    "cleanup_status": 1,
                    "setup": 1,
                    "inspect_models": 1,
                }
                plugin.status.assert_not_called()
                assert 'href="/settings/portrait-plugin/status" data-plugin-retry' in response.text
                assert response.text.count("data-autosave") == 2
                anchors = (
                    "section-display",
                    "section-schedule",
                    "section-updates",
                    "folders",
                    "portrait-plugin",
                    "portrait-storage",
                    "about",
                    "section-database_ids",
                )
                positions = [response.text.index(f'id="{anchor}"') for anchor in anchors]
                assert positions == sorted(positions)
                assert client.get("/settings/portrait-plugin/status").status_code == 503
                plugin.status.assert_called_once()
            else:
                assert (
                    calls
                    == {
                        "appearance": {"age_columns": 1},
                        "quality": {"setup": 1, "inspect_models": 1},
                        "targets": {},
                    }[name]
                )
                plugin.status.assert_not_called()

    # Assemble a validation redisplay without HTTP or another settings load. The
    # explicit current snapshot drives read models, the posted values drive controls.
    deps = AppDependencies(AppContext(db_path, config_file))
    with closing(db.connect(db_path)) as conn:
        conn.execute("BEGIN")
        current = load_settings(conn, config_file)
        defaults = load_defaults(config_file)
        career = load_career(conn)
        assert career is not None
        monkeypatch.setattr(
            AppDependencies, "settings_now", lambda *_: pytest.fail("context reloaded settings")
        )
        calls.clear()
        data = settings_panels.advanced_context(
            deps,
            conn,
            current,
            defaults,
            career,
            Translator("ko"),
            "targets",
            {"staff.enabled": False},
            {"staff.enabled": "synthetic error"},
        )
        assert data["settings"] is current and data["career"] is career
        assert current.staff.enabled is True
        assert data["fields"]["staff.enabled"].value is False
        assert data["fields"]["staff.enabled"].default == defaults["staff.enabled"]
        assert data["errors"] == {"staff.enabled": "synthetic error"}
        assert data["changed_any"]
        assert not calls and conn.in_transaction
        basic = settings_panels.basic_context(
            deps,
            conn,
            current,
            defaults,
            career,
            Translator("en"),
            None,
            {"style.staff_model": "realvis"},
            {"style.journalist_model": "synthetic error"},
            folder="",
            err=None,
        )
        assert basic["settings"] is current
        assert basic["fields"]["style.staff_model"].value == "realvis"
        assert basic["fields"]["style.staff_model"].default == "same"
        assert basic["errors"] == {"style.journalist_model": "synthetic error"}
        assert basic["err"] == Translator("en")("msg.settings.check_field")
        assert calls == {"setup": 1, "inspect_models": 1, "tier_summary": 1} and conn.in_transaction


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_panel_matches_fallback_after_save(config_file: Path, lang: str) -> None:
    db_path = synced(config_file, players_world(), shares=True)
    headers = KOREAN_WINDOWS if lang == "ko" else {}
    plugin = Mock()
    plugin.status.return_value = None
    with closing(client_for(config_file, db_path, portrait_plugin=plugin)) as client:
        saved = autosave(client, **{"display.hide_abilities": "on", "staff.enabled": ""})
        assert saved["ok"] and saved["changed_any"]
        page = client.get(ADVANCED, headers=headers).text
        initial = client.get(ADVANCED + "?panels=1", headers=headers).text
        assert "data-changed-legend hidden" not in initial
        assert section(initial, "cutoffs") == section(page, "cutoffs")
        for name in PANELS:
            response = client.get(f"{ADVANCED}/panels/{name}", headers=headers)
            assert response.status_code == 200
            assert response.headers["X-Settings-Changed"] == "1"
            assert section(response.text, name) == section(page, name)
            assert 'value="apply-some"' in response.text
            assert "≈ CA" not in unescape(response.text)
            assert "≈ PA" not in unescape(response.text)
            assert 'name="csrf_token" value=""' not in response.text
        assert page.count('value="apply-some"') == 6
        assert 'data-role-model-target="staff.enabled" hidden' not in section(page, "quality")
        rejected = client.post(
            "/settings",
            data={
                "action": "apply-some",
                "next": ADVANCED + "?panels=1#tab-quality",
                "groups.a.candidates": "invalid",
                "render.vae_tiling": "on",
            },
            headers=headers,
        )
        assert rejected.status_code == 200
        assert re.findall(r'data-tab-panel="(\w+)"', rejected.text) == list(PANELS)
        quality = section(rejected.text, "quality")
        assert re.search(
            r'class="cell-field [^"]*error[^"]*"[^>]*>((?!data-field).)*?name="groups.a.candidates"',
            quality,
            re.DOTALL,
        )
        assert re.search(r'name="render.vae_tiling" data-key[^>]* checked', quality)
        assert section(client.get(ADVANCED, headers=headers).text, "quality") == section(
            page, "quality"
        )


@pytest.mark.parametrize("lang", ["en", "ko"])
def test_panel_read_with_no_career_preserves_level(config_file: Path, lang: str) -> None:
    current = load_settings(defaults_path=config_file)
    headers = KOREAN_WINDOWS if lang == "ko" else {}
    with closing(client_for(config_file, current.paths.db_path)) as client:
        assert "data-tab-pills" not in client.get("/settings?panels=1").text
        with closing(db.connect(current.paths.db_path)) as conn:
            previous = conn.execute("PRAGMA data_version").fetchone()[0]
            for name in PANELS:
                response = client.get(f"{ADVANCED}/panels/{name}", headers=headers)
                assert response.status_code == 200
                t = Translator(lang)
                assert f'<h2 class="tab-title">{t("settings.tab." + name)}</h2>' in response.text
                if name == "cutoffs":
                    assert t("cutoffs.not_synced") in response.text
                assert response.headers["X-Settings-Career"] == ""
                assert response.headers["X-Settings-Changed"] == "0"
                assert 'name="csrf_token" value=""' not in response.text
            assert previous == conn.execute("PRAGMA data_version").fetchone()[0]
        assert "data-tab-pills" not in client.get("/settings").text


def test_external_settings_edit_refreshes_shell_after_pending_save(config_file: Path) -> None:
    db_path = synced(config_file, players_world())
    with closing(client_for(config_file, db_path)) as client:
        old = client.get(f"{ADVANCED}/panels/quality").headers["X-Settings-History"]
        assert autosave(client, **{"display.hide_abilities": "on"})["ok"]
        saved = autosave(client, headers={"X-Settings-History": old}, **{"staff.enabled": ""})
        assert saved["ok"] and saved["reload"]
        response = client.get(f"{ADVANCED}/panels/targets")
        assert saved["history_rev"] == response.headers["X-Settings-History"] != old
        assert section(response.text, "targets") == section(client.get(ADVANCED).text, "targets")
