"""Plugin inspection and confirmation through the secured settings routes."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from html import unescape
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from support.web import KOREAN_WINDOWS, response_form_token, settings_client

from kitshot.i18n import Translator
from kitshot.setup.portrait_plugin import PluginError, PluginPreview, PluginStatus
from kitshot.web.presentation import HtmlText, create_templates

CONTROL = "/settings/advanced"
ROUTE = "/settings/portrait-plugin"
AFFECTED = "27.2.0.2531741"
CURRENT_DIGEST = "a" * 64
OFFERED_DIGEST = "b" * 64


@dataclass
class FakePlugin:
    default_root: Path
    loader: str = "ready"
    plugin: str = "update_available"
    reasons: tuple[str, ...] = ()
    actions: tuple[str, ...] = ("update", "uninstall")
    show_loader_guide: bool = False
    installed_version: str | None = "1.0.0"
    offered_version: str | None = "2.0.0"
    next_error: str | None = None
    statuses: list[tuple[str | None, Path | None]] = field(default_factory=list)
    plans: dict[str, PluginPreview] = field(default_factory=dict)
    confirmations: list[str] = field(default_factory=list)
    writes: list[tuple[str, Path]] = field(default_factory=list)
    sequence: int = 0

    def status(self, manual_root=None, configured_root=None):
        self.statuses.append((manual_root, configured_root))
        return PluginStatus(
            root=Path(manual_root) if manual_root else self.default_root,
            source="manual" if manual_root else "configured",
            build=AFFECTED,
            storefront="steam",
            loader=self.loader,
            loader_version="6.0.0",
            plugin=self.plugin,
            installed_version=self.installed_version,
            offered_version=self.offered_version,
            actions=self.actions,
            reasons=self.reasons,
            show_loader_guide=self.show_loader_guide,
        )

    def preview(self, action, manual_root=None, configured_root=None):
        status = self.status(manual_root, configured_root)
        if action not in status.actions:
            raise PluginError("ineligible", "internal reason")
        self.sequence += 1
        target = status.root / "BepInEx" / "plugins" / "Kitshot.ManagerPortrait.dll"
        plan = PluginPreview(
            id=f"review-{self.sequence}",
            action=action,
            root=status.root,
            target=target,
            staging=target.with_name("Kitshot.ManagerPortrait.install.tmp")
            if action != "uninstall"
            else None,
            rollback=target.with_name("Kitshot.ManagerPortrait.previous.tmp")
            if action == "update"
            else None,
            receipt=self.default_root.parent / "Kitshot" / "receipt.json",
            journal=self.default_root.parent / "Kitshot" / "journal.json",
            lock=self.default_root.parent / "Kitshot" / "mutation.lock",
            current_version=status.installed_version,
            current_sha256=CURRENT_DIGEST if status.installed_version else None,
            current_size=1000 if status.installed_version else None,
            offered_version=status.offered_version if action != "uninstall" else None,
            offered_sha256=OFFERED_DIGEST if action != "uninstall" else None,
            offered_size=2000 if action != "uninstall" else None,
            restart_required=True,
            other_installation="other_installation" in status.reasons,
        )
        self.plans[plan.id] = plan
        return plan

    def confirm(self, preview_id, *, auto_update=False):
        self.confirmations.append(preview_id)
        plan = self.plans.pop(preview_id, None)
        if (
            plan is None
            or self.installed_version != plan.current_version
            or (plan.offered_version and self.offered_version != plan.offered_version)
            or plan.action not in self.actions
        ):
            raise PluginError("stale_preview", "internal reason")
        if self.next_error:
            raise PluginError(self.next_error, "internal reason")
        self.writes.append((plan.action, plan.target))
        if plan.action == "uninstall":
            self.plugin = "absent"
            self.installed_version = None
            self.actions = ("install",)
        else:
            self.plugin = "current"
            self.installed_version = plan.offered_version
            self.actions = ("uninstall",)
        return self.status(str(plan.root))


@pytest.fixture
def plugin(tmp_path):
    return FakePlugin(tmp_path / "Football Manager 27")


def preview_id(page: str) -> str:
    return re.search(r'name="preview_id" value="([^"]+)"', page)[1]


def control_url(response) -> str:
    assert response.status_code == 303
    url = response.headers["location"]
    parts = urlsplit(url)
    assert parts.path == CONTROL and parts.fragment == "portrait-plugin"
    return url


def select_target(client, selection: Path) -> str:
    response = client.post(ROUTE + "/select", data={"fm_install": str(selection)})
    return control_url(response)


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize("standalone", [False, True])
def test_system_status_disclosures_and_consent_markup(language, standalone):
    tr = Translator(language)
    template = create_templates().get_template("_portrait_plugin.html")
    context = {
        "t": HtmlText(tr),
        "tr": tr,
        "lang": language,
        "display": SimpleNamespace(theme="light"),
        "csrf_token": "test-token",
        "plugin_fragment": "system",
        "plugin_standalone": standalone,
        "plugin_selection": "",
        "plugin_checked_at": "12:34:56",
        "plugin_return": CONTROL,
    }
    healthy = PluginStatus(
        root=Path("example-fm27"),
        source="auto",
        build=AFFECTED,
        storefront="steam",
        loader="ready",
        plugin="current",
        installed_version="1.1.0",
        reasons=("game_running",),
        scope="example-scope",
        auto_update=True,
    )
    markup = template.render(**context, plugin_status=healthy)
    assert markup.count("data-plugin-retry") == 1
    assert 'role="status" class="muted small plugin-notice"' in markup
    assert '<details class="plugin-details">' in markup
    assert 'class="plugin-details" open' not in markup
    assert 'role="switch" aria-checked="true"' in markup
    assert 'name="local_action" value="disable"' in markup
    assert 'name="csrf_token" value="test-token"' in markup
    assert ".Kitshot.ManagerPortrait.*.stage.tmp" in markup
    assert ".Kitshot.ManagerPortrait.*.old.tmp" in markup
    missing = replace(healthy, root=None, reasons=("root_missing",), scope="")
    markup = template.render(**context, plugin_status=missing)
    assert "data-plugin-folder-problem" in markup
    assert '<details class="plugin-details" open>' in markup
    if standalone:
        assert "data-plugin-folder open" in markup
    else:
        assert "data-plugin-folder open" not in markup


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize(
    ("loader", "plugin_state", "reasons", "actions", "guide"),
    [
        ("ready", "absent", (), ("install",), False),
        ("ready", "current", (), ("uninstall",), False),
        ("ready", "current", ("game_running",), (), False),
        ("ready", "update_available", (), ("update", "uninstall"), False),
        ("absent", "absent", ("loader_absent",), (), True),
        ("disabled", "owned", ("loader_disabled", "build_untested"), ("uninstall",), False),
        ("partial", "missing", ("loader_partial", "plugin_missing"), (), False),
        ("incompatible", "conflict", ("loader_incompatible", "plugin_conflict"), (), False),
        ("indeterminate", "interrupted", ("loader_indeterminate", "plugin_interrupted"), (), False),
        ("absent", "absent", ("unsupported_platform", "payload_unavailable"), (), False),
        ("ready", "owned", ("unsupported_filesystem",), (), False),
    ],
)
def test_status_is_localized(
    config_file, plugin, language, loader, plugin_state, reasons, actions, guide
):
    plugin.loader, plugin.plugin = loader, plugin_state
    plugin.reasons, plugin.actions, plugin.show_loader_guide = reasons, actions, guide
    if "payload_unavailable" in reasons:
        plugin.offered_version = None
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with settings_client(config_file, portrait_plugin=plugin) as client:
        refreshed = client.get(select_target(client, plugin.default_root), headers=headers)
        shell = refreshed.text.split('id="portrait-plugin"', 1)[1]
        link = re.search(r'<a href="([^"]+)" data-plugin-retry', shell)[1]
        assert not plugin.statuses
        page = client.get(unescape(link), headers=headers).text
        assert page.startswith("<!doctype html>") or "<!doctype html>" in page
        assert CONTROL + "#portrait-plugin" in page
        assert "data-plugin-install" not in page
        fragment = client.get(ROUTE + "/status", headers={"X-Kitshot-Fragment": "1"})
        assert ("data-plugin-install" in fragment.text) == (actions == ("install",))
        assert plugin.plans == {}
        assert shell.count("data-plugin-retry") == 1
        assert "data-plugin-folder open" in shell
        assert page.count("data-plugin-retry") == fragment.text.count("data-plugin-retry") == 1
        for markup in (page, fragment.text):
            assert 'class="plugin-status-head"' in markup
            assert ('class="plugin-details" open' in markup) == bool(
                any(reason != "game_running" for reason in reasons) or loader != "ready"
            )
            if reasons == ("game_running",):
                assert 'role="status" class="muted small plugin-notice"' in markup
    t = Translator(language)
    result = page.split('role="status"', 1)[1].split("</div>", 1)[0]
    checked_time = re.search(r"\d{2}:\d{2}:\d{2}", result)[0]
    assert t("portrait_plugin.checked_at", time=checked_time) in result
    assert (
        t("portrait_plugin.available_actions" if actions else "portrait_plugin.no_actions")
        in result
    )
    assert str(plugin.default_root) in page and AFFECTED in page and "Steam" in page
    assert t.has(f"portrait_plugin.loader.{loader}")
    assert t.has(f"portrait_plugin.plugin.{plugin_state}")
    assert f"<td>{t(f'portrait_plugin.loader.{loader}')}" in page
    assert f"<td>{t(f'portrait_plugin.plugin.{plugin_state}')}" in page
    for reason in reasons:
        assert t.has(f"portrait_plugin.reason.{reason}")
        assert t(f"portrait_plugin.reason.{reason}") in result
    for action in ("install", "update", "uninstall"):
        button = f'<button name="action" value="{action}">'
        assert (button in page) == (action in actions)
        if action in actions:
            assert t.has(f"portrait_plugin.action.{action}")
            assert f"{button}{t(f'portrait_plugin.action.{action}')}</button>" in page
    assert ("installation/unity_il2cpp.html" in page) == guide
    if guide:
        assert t("portrait_plugin.loader_setup") in page
        assert 'target="_blank" rel="noopener noreferrer"' in page
    assert plugin.writes == []


def test_picker_manual_selection_and_cancel_only_inspect(config_file, plugin, tmp_path):
    selected = tmp_path / "선택 & 다른 설치"
    picked = tmp_path / "Steam FM27"
    selections = iter((None, str(picked)))
    starts = []

    def browse(start, *, title):
        starts.append((start, title))
        return next(selections)

    with settings_client(config_file, portrait_plugin=plugin, browse=browse) as client:
        initial = client.get(select_target(client, selected))
        assert f'value="{selected}"' in unescape(initial.text)
        assert not plugin.statuses
        client.get(ROUTE + "/status")
        assert plugin.statuses[-1][0] == str(selected)
        assert f'method="post" action="{ROUTE}/select"' in initial.text
        assert f'formaction="{ROUTE}/browse"' in initial.text
        fields = {"fm_install": str(picked), "start": "//foreign.example/share"}
        cancel = client.post(ROUTE + "/browse", data=fields)
        assert f'value="{selected}"' in unescape(client.get(control_url(cancel)).text)
        choose = client.post(ROUTE + "/browse", data=fields)
        assert f'value="{picked}"' in client.get(control_url(choose)).text
        client.get(ROUTE + "/status")
        assert plugin.statuses[-1][0] == str(picked)
        assert starts == [(str(selected), "FM27 installation folder")] * 2
        assert plugin.confirmations == plugin.writes == []


@pytest.mark.parametrize("language", ["en", "ko"])
def test_preview_discloses_files_and_only_matching_post_applies(
    config_file, plugin, tmp_path, language
):
    selected = tmp_path / "Alternate & <FM27>"
    params = {"action": "update", "fm_install": str(selected)}
    headers = KOREAN_WINDOWS if language == "ko" else {}
    t = Translator(language)
    with settings_client(config_file, portrait_plugin=plugin) as client:
        select_target(client, selected)
        review = client.post(ROUTE + "/preview", data=params, headers=headers)
        assert review.status_code == 200 and review.headers["cache-control"] == "no-store"
        assert "Alternate &amp; &lt;FM27&gt;" in review.text
        assert "<FM27>" not in review.text
        token = preview_id(review.text)
        plan = plugin.plans[token]
        for path in (
            plan.root,
            plan.target,
            plan.staging,
            plan.rollback,
            plan.receipt,
            plan.journal,
            plan.lock,
        ):
            assert f"<code>{path}</code>" in unescape(review.text)
        assert CURRENT_DIGEST in review.text and OFFERED_DIGEST in review.text
        assert t("portrait_plugin.file_identity", version="1.0.0", size=1000) in review.text
        assert t("portrait_plugin.file_identity", version="2.0.0", size=2000) in review.text
        for key in ("confirm.update", "removal_scope", "restart", "antivirus"):
            assert t(f"portrait_plugin.{key}") in review.text
        back = re.search(r'<a class="button" href="([^"]+)">[^<]+</a>', review.text)[1]
        assert f'value="{selected}"' in unescape(client.get(unescape(back)).text)
        assert client.get(ROUTE + "/confirm", params={"preview_id": token}).status_code == 405
        assert (
            client.post("/settings/save", data={"notifications.new_pictures": ""}).status_code
            == 200
        )
        assert client.post("/settings", data={"action": "defaults"}).status_code == 303
        fields = {"preview_id": token}
        for refused in (
            {"X-CSRF-Token": "wrong"},
            {"Origin": "http://localhost:12345"},
            {"Host": "example.com"},
        ):
            response = client.post(ROUTE + "/confirm", data=fields, headers=refused)
            assert response.status_code == 403
        assert plugin.confirmations == plugin.writes == []
        response = client.post(ROUTE + "/confirm", data=fields, headers=headers)
        changed = client.get(control_url(response), headers=headers).text
        assert t("portrait_plugin.confirmed") in changed
        status = client.get(ROUTE + "/status", headers=headers).text
        assert t("portrait_plugin.plugin.current") in status
        assert '<button name="action" value="uninstall">' in status
        assert f'value="{selected}"' in unescape(changed)
        assert plugin.confirmations == [token]
        assert plugin.writes == [("update", plan.target)]
        replay = client.post(ROUTE + "/confirm", data=fields, headers=headers)
        assert t("portrait_plugin.error.stale_preview") in unescape(
            client.get(control_url(replay), headers=headers).text
        )
        assert plugin.writes == [("update", plan.target)]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"installed_version": "1.1.0"}, "stale_preview"),
        ({"offered_version": "3.0.0"}, "stale_preview"),
        ({"next_error": "permission_denied"}, "permission_denied"),
        ({"next_error": "locked"}, "locked"),
    ],
)
def test_failure_returns_to_selected_target_and_a_fresh_review(
    config_file, plugin, change, message
):
    selected = plugin.default_root
    with settings_client(config_file, portrait_plugin=plugin) as client:
        select_target(client, selected)
        params = {"action": "update", "fm_install": str(selected)}
        token = preview_id(client.post(ROUTE + "/preview", data=params).text)
        for field_name, value in change.items():
            setattr(plugin, field_name, value)
        denied = client.post(ROUTE + "/confirm", data={"preview_id": token})
        page = client.get(control_url(denied)).text
        assert f'value="{selected}"' in unescape(page)
        assert Translator("en")(f"portrait_plugin.error.{message}") in unescape(page)
        assert "internal reason" not in page and plugin.writes == []
        plugin.next_error = None
        new = preview_id(client.post(ROUTE + "/preview", data=params).text)
        assert new != token
        assert client.post(ROUTE + "/confirm", data={"preview_id": new}).status_code == 303
        assert len(plugin.writes) == 1


def test_confirmation_never_takes_the_action_or_target_from_form(config_file, plugin, tmp_path):
    original = tmp_path / "Original FM27"
    other = tmp_path / "Other FM27"
    with settings_client(config_file, portrait_plugin=plugin) as client:
        select_target(client, original)
        review = client.post(
            ROUTE + "/preview", data={"action": "update", "fm_install": str(original)}
        )
        token = preview_id(review.text)
        select_target(client, other)
        response = client.post(
            ROUTE + "/confirm",
            data={"preview_id": token, "fm_install": str(other), "action": "uninstall"},
        )
        assert response.status_code == 303
        target = original / "BepInEx" / "plugins" / "Kitshot.ManagerPortrait.dll"
        assert plugin.writes == [("update", target)]


def test_external_get_cannot_submit_an_installation_path(config_file, plugin):
    remote = "//foreign.example/share"
    data = {"fm_install": remote, "action": "update"}
    headers = {"Origin": "https://foreign.example", "Sec-Fetch-Site": "cross-site"}
    with settings_client(config_file, portrait_plugin=plugin) as client:
        assert client.get(CONTROL, params=data, headers=headers).status_code == 200
        assert not plugin.statuses
        assert client.get(ROUTE + "/status", params=data, headers=headers).status_code == 200
        assert plugin.statuses[-1][0] is None
        assert client.get(ROUTE + "/preview", params=data, headers=headers).status_code == 405
        assert client.post(ROUTE + "/select", data=data, headers=headers).status_code == 403
        assert client.post(ROUTE + "/browse", data=data, headers=headers).status_code == 403
        assert client.post(ROUTE + "/preview", data=data, headers=headers).status_code == 403
        assert all(root is None for root, _ in plugin.statuses)
        assert plugin.plans == {}
        assert plugin.confirmations == plugin.writes == []


@pytest.mark.parametrize("action", ["install", "uninstall"])
def test_install_and_uninstall_require_their_own_confirmation(config_file, plugin, action):
    plugin.actions = (action,)
    if action == "install":
        plugin.installed_version = None
    else:
        plugin.loader = "disabled"
    with settings_client(config_file, portrait_plugin=plugin) as client:
        review = client.post(ROUTE + "/preview", data={"action": action})
        assert review.status_code == 200
        assert Translator("en")(f"portrait_plugin.confirm.{action}") in review.text
        assert (CURRENT_DIGEST in review.text) == (action == "uninstall")
        assert (OFFERED_DIGEST in review.text) == (action == "install")
        assert ("Microsoft Defender" in review.text) == (action == "install")
        token = preview_id(review.text)
        plan = plugin.plans[token]
        assert plugin.confirmations == plugin.writes == []
        csrf = response_form_token(review)
        client.headers.pop("X-CSRF-Token")
        control_url(client.post(ROUTE + "/confirm", data={"preview_id": token, "csrf_token": csrf}))
        assert plugin.confirmations == [token]
        assert plugin.writes == [(action, plan.target)]


@pytest.mark.parametrize("language", ["en", "ko"])
def test_status_without_resolved_paths_does_not_render_none(config_file, language):
    class NoInstallation:
        def status(self, **kwargs):
            return PluginStatus(
                None, "auto", None, None, "indeterminate", reasons=("root_missing",)
            )

    t = Translator(language)
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with settings_client(config_file, portrait_plugin=NoInstallation()) as client:
        page = client.get(CONTROL, headers=headers).text
        shell = page.split('id="portrait-plugin"', 1)[1].split('id="about"', 1)[0]
        link = re.search(r'<a href="([^"]+)" data-plugin-retry', shell)[1]
        card = client.get(unescape(link), headers=headers).text
        assert t("portrait_plugin.unknown") in card
        assert t("portrait_plugin.reason.root_missing") in card
        assert "None" not in card


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize(
    ("action", "mode", "current", "backup", "effect"),
    [
        ("uninstall", "receipt_only", False, False, "receipt_only"),
        ("install", "resume", False, False, "resume.install"),
        ("update", "resume", True, False, "resume.update"),
        ("update", "resume", False, True, "resume.update_backup_present"),
        ("update", "finish_records", True, False, "finish_records"),
        ("update", "finish_records", True, True, "finish_records_with_backup"),
        ("uninstall", "resume", True, False, "resume.uninstall"),
    ],
)
def test_recovery_preview_describes_files_that_exist(
    config_file, plugin, monkeypatch, language, action, mode, current, backup, effect
):
    plugin.actions = (action,)
    plugin.installed_version = (
        "2.0.0" if current and mode == "finish_records" else ("1.0.0" if current else None)
    )
    preview = plugin.preview

    def recovery(*args, **kwargs):
        plan = preview(*args, **kwargs)
        return replace(
            plan,
            mode=mode,
            restart_required=mode != "receipt_only",
            staging=None if mode == "finish_records" else plan.staging,
            rollback=plan.target.with_name("verified-backup.tmp") if backup else plan.rollback,
            current_sha256=OFFERED_DIGEST if mode == "finish_records" else plan.current_sha256,
            rollback_version="1.0.0" if backup else None,
            rollback_sha256=CURRENT_DIGEST if backup else None,
            rollback_size=1000 if backup else None,
        )

    monkeypatch.setattr(plugin, "preview", recovery)
    t = Translator(language)
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with settings_client(config_file, portrait_plugin=plugin) as client:
        response = client.post(ROUTE + "/preview", data={"action": action}, headers=headers)
        assert response.status_code == 200
        page = response.text
        assert t.has(f"portrait_plugin.effect.{effect}")
        assert t(f"portrait_plugin.effect.{effect}") in page
        current_row = page.split(f"<th>{t('portrait_plugin.installed_file')}</th>", 1)[1].split(
            "</td>", 1
        )[0]
        assert ("SHA-256" in current_row) == current
        assert (t("portrait_plugin.no_file") in current_row) != current
        assert (t("portrait_plugin.backup_file") in page) == backup
        assert ("verified-backup.tmp" in page) == backup
        assert t("portrait_plugin.close_game") in page
        assert (t("portrait_plugin.restart") in page) == (mode != "receipt_only")
        assert plugin.confirmations == plugin.writes == []


@pytest.mark.parametrize("language", ["en", "ko"])
@pytest.mark.parametrize(
    ("current", "backup", "stage"),
    [
        (True, False, "verified"),
        (True, False, "missing"),
        (True, False, "unverified"),
        (False, True, "verified"),
        (False, True, "unverified"),
        (False, False, "unverified"),
    ],
)
def test_discard_update_preview_separates_removed_and_preserved_files(
    config_file, plugin, monkeypatch, language, current, backup, stage
):
    plugin.actions = ("uninstall",)
    plugin.installed_version = "1.0.0" if current else None
    preview = plugin.preview
    staged = stage == "verified"
    preserved = stage == "unverified"

    def discard(*args, **kwargs):
        plan = preview(*args, **kwargs)
        return replace(
            plan,
            mode="discard_update",
            restart_required=current,
            staging=plan.target.with_name("verified-stage.tmp") if staged else None,
            preserved_staging=plan.target.with_name("<unverified-stage>.tmp")
            if preserved
            else None,
            rollback=plan.target.with_name("verified-backup.tmp") if backup else None,
            offered_version="2.0.0" if staged else None,
            offered_sha256=OFFERED_DIGEST if staged else None,
            offered_size=2000 if staged else None,
            rollback_version="1.0.0" if backup else None,
            rollback_sha256=CURRENT_DIGEST if backup else None,
            rollback_size=1000 if backup else None,
        )

    monkeypatch.setattr(plugin, "preview", discard)
    t = Translator(language)
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with settings_client(config_file, portrait_plugin=plugin) as client:
        response = client.post(ROUTE + "/preview", data={"action": "uninstall"}, headers=headers)
        assert response.status_code == 200
        page = response.text
        assert t("portrait_plugin.effect.discard_update") in page
        assert (t("portrait_plugin.effect.discard_remove_current") in page) == current
        assert (t("portrait_plugin.effect.discard_target_empty") in page) != current
        assert (t("portrait_plugin.effect.discard_remove_staged") in page) == staged
        assert (t("portrait_plugin.effect.discard_remove_backup") in page) == backup
        assert (t("portrait_plugin.effect.discard_keep_staged") in page) == preserved
        assert (t("portrait_plugin.staged_file") in page) == staged
        assert (t("portrait_plugin.preserved_staging") in page) == preserved
        assert ("verified-stage.tmp</code>" in page) == staged
        assert ("&lt;unverified-stage&gt;.tmp" in page) == preserved
        assert "<unverified-stage>" not in page
        assert ("verified-backup.tmp</code>" in page) == backup
        assert (OFFERED_DIGEST in page) == staged
        assert (CURRENT_DIGEST in page) == (current or backup)
        assert (t("portrait_plugin.restart") in page) == current
        assert plugin.confirmations == plugin.writes == []


@pytest.mark.parametrize("language", ["en", "ko"])
def test_inline_install_discloses_and_installs_only_the_bundled_dll_once(
    config_file, tmp_path, monkeypatch, language
):
    from support.portrait_plugin import FmFixture, files_under, pin_synthetic_loader

    from kitshot.setup.portrait_plugin import PortraitPluginService
    from kitshot.setup.portrait_plugin_payload import DESTINATION, load_payload

    pin_synthetic_loader(monkeypatch)
    fm = FmFixture.create(tmp_path)
    fm.set_loader()
    before = files_under(fm.root)
    offered = load_payload()
    assert offered is not None
    service = PortraitPluginService(
        tmp_path / "store",
        detector=fm.detector(),
        process_state=lambda: "closed",
        local_app_data=tmp_path / "local",
    )
    headers = {"X-Kitshot-Fragment": "1"}
    if language == "ko":
        headers.update(KOREAN_WINDOWS)
    t = Translator(language)
    with settings_client(config_file, portrait_plugin=service) as client:
        select_target(client, fm.root)
        status = client.get(ROUTE + "/status", headers=headers)
        assert "data-plugin-install" in status.text and "preview_id" not in status.text
        fields = {
            name: unescape(value)
            for name, value in re.findall(
                r'<input type="hidden" name="(\w+)" value="([^"]*)"', status.text
            )
        }
        assert fields == {
            "csrf_token": client.headers["X-CSRF-Token"],
            "fm_install": str(fm.root),
            "expected_root": str(fm.root),
            "expected_version": offered.version,
        }
        fields["action"] = "install"
        review = client.post(ROUTE + "/preview", data=fields, headers=headers)
        assert review.status_code == 200 and review.headers["cache-control"] == "no-store"
        assert "<html" not in review.text and t("portrait_plugin.preview_title") not in review.text
        assert 'type="button" data-plugin-cancel' in review.text
        assert review.text.count('action="/settings/portrait-plugin/confirm"') == 1
        assert f"<code>{fm.target}</code>" in unescape(review.text)
        assert ".stage.tmp</code>" in review.text and offered.sha256 in review.text
        for key in (
            "purpose",
            "receipt",
            "journal",
            "lock",
            "removal_scope",
            "restart",
            "antivirus",
            "consent",
            "confirm.install",
        ):
            assert t(f"portrait_plugin.{key}") in review.text
        assert (
            "checked"
            not in re.search(r'<input type="checkbox" name="auto_update"[^>]*>', review.text)[0]
        )
        assert files_under(fm.root) == before
        confirm = {"preview_id": preview_id(review.text)}
        client.headers.pop("X-CSRF-Token")
        assert client.post(ROUTE + "/confirm", data=confirm).status_code == 403
        confirm["csrf_token"] = response_form_token(review)
        assert (
            client.post(
                ROUTE + "/confirm", data=confirm, headers={"Origin": "https://other.invalid"}
            ).status_code
            == 403
        )
        assert files_under(fm.root) == before
        control_url(client.post(ROUTE + "/confirm", data=confirm))
        assert files_under(fm.root) == {**before, DESTINATION: offered.data}
        assert not service.status().auto_update
        replay = client.post(ROUTE + "/confirm", data=confirm)
        assert Translator("en")("portrait_plugin.error.stale_preview") in unescape(
            client.get(control_url(replay)).text
        )
        assert files_under(fm.root) == {**before, DESTINATION: offered.data}


def test_inline_preview_refuses_stale_targets_and_recovery(config_file, plugin, monkeypatch):
    plugin.actions = ("install",)
    plugin.installed_version = None
    plugin.plugin = "absent"
    headers = {"X-Kitshot-Fragment": "1"}
    fields = {
        "action": "install",
        "expected_root": str(plugin.default_root),
        "expected_version": plugin.offered_version,
    }
    with settings_client(config_file, portrait_plugin=plugin) as client:

        def reject(**changes):
            response = client.post(ROUTE + "/preview", data=fields | changes, headers=headers)
            assert response.status_code == 409 and "preview_id" not in response.text

        for refused in ({"Origin": "https://other.invalid"}, {"X-CSRF-Token": "wrong"}):
            denied = client.post(ROUTE + "/preview", data=fields, headers=headers | refused)
            assert denied.status_code == 403
        reject(action="update")
        reject(fm_install="stale selection")
        assert plugin.plans == {}
        reject(expected_root="wrong folder")
        reject(expected_version="old version")
        plugin.actions = ()
        reject()
        plugin.actions = ("install",)
        plugin.plugin = "interrupted"
        assert "data-plugin-install" not in client.get(ROUTE + "/status", headers=headers).text
        preview = plugin.preview
        monkeypatch.setattr(
            plugin, "preview", lambda *a, **kw: replace(preview(*a, **kw), mode="resume")
        )
        reject()

        def select_during_preview(*args, **kwargs):
            plan = preview(*args, **kwargs)
            select_target(client, plugin.default_root.parent / "Other")
            return plan

        plugin.plugin = "absent"
        monkeypatch.setattr(plugin, "preview", select_during_preview)
        reject()
        assert plugin.confirmations == plugin.writes == []


@pytest.mark.parametrize("opt_in", [False, True])
def test_portrait_plugin_scoped_consent_and_explicit_retry(
    config_file, tmp_path, opt_in, monkeypatch
):
    from support.portrait_plugin import FmFixture, bundle, files_under, pin_synthetic_loader, write

    from kitshot.platform.portrait_plugin_evidence import installation_key
    from kitshot.setup.portrait_plugin import PortraitPluginService

    pin_synthetic_loader(monkeypatch)
    fm = FmFixture.create(tmp_path)
    fm.set_loader()
    local = tmp_path / "local"
    service = PortraitPluginService(
        tmp_path / "store",
        detector=fm.detector(),
        load_bundle=lambda: bundle("1.1.0"),
        process_state=lambda: "closed",
        local_app_data=local,
    )
    with settings_client(config_file, portrait_plugin=service) as client:
        select_target(client, fm.root)
        preview = client.post(
            ROUTE + "/preview", data={"action": "install", "fm_install": str(fm.root)}
        )
        box = re.search(r'<input type="checkbox" name="auto_update"[^>]*>', preview.text)[0]
        assert "checked" not in box and 'value="1"' in box
        assert not fm.target.exists()
        fields = {"preview_id": preview_id(preview.text)}
        if opt_in:
            fields["auto_update"] = "1"
        control_url(client.post(ROUTE + "/confirm", data=fields))
        assert service.status().auto_update is opt_in
        before = files_under(fm.root)
        path = write(
            local / "Kitshot" / "manager-portrait" / f"{installation_key(fm.root)}.json", b"bad"
        )
        checkpoint = write(path.with_suffix(".json.lock"), b"interrupted")

        def action(name):
            status = client.get(ROUTE + "/status", headers={"X-Kitshot-Recheck": "1"})
            assert response_form_token(status) == client.headers["X-CSRF-Token"]
            assert f'name="local_action" value="{name}"' in status.text
            assert 'role="switch"' in status.text
            assert ".Kitshot.ManagerPortrait.*.stage.tmp" in status.text
            assert ".Kitshot.ManagerPortrait.*.old.tmp" in status.text
            scope = re.search(r'name="scope" value="([^"]+)"', status.text)[1]
            return {"scope": scope, "local_action": name}

        change = "disable" if opt_in else "enable"
        params = action(change)
        assert client.get(ROUTE + "/local", params=params).status_code == 405
        assert (
            client.post(
                ROUTE + "/local", data=params, headers={"X-CSRF-Token": "wrong"}
            ).status_code
            == 403
        )
        assert (
            client.post(
                ROUTE + "/local", data=params, headers={"Origin": "https://example.invalid"}
            ).status_code
            == 403
        )
        select_target(client, tmp_path / "another")
        stale = client.post(ROUTE + "/local", data=params | {"fm_install": str(fm.root)})
        assert (
            Translator("en")("portrait_plugin.error.stale_preview")
            in client.get(control_url(stale)).text
        )
        assert service.status().auto_update is opt_in
        select_target(client, fm.root)
        control_url(client.post(ROUTE + "/local", data=action(change)))
        assert service.status().auto_update is not opt_in
        if not opt_in:
            control_url(client.post(ROUTE + "/local", data=action("disable")))
        assert not service.status().auto_update
        replay = client.post(ROUTE + "/local", data=params)
        assert (
            Translator("en")("portrait_plugin.error.stale_preview")
            in client.get(control_url(replay)).text
        )
        retry = action("recheck")
        assert path.read_bytes() == b"bad" and checkpoint.read_bytes() == b"interrupted"
        control_url(client.post(ROUTE + "/local", data=retry))
        assert not path.exists() and checkpoint.read_bytes() == b""
        assert files_under(fm.root) == before


@pytest.mark.parametrize("language", ["en", "ko"])
def test_relocated_installation_warning_in_status_and_removal_confirmation(
    config_file, plugin, language
):
    plugin.reasons = ("other_installation",)
    plugin.actions = ("uninstall",)
    message = Translator(language)("portrait_plugin.reason.other_installation")
    headers = KOREAN_WINDOWS if language == "ko" else {}
    with settings_client(config_file, portrait_plugin=plugin) as client:
        status = client.get(ROUTE + "/status", headers=headers)
        assert message in status.text
        assert '<button name="action" value="update">' not in status.text
        review = client.post(ROUTE + "/preview", data={"action": "uninstall"}, headers=headers)
        assert message in review.text and CURRENT_DIGEST in review.text
        assert plugin.confirmations == plugin.writes == []
