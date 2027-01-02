import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest
from support.portrait_plugin import (
    LOADER_VERSION,
    FmFixture,
    bundle,
    files_under,
    pin_synthetic_loader,
    write,
)

from kitshot.platform.portrait_plugin_evidence import ProbeResult, installation_key
from kitshot.platform.portrait_plugin_files import MutationFile
from kitshot.setup import portrait_plugin
from kitshot.setup.portrait_plugin import PluginError, PortraitPluginService


@pytest.fixture
def scenario(tmp_path, monkeypatch):
    pin_synthetic_loader(monkeypatch)
    fm = FmFixture.create(tmp_path, "Football Manager 27 - 새 라이브러리")
    fm.set_loader()
    state = {"bundle": bundle(), "game": "closed", "clock": 0.0}
    data = tmp_path / "kitshot-data"
    app = PortraitPluginService(
        data,
        detector=fm.detector(),
        load_bundle=lambda: state["bundle"],
        process_state=lambda: state["game"],
        clock=lambda: state["clock"],
        local_app_data=tmp_path / "local",
    )
    return fm, app, state


def test_missing_payload_and_running_game_are_both_reported(scenario):
    _, app, state = scenario
    state.update(bundle=None, game="running")
    status = app.status()
    assert status.actions == ()
    assert {"payload_unavailable", "game_running"} <= set(status.reasons)


def confirm(app, action):
    return app.confirm(app.preview(action).id)


def test_install_preview_cancel_update_and_remove_touch_only_reviewed_files(scenario):
    fm, app, state = scenario
    before = files_under(fm.root)
    assert app.status().actions == ("install",)
    assert app.status().plugin == "absent"
    dismissed = app.preview("install")
    assert dismissed.target == fm.target and dismissed.root == fm.root
    assert dismissed.current_sha256 is None
    assert dismissed.offered_sha256 == state["bundle"].sha256
    assert dismissed.offered_size == len(state["bundle"].data)
    assert dismissed.staging.parent == fm.target.parent
    assert dismissed.staging.suffix == ".tmp"
    assert not app.data_dir.exists()
    assert files_under(fm.root) == before

    install = app.preview("install", configured_root=fm.root)
    assert app.confirm(install.id).source == "configured"
    assert fm.target.read_bytes() == state["bundle"].data
    assert app.status().plugin == "current"
    assert app.status().actions == ("uninstall",)
    with pytest.raises(PluginError, match="stale_preview"):
        app.confirm(install.id)
    with pytest.raises(PluginError, match="stale_preview"):
        app.confirm(dismissed.id)

    state["bundle"] = bundle("1.1.0", b"version two")
    assert app.status().plugin == "update_available"
    preview = app.preview("update")
    assert preview.current_version == "1.0.0" and preview.offered_version == "1.1.0"
    assert preview.staging.parent == preview.rollback.parent == fm.target.parent
    assert preview.staging != preview.rollback
    assert app.confirm(preview.id).installed_version == "1.1.0"
    assert not preview.staging.exists() and not preview.rollback.exists()
    assert confirm(app, "uninstall").plugin == "absent"
    assert files_under(fm.root) == before
    assert not preview.receipt.exists() and not preview.journal.exists()


def test_identical_unowned_edited_unknown_and_missing_targets(scenario):
    fm, app, state = scenario
    write(fm.target, state["bundle"].data)
    assert app.status().plugin == "conflict"
    assert app.status().actions == ()
    fm.target.unlink()
    confirm(app, "install")
    fm.target.write_bytes(b"edited")
    assert app.status().plugin == "conflict"
    with pytest.raises(PluginError, match="conflict"):
        app.preview("uninstall")
    assert fm.target.read_bytes() == b"edited"
    fm.target.unlink()
    assert app.status().plugin == "missing"
    assert app.status().actions == ("uninstall",)
    plan = app.preview("uninstall")
    assert plan.mode == "receipt_only" and plan.current_sha256 is None
    assert not plan.restart_required
    assert app.confirm(plan.id).plugin == "absent"


def test_install_requires_supported_build_loader_and_verified_bundle(scenario):
    fm, app, state = scenario
    fm.set_loader(enabled=False)
    assert "loader_disabled" in app.status().reasons
    assert app.status().actions == ()
    fm.set_loader(enabled=True)
    for build in ("27.1.0+2222", "27.3.0+3333"):
        fm.set_build(build)
        assert "build_untested" in app.status().reasons
        assert app.status().actions == ()
    fm.set_build("27.2.0+2531741")
    state["bundle"] = bundle(loader_version="6.0.0-be.793+different")
    assert "loader_untested" in app.status().reasons
    assert app.status().actions == ()
    state["bundle"] = replace(bundle(), sha256="invalid")
    assert "payload_unavailable" in app.status().reasons
    assert app.status().actions == ()
    with pytest.raises(PluginError, match="ineligible"):
        app.preview("install")


def test_only_offer_guide_for_missing_loader_on_eligible_build(tmp_path):
    fm = FmFixture.create(tmp_path)
    app = PortraitPluginService(
        tmp_path / "app",
        detector=fm.detector(),
        load_bundle=bundle,
        process_state=lambda: "closed",
    )
    status = app.status()
    assert status.show_loader_guide and "loader_absent" in status.reasons
    (fm.root / "BepInEx").mkdir()
    assert not app.status().show_loader_guide


def test_remove_owned_after_build_loader_and_bundle_changes(scenario):
    fm, app, state = scenario
    confirm(app, "install")
    fm.set_build("27.3.2+2531742")
    fm.set_loader(enabled=False)
    state["bundle"] = None
    assert app.status().plugin == "owned"
    assert app.status().actions == ("uninstall",)
    assert confirm(app, "uninstall").plugin == "absent"


def test_bundle_downgrades_and_same_version_updates_are_ineligible(scenario):
    _fm, app, state = scenario
    state["bundle"] = bundle("2.0.0")
    confirm(app, "install")
    for version in ("1.9.9", "2.0.0"):
        state["bundle"] = bundle(version, b"different")
        assert app.status().plugin == "owned"
        assert app.status().actions == ("uninstall",)


@pytest.mark.parametrize(
    ("state_value", "code"), [("running", "game_running"), ("unknown", "process_unknown")]
)
def test_game_process_state_is_rechecked_on_confirm(scenario, state_value, code):
    fm, app, state = scenario
    preview = app.preview("install")
    before = files_under(fm.root)
    state["game"] = state_value
    with pytest.raises(PluginError, match=code):
        app.confirm(preview.id)
    assert files_under(fm.root) == before
    assert not preview.journal.exists()


def test_expired_and_stale_preview_tokens_preserve_new_bytes(scenario):
    fm, app, state = scenario
    preview = app.preview("install")
    state["clock"] += 310
    with pytest.raises(PluginError, match="stale_preview"):
        app.confirm(preview.id)
    preview = app.preview("install")
    write(fm.target, b"later user's DLL")
    with pytest.raises(PluginError, match="stale_preview"):
        app.confirm(preview.id)
    assert fm.target.read_bytes() == b"later user's DLL"
    assert not preview.journal.exists()


def test_cross_install_ownership_is_not_adopted(scenario, tmp_path):
    fm, app, state = scenario
    confirm(app, "install")
    alternate = FmFixture.create(tmp_path / "another-library")
    alternate.set_loader()
    write(alternate.target, state["bundle"].data)
    assert app.status(alternate.root).plugin == "conflict"
    assert app.status().plugin == "current"
    baseline = files_under(fm.root)
    assert files_under(fm.root) == baseline


def test_two_confirmations_can_apply_only_one_install(scenario):
    fm, app, state = scenario
    second = PortraitPluginService(
        app.data_dir,
        detector=fm.detector(),
        load_bundle=lambda: state["bundle"],
        process_state=lambda: "closed",
    )
    previews = [(service, service.preview("install").id) for service in (app, second)]

    def run(pair):
        service, token = pair
        try:
            service.confirm(token)
        except PluginError as exc:
            return exc.code
        return "applied"

    with ThreadPoolExecutor(2) as threads:
        results = list(threads.map(run, previews))
    assert results.count("applied") == 1
    assert set(results) <= {"applied", "locked", "stale_preview"}
    assert fm.target.read_bytes() == state["bundle"].data


def test_no_clobber_if_a_foreign_dll_appears_during_atomic_install(scenario, monkeypatch):
    fm, app, _state = scenario
    preview = app.preview("install")
    initial_rename = MutationFile.rename

    def rename(file, destination):
        if destination == fm.target:
            write(fm.target, b"racing DLL")
        initial_rename(file, destination)

    monkeypatch.setattr(MutationFile, "rename", rename)
    with pytest.raises(PluginError, match="conflict"):
        app.confirm(preview.id)
    assert not preview.staging.exists() and not preview.journal.exists()
    assert fm.target.read_bytes() == b"racing DLL"


def test_nonclobber_if_plugin_directory_is_replaced_after_preview(scenario, tmp_path):
    fm, app, _state = scenario
    preview = app.preview("install")
    originals = fm.target.parent.rename(tmp_path / "old-plugins")
    fm.target.parent.mkdir()
    write(fm.target.with_name("Other.dll"), b"present in replacement")
    before = files_under(fm.root)
    with pytest.raises(PluginError, match="stale_preview"):
        app.confirm(preview.id)
    assert not preview.staging.exists()
    assert files_under(fm.root) == before
    assert (originals / "Unrelated.dll").read_bytes() == b"still another mod"


@pytest.mark.parametrize(
    "phase",
    [
        "before_stage",
        "stage_identity",
        "partial_stage",
        "before_placement",
        "after_placement",
        "receipt",
    ],
)
def test_interrupted_install_can_be_resumed_only_on_fresh_confirmation(
    scenario, monkeypatch, phase
):
    fm, app, state = scenario
    first = app.preview("install")
    stage = app._stage
    write_dll = MutationFile.write
    rename = MutationFile.rename
    record = portrait_plugin.write_record

    def abort(*args, **kwargs):
        raise PermissionError

    def partial(file, data):
        write_dll(file, data[:2])
        raise PermissionError

    def interrupt_rename(file, destination):
        if phase == "after_placement":
            rename(file, destination)
        raise PermissionError

    def interrupt_record(path, value):
        if path == first.receipt or (phase == "stage_identity" and value.staged_id is not None):
            raise PermissionError
        record(path, value)

    if phase == "before_stage":
        monkeypatch.setattr(app, "_stage", abort)
    elif phase == "partial_stage":
        monkeypatch.setattr(MutationFile, "write", partial)
    elif phase in ("before_placement", "after_placement"):
        monkeypatch.setattr(MutationFile, "rename", interrupt_rename)
    else:
        monkeypatch.setattr(portrait_plugin, "write_record", interrupt_record)
    with pytest.raises(PluginError, match="permission_denied"):
        app.confirm(first.id)

    monkeypatch.setattr(app, "_stage", stage)
    monkeypatch.setattr(MutationFile, "write", write_dll)
    monkeypatch.setattr(MutationFile, "rename", rename)
    monkeypatch.setattr(portrait_plugin, "write_record", record)
    if phase == "stage_identity":
        assert not first.staging.exists()
    before = files_under(fm.root)
    local = files_under(app.data_dir)
    assert app.status().plugin == "interrupted"
    again = app.preview("install")
    assert again.journal == first.journal
    if phase in ("after_placement", "receipt"):
        assert again.staging is None and again.mode == "finish_records"
        assert again.current_sha256 == state["bundle"].sha256
    else:
        assert again.staging == first.staging and again.mode == "resume"
    assert files_under(fm.root) == before
    assert files_under(app.data_dir) == local
    assert app.confirm(again.id).plugin == "current"
    assert not first.staging.exists() and not first.journal.exists()
    assert fm.target.read_bytes() == state["bundle"].data


def test_interrupted_update_recovers_verified_displaced_target(scenario, monkeypatch):
    fm, app, state = scenario
    confirm(app, "install")
    current = fm.target.read_bytes()
    state["bundle"] = bundle("2.0.0", b"upgraded")
    preview = app.preview("update")
    real_rename = MutationFile.rename

    def interrupted(file, destination):
        real_rename(file, destination)
        if destination == preview.rollback:
            raise PermissionError

    monkeypatch.setattr(MutationFile, "rename", interrupted)
    with pytest.raises(PluginError, match="permission_denied"):
        app.confirm(preview.id)
    monkeypatch.setattr(MutationFile, "rename", real_rename)
    assert not fm.target.exists()
    assert preview.rollback.read_bytes() == current
    assert app.status().plugin == "interrupted"
    assert confirm(app, "update").plugin == "current"
    assert fm.target.read_bytes() == b"upgraded"
    assert not preview.rollback.exists() and not preview.staging.exists()


def test_recovery_never_removes_a_foreign_replacement(scenario, monkeypatch):
    fm, app, state = scenario
    confirm(app, "install")
    state["bundle"] = bundle("2.0.0", b"upgrade")
    first = app.preview("update")
    original_rename = MutationFile.rename

    def rename(file, destination: Path):
        if destination == fm.target:
            write(fm.target, b"unexpected")
        original_rename(file, destination)

    monkeypatch.setattr(MutationFile, "rename", rename)
    with pytest.raises(PluginError, match="conflict"):
        app.confirm(first.id)
    assert fm.target.read_bytes() == b"unexpected"
    assert first.rollback.read_bytes() != b"unexpected"
    assert app.status().plugin == "conflict"
    with pytest.raises(PluginError, match="conflict"):
        app.preview("update")
    assert fm.target.read_bytes() == b"unexpected"


def test_interrupted_uninstall_after_dll_removal_with_missing_payload(scenario, monkeypatch):
    fm, app, state = scenario
    confirm(app, "install")
    original = MutationFile.remove

    def interrupt(file):
        original(file)
        raise PermissionError

    monkeypatch.setattr(MutationFile, "remove", interrupt)
    with pytest.raises(PluginError, match="permission_denied"):
        confirm(app, "uninstall")
    monkeypatch.setattr(MutationFile, "remove", original)
    state["bundle"] = None
    assert not fm.target.exists()
    assert app.status().plugin == "interrupted"
    assert confirm(app, "uninstall").plugin == "absent"


def test_corrupt_or_moved_records_never_establish_ownership(scenario):
    fm, app, _state = scenario
    initial = app.preview("install")
    app.confirm(initial.id)
    initial.receipt.write_text("{}", encoding="utf-8")
    assert "local_state_unavailable" in app.status().reasons
    with pytest.raises(PluginError, match="conflict"):
        app.preview("uninstall")
    assert fm.target.exists()


def test_retry_preserves_unexpected_bytes_in_a_claimed_stage(scenario, monkeypatch):
    fm, app, _state = scenario
    plan = app.preview("install")
    write_dll = MutationFile.write

    def partial(file, data):
        write_dll(file, data[:2])
        raise PermissionError

    monkeypatch.setattr(MutationFile, "write", partial)
    with pytest.raises(PluginError, match="permission_denied"):
        app.confirm(plan.id)
    plan.staging.write_bytes(b"foreign data in the staged file")
    with pytest.raises(PluginError, match="conflict"):
        confirm(app, "install")
    assert plan.staging.read_bytes() == b"foreign data in the staged file"
    assert not fm.target.exists()


@pytest.mark.parametrize("interruption", [False, True])
def test_can_remove_parked_update_and_verified_stage_without_payload(
    scenario, monkeypatch, interruption
):
    fm, app, state = scenario
    confirm(app, "install")
    initial = state["bundle"]
    state["bundle"] = bundle("2.0.0", b"upgrade")
    update = app.preview("update")
    rename = MutationFile.rename

    def stop_after_parking(file, destination):
        rename(file, destination)
        if destination == update.rollback:
            raise PermissionError

    monkeypatch.setattr(MutationFile, "rename", stop_after_parking)
    with pytest.raises(PluginError, match="permission_denied"):
        app.confirm(update.id)
    monkeypatch.setattr(MutationFile, "rename", rename)
    fm.set_build("27.4.0+2531749")
    state["bundle"] = None
    assert app.status().actions == ("uninstall",)
    plan = app.preview("uninstall")
    assert plan.mode == "discard_update"
    assert plan.current_version is None and plan.rollback_sha256 == initial.sha256
    assert plan.staging == update.staging
    assert plan.rollback == update.rollback

    if interruption:
        remove = MutationFile.remove

        def stop_after_stage(file):
            remove(file)
            raise PermissionError

        monkeypatch.setattr(MutationFile, "remove", stop_after_stage)
        with pytest.raises(PluginError, match="permission_denied"):
            app.confirm(plan.id)
        monkeypatch.setattr(MutationFile, "remove", remove)
        plan = app.preview("uninstall")
        assert plan.mode == "discard_update" and plan.staging is None
    assert app.confirm(plan.id).plugin == "absent"
    assert not fm.target.exists()
    assert not update.staging.exists() and not update.rollback.exists()
    assert fm.target.with_name("Unrelated.dll").read_bytes() == b"still another mod"


@pytest.mark.parametrize(
    "staging_state", ["missing", "partial", "verified", "edited", "unreadable"]
)
def test_uninstall_interrupted_update_while_previous_dll_is_active(
    scenario,
    monkeypatch,
    staging_state,
):
    fm, app, state = scenario
    confirm(app, "install")
    installed = state["bundle"]
    state["bundle"] = bundle("2.0.0", b"staged payload data")
    preview = app.preview("update")
    write_dll = MutationFile.write

    def abort(*args, **kwargs):
        raise PermissionError

    def partial(file, data):
        write_dll(file, data[:5])
        raise PermissionError

    with monkeypatch.context() as patch:
        if staging_state == "missing":
            patch.setattr(app, "_stage", abort)
        elif staging_state == "partial":
            patch.setattr(MutationFile, "write", partial)
        else:
            patch.setattr(app, "_place", abort)
        with pytest.raises(PluginError, match="permission_denied"):
            app.confirm(preview.id)
    if staging_state == "edited":
        preview.staging.write_bytes(b"third party bytes")
    stage_after_interrupt = preview.staging.read_bytes() if preview.staging.exists() else None
    if staging_state == "unreadable":
        inspect_file = portrait_plugin.inspect_file

        def blocked(path):
            if path == preview.staging:
                raise PermissionError
            return inspect_file(path)

        monkeypatch.setattr(portrait_plugin, "inspect_file", blocked)
    assert fm.target.read_bytes() == installed.data
    fm.set_build("27.3.0+2532999")
    fm.set_loader(enabled=False)
    state["bundle"] = None
    assert app.status().actions == ("uninstall",)

    plan = app.preview("uninstall")
    assert plan.mode == "discard_update" and plan.restart_required
    assert plan.current_sha256 == installed.sha256 and plan.rollback is None
    assert plan.staging == (preview.staging if staging_state == "verified" else None)
    assert plan.preserved_staging == (
        preview.staging if staging_state in ("partial", "edited", "unreadable") else None
    )
    assert app.confirm(plan.id).plugin == "absent"
    assert not fm.target.exists()
    assert not plan.receipt.exists() and not plan.journal.exists()
    if plan.preserved_staging is not None:
        assert plan.preserved_staging.read_bytes() == stage_after_interrupt
    else:
        assert not preview.staging.exists()
    assert fm.target.with_name("Unrelated.dll").read_bytes() == b"still another mod"


def test_resume_confirmed_uninstall_after_active_update_stage_cleanup(scenario, monkeypatch):
    fm, app, state = scenario
    confirm(app, "install")
    state["bundle"] = bundle("2.0.0", b"new payload")
    original_remove = MutationFile.remove
    update = app.preview("update")

    def abort(*args, **kwargs):
        raise PermissionError

    def remove(file):
        original_remove(file)
        if file.path == update.staging:
            raise PermissionError

    with monkeypatch.context() as patch:
        patch.setattr(app, "_place", abort)
        with pytest.raises(PluginError, match="permission_denied"):
            app.confirm(update.id)
    state["bundle"] = None
    uninstall = app.preview("uninstall")
    with monkeypatch.context() as patch:
        patch.setattr(MutationFile, "remove", remove)
        with pytest.raises(PluginError, match="permission_denied"):
            app.confirm(uninstall.id)
    assert not update.staging.exists()
    assert fm.target.exists()
    resumed = app.preview("uninstall")
    assert resumed.mode == "discard_update" and resumed.staging is None
    assert app.confirm(resumed.id).plugin == "absent"
    assert not fm.target.exists() and not resumed.journal.exists()


@pytest.mark.skipif(os.name == "nt", reason="Symlink creation requires a Windows privilege")
def test_local_record_link_ancestor_is_rejected_before_resolution(scenario, tmp_path, monkeypatch):
    fm, _app, state = scenario
    outside = tmp_path / "outside"
    outside.mkdir()
    alias = tmp_path / "aliased-records"
    alias.symlink_to(outside, target_is_directory=True)
    original_resolve = Path.resolve

    def resolve(path, *args, **kwargs):
        assert not path.is_relative_to(alias), "Cannot resolve via an unverified ancestor"
        return original_resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    app = PortraitPluginService(
        alias / "missing",
        detector=fm.detector(),
        load_bundle=lambda: state["bundle"],
        process_state=lambda: "closed",
    )
    assert "unsafe_path" in app.status().reasons
    with pytest.raises(PluginError, match="unsafe_path"):
        app.preview("install")
    assert list(outside.iterdir()) == []


@pytest.mark.parametrize("version", ["1.1.0", "1.1.1", "1.1.9"])
def test_probe_capable_dll_keeps_platform_and_loader_guards_on_unlisted_patch(scenario, version):
    fm, app, state = scenario
    confirm(app, "install")
    fm.set_build("27.2.1+2536568")
    assert app.status().probe.state == "legacy"
    state["bundle"] = bundle(version, b"probe fixture")
    status = app.status()
    assert status.actions == ("update", "uninstall")
    assert "build_untested" not in status.reasons
    fm.set_loader(enabled=False)
    assert app.status().actions == ("uninstall",)
    fm.set_loader()
    fm.set_build("28.0.0+2536568", "Football Manager 28")
    assert app.status().actions == ("uninstall",)
    fm.set_build("27.2.1+2536568")
    state["bundle"] = bundle(version, b"probe fixture", loader_version="6.0.0-be.793+wrong")
    assert "loader_untested" in app.status().reasons and app.status().actions == ("uninstall",)
    # Even matching unpinned metadata on both sides cannot authorize the probe.
    for path, meta in fm.metadata.items():
        if path.parent.name == "core":
            meta["ProductVersion"] = "6.0.0-be.793+wrong"
    assert "loader_untested" in app.status().reasons and app.status().actions == ("uninstall",)
    fm.set_loader()
    write(fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll", b"wrong digest")
    state["bundle"] = bundle(version, b"probe fixture", loader_version=LOADER_VERSION)
    assert "loader_untested" in app.status().reasons and app.status().actions == ("uninstall",)


@pytest.mark.parametrize(
    ("version", "loader"),
    [
        ("1.2.0", "6.0.0-be.794+abc"),
        ("1.2.0", "6.0.0-be.700"),
        ("1.2.0", "6.0.0"),
        ("1.10.0", "6.1.0"),
        ("2.0.0", "6.1.2-rc.1+build.2"),
    ],
)
def test_unpinned_probe_install_and_update_on_ready_loader(scenario, version, loader):
    fm, app, state = scenario
    fm.set_build("27.2.1+2536568")
    fm.set_loader(version=loader, data=b"alternate loader assembly")
    state["bundle"] = bundle(version, b"probe fixture", loader_version=loader)
    status = app.status()
    assert status.loader == "ready" and status.actions == ("install",)
    assert "loader_untested" not in status.reasons
    assert confirm(app, "install").installed_version == version
    major, minor, patch = map(int, version.split("."))
    state["bundle"] = bundle(f"{major}.{minor}.{patch + 1}", b"updated fixture")
    assert app.status().actions == ("update", "uninstall")
    assert "loader_untested" not in app.status().reasons
    fm.set_loader(enabled=False, version=loader)
    assert app.status().actions == ("uninstall",)
    assert "loader_disabled" in app.status().reasons
    fm.set_loader(version=loader)
    fm.set_build("28.0.0+2536568", "Football Manager 28")
    assert app.status().actions == ("uninstall",)
    fm.set_build("27.2.1+2536568")
    assert confirm(app, "update").installed_version == state["bundle"].version


@pytest.mark.parametrize(
    "state_name", ["absent", "disabled", "partial", "incompatible", "indeterminate"]
)
def test_unpinned_payload_rejects_nonready_loader(scenario, state_name):
    fm, app, state = scenario
    state["bundle"] = bundle("1.2.0")
    if state_name == "absent":
        # The detector requires all loader traces to be absent.
        shutil.rmtree(fm.root / "BepInEx")
        shutil.rmtree(fm.root / "dotnet")
        for name in ("winhttp.dll", ".doorstop_version", "doorstop_config.ini"):
            (fm.root / name).unlink()
    elif state_name == "disabled":
        fm.set_loader(enabled=False)
    elif state_name == "partial":
        (fm.root / "BepInEx/core/Il2CppInterop.Runtime.dll").unlink()
    elif state_name == "incompatible":
        write(fm.root / "BepInEx/core/BepInEx.Unity.Mono.dll")
    else:
        fm.metadata[fm.root / "BepInEx/core/BepInEx.Core.dll"]["ProductVersion"] = "6.0.0"
    status = app.status()
    assert status.loader == state_name
    assert status.actions == () and f"loader_{state_name}" in status.reasons


@pytest.fixture
def runtime_record(scenario):
    fm, app, state = scenario
    state["bundle"] = bundle("1.1.0", b"candidate")
    fm.set_build("27.2.1+2536568")
    stamp = write(fm.root / "BepInEx/interop/assembly-hash.txt")
    assert confirm(app, "install").probe == ProbeResult()
    key = installation_key(fm.root)
    path = app.local_app_data / "Kitshot/manager-portrait" / f"{key}.json"
    assert not path.parent.exists()

    def digest(name):
        return hashlib.sha256((fm.root / name).read_bytes()).hexdigest()

    record = {
        "schema": 1,
        "probe_revision": 1,
        "installation_key": key,
        "loader_identity": LOADER_VERSION,
        "game_assembly_sha256": digest("GameAssembly.dll"),
        "fm_exe_sha256": digest("fm.exe"),
        "metadata_sha256": digest("fm_Data/il2cpp_data/Metadata/global-metadata.dat"),
        "loader_sha256": digest("BepInEx/core/BepInEx.Unity.IL2CPP.dll"),
        "dll_sha256": digest(fm.target),
        "interop_stamp": stamp.stat().st_mtime_ns // 100 + 116444736000000000,
        "state": "assigned",
        "stage": "binding.assigned",
        "pid": 42,
    }
    write(path, json.dumps(record))
    return path, record, stamp


def test_status_matches_full_runtime_identity_and_ignores_corrupt_results(scenario, runtime_record):
    fm, app, state = scenario
    path, record, stamp = runtime_record
    original = path.read_bytes()
    checkpoint = write(path.with_suffix(".json.lock"), b"private")
    files = files_under(fm.root)
    assigned = ProbeResult("assigned", "binding.assigned")
    assert app.status().probe == assigned
    state["bundle"] = None
    assert app.status().probe == assigned
    assert files_under(fm.root) == files
    assert path.read_bytes() == original and checkpoint.read_bytes() == b"private"
    for field in record:
        changed = dict(record)
        del changed[field]
        write(path, json.dumps(changed))
        assert app.status().probe == ProbeResult(), field
    for wrong in (
        {"unexpected": 1},
        {"schema": True},
        {"probe_revision": 1.0},
        {"probe_revision": 2},
        {"pid": 0},
        {"pid": True},
        {"pid": 2**31},
        {"stage": "hook.patch"},
        {"state": "unknown"},
        {"state": {}},
        {"loader_identity": LOADER_VERSION.split("+")[0]},
        {"installation_key": "a" * 64},
        {"dll_sha256": "b" * 64},
        {"interop_stamp": str(record["interop_stamp"])},
        {"interop_stamp": record["interop_stamp"] + 1},
    ):
        write(path, json.dumps(record | wrong))
        assert app.status().probe == ProbeResult(), wrong
    for invalid in (b"[]", b"\xff", b"{", original + b" " * 4096, b'{"pid":42,' + original[1:]):
        write(path, invalid)
        assert app.status().probe == ProbeResult()
    write(path, original)
    for name in (
        "GameAssembly.dll",
        "fm.exe",
        "fm_Data/il2cpp_data/Metadata/global-metadata.dat",
        "BepInEx/core/BepInEx.Unity.IL2CPP.dll",
    ):
        file = fm.root / name
        saved = file.read_bytes()
        file.write_bytes(saved + b"change")
        assert app.status().probe == ProbeResult(), name
        file.write_bytes(saved)
    assert app.status().probe == assigned
    stamp.unlink()
    write(path, json.dumps(record | {"interop_stamp": 0}))
    assert app.status().probe.state == "cache"
    write(
        path,
        json.dumps(
            record | {"interop_stamp": 0, "state": "incompatible", "stage": "interop.stale-cache"}
        ),
    )
    assert app.status().probe == ProbeResult("incompatible", "interop.stale-cache")
    write(stamp)
    assert app.status().probe == ProbeResult()
    fm.target.write_bytes(b"replaced")
    assert app.status().probe is None and not app.status().scope


def test_checking_requires_live_matching_game_and_terminal_state_expires(
    scenario, runtime_record, monkeypatch
):
    fm, app, _ = scenario
    path, record, stamp = runtime_record
    write(path, json.dumps(record | {"state": "checking", "stage": "assign.widget"}))
    observed = []

    def live(pid, exe, written):
        observed.append((pid, exe, written))
        return len(observed) == 1

    monkeypatch.setattr("kitshot.platform.portrait_plugin_windows.live_game", live)
    assert app.status().probe == ProbeResult("checking", "assign.widget")
    assert observed == [
        (42, fm.root / "fm.exe", path.stat().st_mtime_ns // 100 + 116444736000000000)
    ]
    assert app.status().probe == ProbeResult()
    write(path, json.dumps(record | {"state": "failed", "stage": "session.interrupted"}))
    assert app.status().probe == ProbeResult("failed", "session.interrupted")
    os.utime(stamp, (123, 123))
    assert app.status().probe == ProbeResult()


@contextmanager
def redirected(path, tmp_path, monkeypatch):
    if os.name == "nt":
        # Windows developer mode or admin privileges are required to create a symlink.
        from types import SimpleNamespace

        lstat = Path.lstat
        with monkeypatch.context() as patch:
            patch.setattr(
                Path,
                "lstat",
                lambda p: SimpleNamespace(st_file_attributes=0x400) if p == path else lstat(p),
            )
            yield path
        return
    real = path.rename(tmp_path / path.name)
    path.symlink_to(real, target_is_directory=real.is_dir())
    try:
        yield real
    finally:
        path.unlink()
        real.rename(path)


def test_redirected_runtime_input_without_public_result_reports_actionable_identity(
    scenario, runtime_record, tmp_path, monkeypatch
):
    fm, app, _ = scenario
    path, _, _ = runtime_record
    path.unlink()
    for name in (
        "GameAssembly.dll",
        "fm.exe",
        "fm_Data/il2cpp_data/Metadata/global-metadata.dat",
        "BepInEx/core/BepInEx.Unity.IL2CPP.dll",
        "BepInEx/interop/assembly-hash.txt",
    ):
        file = fm.root / name
        with redirected(file, tmp_path, monkeypatch):
            assert app.status().probe.state == "identity"
    assert not path.exists()


def test_explicit_recheck_clears_only_matching_checkpoint_then_result(scenario, runtime_record):
    fm, app, state = scenario
    path, _, _ = runtime_record
    lock = write(path.with_suffix(".json.lock"), b"interrupted")
    other = write(path.with_name("other.json"), b"unrelated")
    before = files_under(fm.root)
    scope = app.status().scope
    for game in ("running", "unknown"):
        state["game"] = game
        assert not app.status().can_recheck
        with pytest.raises(PluginError, match="game_running|process_unknown"):
            app.local_action("recheck", scope)
        assert lock.read_bytes() == b"interrupted" and path.exists()
    state["game"] = "closed"
    with pytest.raises(PluginError, match="stale_preview"):
        app.local_action("recheck", "different installation")
    from kitshot.platform.locking import file_lock

    with file_lock(lock), pytest.raises(PluginError):
        app.local_action("recheck", scope)
    assert lock.read_bytes() == b"interrupted" and path.exists()
    app.local_action("recheck", scope)
    assert not path.exists() and lock.read_bytes() == b""
    write(lock, b"private-only")
    app.local_action("recheck", scope)
    assert lock.read_bytes() == b""
    lock.unlink()
    write(path, b"public-only")
    app.local_action("recheck", scope)
    assert not path.exists() and not lock.exists()
    app.local_action("recheck", scope)
    assert other.read_bytes() == b"unrelated" and files_under(fm.root) == before


def test_recheck_rejects_links_before_clearing_either_file(
    scenario, runtime_record, tmp_path, monkeypatch
):
    _, app, _ = scenario
    path, _, _ = runtime_record
    lock = write(path.with_suffix(".json.lock"), b"checkpoint")
    scope = app.status().scope
    for file in (path, lock):
        with redirected(file, tmp_path, monkeypatch) as real:
            with pytest.raises(PluginError, match="unsafe_path"):
                app.local_action("recheck", scope)
            assert real.read_bytes() and lock.read_bytes() == b"checkpoint" and path.exists()
    with redirected(path.parent, tmp_path, monkeypatch):
        assert app.status().probe.state == "storage"
        with pytest.raises(PluginError, match="unsafe_path"):
            app.local_action("recheck", scope)
        assert path.exists() and lock.read_bytes() == b"checkpoint"


def restart(app):
    return PortraitPluginService(
        app.data_dir,
        detector=app.detector,
        load_bundle=app.load_bundle,
        process_state=app.process_state,
        local_app_data=app.local_app_data,
    )


@pytest.fixture
def enrolled(scenario):
    _, app, state = scenario
    plan = app.preview("install")
    app.confirm(plan.id, auto_update=True)
    state["bundle"] = bundle("1.1.0", b"upgrade")
    assert restart(app).status().auto_update
    return plan


@pytest.mark.parametrize(
    "fault",
    [
        "revoked",
        "corrupt",
        "unknown",
        "running",
        "downgrade",
        "same",
        "missing",
        "foreign",
        "bad_bundle",
        "no_bundle",
        "loader",
        "directory",
        "other_edition",
        "shared_data",
    ],
)
def test_automatic_update_revalidates_every_enrollment(
    scenario, enrolled, monkeypatch, tmp_path, fault
):
    fm, app, state = scenario
    if fault == "revoked":
        state["game"] = "running"
        app.local_action("disable", app.status().scope)
        state["game"] = "closed"
        assert not restart(app).status().auto_update
    elif fault == "corrupt":
        write(enrolled.receipt.with_name("automatic.json"), b'{"enabled":true}')
        assert not restart(app).status().auto_update
    elif fault in ("unknown", "running"):
        state["game"] = fault
    elif fault == "downgrade":
        state["bundle"] = bundle("0.9.9")
    elif fault == "same":
        state["bundle"] = bundle("1.0.0", b"different")
    elif fault == "foreign":
        write(fm.target, b"external edit")
    elif fault == "missing":
        fm.target.unlink()
    elif fault == "bad_bundle":
        state["bundle"] = replace(state["bundle"], sha256="a" * 64)
    elif fault == "no_bundle":
        state["bundle"] = None
    elif fault == "loader":
        write(fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll", b"changed")
    elif fault == "directory":
        old = fm.target.parent.rename(tmp_path / "old-directory")
        fm.target.parent.mkdir()
        for entry in old.iterdir():
            entry.rename(fm.target.parent / entry.name)
    elif fault == "other_edition":
        monkeypatch.setenv("KITSHOT_PERSONAL_INSTALLATION", str(tmp_path / "private"))
        assert restart(app).status().actions == ("uninstall",)
    elif fault == "shared_data":
        monkeypatch.setattr(portrait_plugin, "PROJECT_ROOT", tmp_path / "another")
        assert restart(app).status().actions == ("uninstall",)
    before = files_under(fm.root)
    local = files_under(app.data_dir)
    restart(app).reconcile()
    assert files_under(fm.root) == before and files_under(app.data_dir) == local


def test_automatic_update_not_enabled_by_manual_update_or_reinstall(scenario, enrolled):
    fm, app, state = scenario
    confirm(app, "uninstall")
    assert not fm.target.exists()
    restart(app).reconcile()
    assert not fm.target.exists()
    confirm(app, "install")
    state["bundle"] = bundle("1.1.1", b"newer")
    assert not restart(app).status().auto_update
    before = files_under(fm.root)
    restart(app).reconcile()
    assert before == files_under(fm.root)
    confirm(app, "update")
    assert not app.status().auto_update and app.status().plugin == "current"


def test_automatic_update_only_one_commit_across_restarts(scenario, enrolled, monkeypatch):
    fm, app, state = scenario
    committed = []
    rename = MutationFile.rename

    def observe(file, destination):
        rename(file, destination)
        if destination == fm.target:
            committed.append(file.identity)

    monkeypatch.setattr(MutationFile, "rename", observe)
    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(restart(app).reconcile) for _ in range(2)]
        for job in jobs:
            job.result()
    restart(app).reconcile()
    assert len(committed) == 1 and fm.target.read_bytes() == state["bundle"].data
    assert not enrolled.journal.exists()
    assert app.status().plugin == "current" and app.status().auto_update


@pytest.mark.parametrize(
    "failure",
    ["partial", "after_stage", "process", "payload", "loader", "after_displace", "before_receipt"],
)
def test_automatic_update_recovers_copy_failure_and_interruption(
    scenario, enrolled, monkeypatch, failure
):
    fm, app, state = scenario
    before = files_under(fm.root)
    old = enrolled.receipt.read_bytes()
    write_file = MutationFile.write
    rename = MutationFile.rename
    offer = state["bundle"]

    def inject_write(file, data):
        if failure == "partial":
            write_file(file, data[:2])
            raise PermissionError()
        write_file(file, data)
        if failure == "after_stage":
            raise SystemExit
        if failure == "process":
            state["game"] = "unknown"
        if failure == "payload":
            state["bundle"] = None
        if failure == "loader":
            write(fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll", b"changed")

    def inject_rename(file, destination):
        rename(file, destination)
        if (failure == "after_displace" and destination != fm.target) or (
            failure == "before_receipt" and destination == fm.target
        ):
            raise SystemExit

    with monkeypatch.context() as patch:
        patch.setattr(MutationFile, "write", inject_write)
        patch.setattr(MutationFile, "rename", inject_rename)
        if failure in ("after_displace", "before_receipt", "after_stage"):
            with pytest.raises(SystemExit):
                app.reconcile()
        else:
            app.reconcile()
    assert enrolled.receipt.read_bytes() == old
    if failure == "after_displace":
        assert not fm.target.exists()
    if failure == "process":
        pending = files_under(fm.root)
        restart(app).reconcile()
        assert pending == files_under(fm.root)
        state["game"] = "closed"
    if failure == "loader":
        assert (fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll").read_bytes() == b"changed"
        write(
            fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll",
            before["BepInEx/core/BepInEx.Unity.IL2CPP.dll"],
        )
    if enrolled.journal.exists():
        restart(app).reconcile()
    assert not enrolled.journal.exists()
    if failure == "before_receipt":
        before[fm.target.relative_to(fm.root).as_posix()] = offer.data
        assert app.status().installed_version == "1.1.0"
    else:
        assert app.status().installed_version == "1.0.0" and enrolled.receipt.read_bytes() == old
    assert files_under(fm.root) == before


def test_opt_out_interrupts_recovery_until_new_consent(scenario, enrolled, monkeypatch):
    fm, app, _ = scenario
    before = files_under(fm.root)
    rename = MutationFile.rename

    def stop_after_displace(file, destination):
        rename(file, destination)
        raise SystemExit

    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(MutationFile, "rename", stop_after_displace)
        app.reconcile()
    assert not fm.target.exists() and enrolled.journal.exists()
    app.local_action("disable", app.status().scope)
    paused = files_under(fm.root)
    service = restart(app)
    service.reconcile()
    assert files_under(fm.root) == paused and not service.status().auto_update
    service.local_action("enable", service.status().scope)
    service.reconcile()
    assert not enrolled.journal.exists() and files_under(fm.root) == before
    assert service.status().auto_update and service.status().installed_version == "1.0.0"


@pytest.mark.parametrize("failure", ["external", "backup", "stale", "failed", "incompatible"])
def test_verified_rollback_quarantines_only_failed_combination(scenario, runtime_record, failure):
    fm, app, state = scenario
    path, record, stamp = runtime_record
    before = files_under(fm.root)
    app.local_action("enable", app.status().scope)
    state["bundle"] = bundle("1.1.1", b"upgraded")
    restart(app).reconcile()
    assert app.status().installed_version == "1.1.1"
    assert fm.target.read_bytes() == b"upgraded"
    outcome = (
        ("failed", "assign.widget-rejected")
        if failure == "failed"
        else ("incompatible", "interop.signature")
    )
    write(
        path,
        json.dumps(
            record
            | {"dll_sha256": state["bundle"].sha256, "state": outcome[0], "stage": outcome[1]}
        ),
    )
    assert app.status().probe.state == outcome[0]
    if failure == "external":
        write(fm.target, b"external")
    elif failure == "backup":
        (backup,) = app.data_dir.rglob("previous.bin")
        write(backup, b"external")
    elif failure == "stale":
        os.utime(stamp, (100, 100))
    trial = files_under(fm.root)
    restart(app).reconcile()
    if failure in ("external", "backup", "stale"):
        assert files_under(fm.root) == trial
        return
    status = restart(app).status()
    assert status.installed_version == "1.1.0" and status.auto_update
    assert "quarantined" in status.reasons
    assert files_under(fm.root) == before
    restart(app).reconcile()
    assert files_under(fm.root) == before
    if failure == "failed":
        app.local_action("recheck", app.status().scope)
        assert not path.exists()
    else:
        os.utime(stamp, (123, 123))
    restart(app).reconcile()
    assert app.status().installed_version == "1.1.1" and fm.target.read_bytes() == b"upgraded"


@pytest.mark.parametrize(
    ("previous_version", "loader", "build", "restores"),
    [
        ("1.0.0", LOADER_VERSION, "27.2.0+2531741", True),
        ("1.0.0", LOADER_VERSION, "27.2.1+2536568", False),
        ("1.0.0", "6.0.0", "27.2.0+2531741", False),
        ("1.1.0", LOADER_VERSION, "27.2.1+2536568", True),
        ("1.1.0", "6.0.0-be.794+abc", "27.2.1+2536568", False),
        ("1.2.0", "6.0.0-be.794+abc", "27.2.1+2536568", True),
        ("1.2.0", "6.0.0", "27.2.1+2536568", True),
    ],
)
def test_automatic_restore_uses_backup_version_contract(
    scenario, runtime_record, previous_version, loader, build, restores
):
    from kitshot.setup.portrait_plugin_records import RecordPaths, read_consent

    fm, app, state = scenario
    path, record, _ = runtime_record
    previous = state["bundle"]
    if previous_version == "1.0.0":
        fm.set_build("27.2.0+2531741")
        confirm(app, "uninstall")
        previous = state["bundle"] = bundle(previous_version, b"legacy fixture")
        confirm(app, "install")
    elif previous_version == "1.2.0":
        previous = state["bundle"] = bundle(previous_version, b"previous fixture")
        assert app.status().probe.state == "assigned"
        assert confirm(app, "update").probe == ProbeResult()
        record = record | {"dll_sha256": previous.sha256}
        write(path, json.dumps(record))
    fm.set_build(build)
    assert app.status().probe.state == ("legacy" if previous_version == "1.0.0" else "assigned")
    if loader != LOADER_VERSION:
        fm.set_loader(version=loader, data=b"alternate loader")
        assert app.status().probe.state == ("legacy" if previous_version == "1.0.0" else "pending")
    app.local_action("enable", app.status().scope)
    candidate = state["bundle"] = bundle("1.2.1", b"new trial")
    app.reconcile()
    assert fm.target.read_bytes() == candidate.data
    assert app.status().probe == ProbeResult()
    loader_sha = hashlib.sha256(
        (fm.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll").read_bytes()
    ).hexdigest()
    write(
        path,
        json.dumps(
            record
            | {
                "loader_identity": loader,
                "loader_sha256": loader_sha,
                "dll_sha256": candidate.sha256,
                "state": "incompatible",
                "stage": "hook.interop",
            }
        ),
    )
    result = app.status().probe
    assert result.state == "incompatible" and result.combination
    app.reconcile()
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    assert (candidate.sha256, result.combination) in read_consent(paths.consent).quarantine
    assert fm.target.read_bytes() == (previous.data if restores else candidate.data)
    assert app.status().installed_version == (previous.version if restores else candidate.version)
    fm.set_loader(version="6.1.0", data=b"another loader")
    assert app.status().probe.state == (
        "legacy" if restores and previous_version == "1.0.0" else "pending"
    )
    assert "quarantined" not in app.status().reasons
    app.reconcile()
    assert fm.target.read_bytes() == candidate.data
    state["bundle"] = bundle("1.2.2", b"fixed")
    app.reconcile()
    assert fm.target.read_bytes() == state["bundle"].data


def test_automatic_update_never_restores_known_incompatible_dll(scenario, runtime_record):
    fm, app, state = scenario
    path, record, _ = runtime_record
    app.local_action("enable", app.status().scope)
    write(path, json.dumps(record | {"state": "failed", "stage": "assign.widget-rejected"}))
    state["bundle"] = bundle("1.1.1", b"candidate two")
    app.reconcile()
    assert app.status().installed_version == "1.1.1"
    write(
        path,
        json.dumps(
            record
            | {
                "dll_sha256": state["bundle"].sha256,
                "state": "incompatible",
                "stage": "interop.signature",
            }
        ),
    )
    restart(app).reconcile()
    assert app.status().installed_version == "1.1.1" and app.status().probe.state == "incompatible"
    assert "quarantined" in app.status().reasons
    assert fm.target.read_bytes() == b"candidate two"
    state["bundle"] = bundle("1.1.2", b"fixed")
    restart(app).reconcile()
    assert app.status().installed_version == "1.1.2"


def test_recheck_cannot_race_an_update_or_release_other_quarantines(scenario, runtime_record):
    from kitshot.platform.locking import file_lock
    from kitshot.setup.portrait_plugin_records import RecordPaths, read_consent, write_record

    fm, app, _ = scenario
    path, record, _ = runtime_record
    app.local_action("enable", app.status().scope)
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    consent = read_consent(paths.consent)
    other = ("0" * 64, "1" * 64)
    this = (record["dll_sha256"], app.status().probe.combination)
    write_record(paths.consent, replace(consent, quarantine=(other, this)))
    with file_lock(paths.lock), pytest.raises(PluginError, match="locked"):
        app.local_action("recheck", app.status().scope)
    assert path.exists()
    app.local_action("recheck", app.status().scope)
    assert not path.exists() and read_consent(paths.consent).quarantine == (other,)


def test_automatic_recovery_never_replaces_external_change_after_interruption(
    scenario, enrolled, monkeypatch
):
    fm, app, _ = scenario
    rename = MutationFile.rename

    def interrupt(file, destination):
        rename(file, destination)
        raise SystemExit

    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(MutationFile, "rename", interrupt)
        app.reconcile()
    write(fm.target, b"user replacement")
    before = files_under(fm.root)
    restart(app).reconcile()
    assert files_under(fm.root) == before and enrolled.journal.exists()
    assert app.status().plugin == "conflict"


def test_manual_update_retires_unreadable_automatic_policy(scenario, runtime_record):
    from kitshot.setup.portrait_plugin_records import RecordPaths

    fm, app, state = scenario
    app.local_action("enable", app.status().scope)
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    paths.consent.write_text("invalid policy")
    state["bundle"] = bundle("1.1.1", b"new DLL")
    assert "local_state_unavailable" in app.status().reasons
    confirm(app, "update")
    assert not paths.consent.exists() and not paths.journal.exists()
    state["bundle"] = bundle("1.1.2", b"newer DLL")
    app = restart(app)
    app.reconcile()
    assert not app.status().auto_update
    assert fm.target.read_bytes() == b"new DLL"


@pytest.mark.parametrize("interrupt", ["none", "journal", "policy", "target", "receipt"])
def test_manual_update_after_quarantine_supersedes_automatic_trial(
    scenario, runtime_record, monkeypatch, interrupt
):
    from kitshot.setup.portrait_plugin_records import RecordPaths, read_consent, read_journal

    fm, app, state = scenario
    path, record, _ = runtime_record
    app.local_action("enable", app.status().scope)
    state["bundle"] = bundle("1.1.1", b"new DLL")
    app.reconcile()
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    trial = read_consent(paths.consent)
    backup = paths.backup.read_bytes()
    write(
        path,
        json.dumps(
            record
            | {
                "dll_sha256": state["bundle"].sha256,
                "state": "incompatible",
                "stage": "interop.signature",
            }
        ),
    )
    app.reconcile()
    assert app.status().installed_version == "1.1.0" and "quarantined" in app.status().reasons
    retired = read_consent(paths.consent)
    assert retired.trial is None and not paths.backup.exists()
    # Simulate a crash after a committed restore but before policy retirement.
    portrait_plugin.write_record(paths.consent, replace(trial, quarantine=retired.quarantine))
    paths.backup.write_bytes(backup)
    assert read_consent(paths.consent).trial.version == "1.1.1" and paths.backup.exists()
    manual = app.preview("update")
    write_original = portrait_plugin.write_record
    rename_original = MutationFile.rename

    def write_then_exit(file, value):
        write_original(file, value)
        if (interrupt, file) in (
            ("journal", paths.journal),
            ("policy", paths.consent),
            ("receipt", paths.receipt),
        ):
            raise SystemExit

    def rename_then_exit(file, destination):
        rename_original(file, destination)
        if interrupt == "target" and destination == fm.target:
            raise SystemExit

    if interrupt == "none":
        app.confirm(manual.id)
    else:
        with monkeypatch.context() as patch, pytest.raises(SystemExit):
            patch.setattr(portrait_plugin, "write_record", write_then_exit)
            patch.setattr(MutationFile, "rename", rename_then_exit)
            app.confirm(manual.id)
        assert not read_journal(paths.journal, fm.root, app.detector.inspect().root_id).automatic
        before = files_under(fm.root)
        app = restart(app)
        app.reconcile()
        assert files_under(fm.root) == before and app.status().plugin == "interrupted"
        confirm(app, "update")
    consent = read_consent(paths.consent)
    assert consent.enabled and consent.trial is None and consent.previous is None
    assert not paths.backup.exists() and not paths.journal.exists()
    before = files_under(fm.root)
    local = files_under(app.data_dir)
    for _ in range(2):
        app = restart(app)
        app.reconcile()
        assert app.status().installed_version == "1.1.1"
        assert app.status().probe.state == "incompatible"
        assert fm.target.read_bytes() == b"new DLL"
        assert files_under(fm.root) == before and files_under(app.data_dir) == local


def test_confirming_an_interrupted_automatic_update_takes_over_recovery(
    scenario, enrolled, monkeypatch
):
    from kitshot.setup.portrait_plugin_records import read_consent

    fm, app, _ = scenario

    def abort(*args):
        raise SystemExit

    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(app, "_place", abort)
        app.reconcile()
    assert json.loads(enrolled.journal.read_bytes())["automatic"]
    plan = app.preview("update")
    with monkeypatch.context() as patch, pytest.raises(SystemExit):
        patch.setattr(app, "_place", abort)
        app.confirm(plan.id)
    assert json.loads(enrolled.journal.read_bytes())["automatic"] == ""
    assert read_consent(enrolled.receipt.with_name("automatic.json")).trial is None
    before = files_under(fm.root)
    restart(app).reconcile()
    assert files_under(fm.root) == before and enrolled.journal.exists()
    assert confirm(app, "update").installed_version == "1.1.0"


@pytest.mark.parametrize("recheck", [False, True])
def test_session_interrupted_blocks_only_same_combination_without_rollback(
    scenario, runtime_record, recheck
):
    from kitshot.setup.portrait_plugin_records import RecordPaths, read_consent

    fm, app, state = scenario
    path, record, _ = runtime_record
    app.local_action("enable", app.status().scope)
    state["bundle"] = bundle("1.1.1", b"trial")
    app.reconcile()
    write(
        path,
        json.dumps(
            record
            | {
                "dll_sha256": state["bundle"].sha256,
                "state": "failed",
                "stage": "session.interrupted",
            }
        ),
    )
    before = files_under(fm.root)
    local = files_under(app.data_dir)
    app = restart(app)
    app.reconcile()
    assert app.status().probe.stage == "session.interrupted"
    assert files_under(fm.root) == before and files_under(app.data_dir) == local
    interrupted = (state["bundle"].sha256, app.status().probe.combination)
    # Changing the label while keeping the same DLL cannot bypass the checkpoint.
    state["bundle"] = bundle("1.1.2", b"trial")
    app.reconcile()
    assert files_under(fm.root) == before and files_under(app.data_dir) == local
    if recheck:
        app.local_action("recheck", app.status().scope)
        assert not path.exists()
    state["bundle"] = bundle("1.1.2", b"newer")
    restart(app).reconcile()
    assert fm.target.read_bytes() == b"newer"
    assert app.status().installed_version == "1.1.2"
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    assert (interrupted in read_consent(paths.consent).quarantine) == (not recheck)
    if not recheck:
        # The new plugin supersedes the checkpoint. Its own failure still cannot
        # trigger a restore of the interrupted version on this configuration.
        write(
            path,
            json.dumps(
                record
                | {
                    "dll_sha256": state["bundle"].sha256,
                    "state": "incompatible",
                    "stage": "interop.signature",
                }
            ),
        )
        updated = files_under(fm.root)
        for _ in range(2):
            restart(app).reconcile()
            assert "quarantined" in app.status().reasons
            assert files_under(fm.root) == updated


def test_missing_mutation_lock_recreated_only_for_safe_reconcile(scenario, enrolled):
    fm, app, state = scenario
    enrolled.lock.unlink()
    before = files_under(fm.root)
    state["game"] = "unknown"
    app.reconcile()
    assert not enrolled.lock.exists() and files_under(fm.root) == before
    state["game"] = "closed"
    app.reconcile()
    assert enrolled.lock.is_file() and fm.target.read_bytes() == b"upgrade"


def test_watcher_survives_unexpected_process_error(scenario, enrolled, monkeypatch):
    import threading

    fm, app, _ = scenario
    observed = threading.Event()
    done = threading.Event()

    def check():
        if not observed.is_set():
            observed.set()
            raise LookupError("temporary process enumeration failure")
        return "closed"

    reconcile = app.reconcile

    def run():
        reconcile()
        done.set()

    monkeypatch.setattr(app, "process_state", check)
    monkeypatch.setattr(app, "reconcile", run)
    try:
        app.start(interval=0.01)
        assert observed.wait(5) and done.wait(5)
    finally:
        app.stop()
    assert not app._thread.is_alive() and fm.target.read_bytes() == b"upgrade"


@pytest.mark.parametrize("opt_in", [False, True])
@pytest.mark.parametrize("change", ["standard", "personal", "edition"])
def test_relocated_installation_can_remove_only_verified_dll(
    scenario, monkeypatch, tmp_path, opt_in, change
):
    from kitshot.setup.portrait_plugin_records import read_consent, write_record

    fm, app, state = scenario
    if change == "personal":
        monkeypatch.setenv("KITSHOT_PERSONAL_INSTALLATION", str(tmp_path / "private"))
        app = restart(app)
    before = files_under(fm.root)
    install = app.preview("install")
    app.confirm(install.id, auto_update=opt_in)
    if opt_in:
        policy = install.receipt.with_name("automatic.json")
        consent = read_consent(policy)
        write_record(policy, replace(consent, quarantine=(("e" * 64, "f" * 64),)))
    state["bundle"] = bundle("1.1.0", b"upgrade")
    if change == "standard":
        monkeypatch.setattr(portrait_plugin, "PROJECT_ROOT", tmp_path / "renamed")
    else:
        monkeypatch.setenv("KITSHOT_PERSONAL_INSTALLATION", str(tmp_path / "renamed"))
    if change != "edition":
        app.data_dir = app.data_dir.rename(tmp_path / "relocated-data")
    moved = restart(app)
    assert moved.owner != app.owner
    old_files = files_under(fm.root)
    moved.reconcile()
    status = moved.status()
    assert "other_installation" in status.reasons
    assert status.actions == ("uninstall",) and not status.auto_update
    assert not status.scope and not status.can_recheck
    with pytest.raises(PluginError, match="ineligible"):
        moved.preview("update")
    preview = moved.preview("uninstall")
    assert preview.other_installation and preview.current_sha256 == install.offered_sha256
    assert files_under(fm.root) == old_files
    policy = preview.receipt.with_name("automatic.json")
    if opt_in:
        assert read_consent(policy).owner == app.owner and read_consent(policy).quarantine
    moved.confirm(preview.id)
    assert files_under(fm.root) == before and not preview.receipt.exists()
    assert not policy.exists()
    assert not confirm(moved, "install").auto_update
    assert not policy.exists()


def test_relocated_installation_refuses_external_replacement_at_confirmation(
    scenario, enrolled, monkeypatch, tmp_path
):
    fm, app, _ = scenario
    monkeypatch.setattr(portrait_plugin, "PROJECT_ROOT", tmp_path / "renamed")
    moved = restart(app)
    plan = moved.preview("uninstall")
    write(fm.target, b"replacement")
    with pytest.raises(PluginError, match="stale_preview"):
        moved.confirm(plan.id)
    assert moved.status().plugin == "conflict" and not moved.status().actions
    assert fm.target.read_bytes() == b"replacement" and enrolled.receipt.exists()


@pytest.mark.parametrize("failure", ["partial", "displaced", "placed", "receipt", "reinstall"])
def test_automatic_restore_recovers_interruption_and_keeps_quarantine(
    scenario, runtime_record, monkeypatch, failure
):
    from kitshot.setup.portrait_plugin_records import RecordPaths

    fm, app, state = scenario
    path, record, _ = runtime_record
    previous = state["bundle"]
    original = files_under(fm.root)
    app.local_action("enable", app.status().scope)
    state["bundle"] = bundle("1.1.1", b"upgraded")
    app.reconcile()
    write(
        path,
        json.dumps(
            record
            | {
                "dll_sha256": state["bundle"].sha256,
                "state": "incompatible",
                "stage": "interop.signature",
            }
        ),
    )
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    rename = MutationFile.rename
    write_file = MutationFile.write
    write_record = portrait_plugin.write_record

    def inject_write(file, data):
        if failure == "partial":
            write_file(file, data[:2])
            raise SystemExit
        write_file(file, data)

    def inject_rename(file, destination):
        rename(file, destination)
        if (failure == "displaced" and destination != fm.target) or (
            failure == "placed" and destination == fm.target
        ):
            raise SystemExit

    def inject_record(file, value):
        write_record(file, value)
        if failure == "receipt" and file == paths.receipt:
            raise SystemExit

    if failure == "reinstall":
        app.reconcile()
        confirm(app, "uninstall")
        candidate = state["bundle"]
        state["bundle"] = previous
        assert not confirm(app, "install").auto_update
        app.local_action("enable", app.status().scope)
        state["bundle"] = candidate
    else:
        with monkeypatch.context() as patch, pytest.raises(SystemExit):
            patch.setattr(MutationFile, "write", inject_write)
            patch.setattr(MutationFile, "rename", inject_rename)
            patch.setattr(portrait_plugin, "write_record", inject_record)
            app.reconcile()
        assert paths.journal.exists()
        state["game"] = "running"
        pending = files_under(fm.root)
        restart(app).reconcile()
        assert files_under(fm.root) == pending
        state["game"] = "closed"
        restart(app).reconcile()
        assert not paths.journal.exists()
    restart(app).reconcile()
    assert app.status().installed_version == previous.version
    assert app.status().auto_update and "quarantined" in app.status().reasons
    assert files_under(fm.root) == original
    restart(app).reconcile()
    assert files_under(fm.root) == original


@pytest.mark.parametrize(
    "event",
    [
        "assigned",
        "assigned_before_receipt",
        "assigned_then_reset",
        "changed_backup",
        "patch",
        "interop",
        "revoke",
        "revoke_before_receipt",
        "unbound_policy",
    ],
)
def test_automatic_trial_expiry_quarantines_later_failure_without_downgrade(
    scenario, runtime_record, event, monkeypatch
):
    from kitshot.platform.portrait_plugin_evidence import current_combination
    from kitshot.setup.portrait_plugin_records import RecordPaths, read_consent

    fm, app, state = scenario
    path, record, stamp = runtime_record
    paths = RecordPaths.for_root(app.data_dir, fm.root)
    app.local_action("enable", app.status().scope)
    candidate = state["bundle"] = bundle("1.1.1", b"new candidate")
    proposed = current_combination(app.detector.inspect(), candidate.sha256)
    assert proposed
    if event.endswith("_before_receipt"):
        rename = MutationFile.rename

        def interrupt(file, destination):
            rename(file, destination)
            if destination == fm.target:
                raise SystemExit

        with monkeypatch.context() as patch, pytest.raises(SystemExit):
            patch.setattr(MutationFile, "rename", interrupt)
            app.reconcile()
        assert paths.journal.exists()
    else:
        app.reconcile()
    assert fm.target.read_bytes() == candidate.data
    trial = read_consent(paths.consent)
    assert trial.trial_combination == proposed and trial.trial.version == candidate.version
    assert trial.previous.version == "1.1.0" and paths.backup.exists()
    identity = fm.target.stat().st_ino
    result = record | {"dll_sha256": candidate.sha256}
    if event == "patch":
        assembly = fm.root / "GameAssembly.dll"
        data = assembly.read_bytes() + b"patched"
        write(assembly, data)
        result["game_assembly_sha256"] = hashlib.sha256(data).hexdigest()
    elif event == "interop":
        os.utime(stamp, (100, 100))
        result["interop_stamp"] = stamp.stat().st_mtime_ns // 100 + 116444736000000000
    elif event.startswith("revoke"):
        app.local_action("disable", app.status().scope)
        assert not read_consent(paths.consent).trial_combination
        app = restart(app)
        app.local_action("enable", app.status().scope)
        assert not read_consent(paths.consent).trial_combination
    elif event == "unbound_policy":
        policy = json.loads(paths.consent.read_bytes())
        del policy["trial_combination"]
        write(paths.consent, json.dumps(policy))
    else:
        if event == "changed_backup":
            write(paths.backup, b"external")
        write(path, json.dumps(result))
        app = restart(app)
        if event == "assigned_then_reset":
            app.local_action("recheck", app.status().scope)
            assert not path.exists()
        else:
            app.reconcile()
            assert app.status().probe.state == "assigned"
        assert not read_consent(paths.consent).trial and not paths.journal.exists()
    write(path, json.dumps(result | {"state": "failed", "stage": "assign.widget-rejected"}))
    before = files_under(fm.root)
    if event == "revoke_before_receipt":
        # Re-enrollment may finish the existing transaction and remove its
        # verified displaced sibling. It cannot authorize a second swap.
        (parked,) = fm.target.parent.glob(".Kitshot.ManagerPortrait.*.old.tmp")
        assert before.pop(parked.relative_to(fm.root).as_posix()) == b"candidate"
    for _ in range(2):
        app = restart(app)
        app.reconcile()
        status = app.status()
        consent = read_consent(paths.consent)
        assert status.installed_version == candidate.version and status.auto_update
        assert "quarantined" in status.reasons
        assert (candidate.sha256, status.probe.combination) in consent.quarantine
        assert not consent.trial_combination and not consent.trial and not consent.previous
        assert not paths.journal.exists()
        if event == "changed_backup":
            assert paths.backup.read_bytes() == b"external"
        else:
            assert not paths.backup.exists()
        assert fm.target.stat().st_ino == identity and files_under(fm.root) == before


def test_automatic_restore_rechecks_configuration_during_staging(
    scenario, runtime_record, monkeypatch
):
    fm, app, state = scenario
    path, record, stamp = runtime_record
    app.local_action("enable", app.status().scope)
    state["bundle"] = bundle("1.1.1", b"new candidate")
    app.reconcile()
    write(
        path,
        json.dumps(
            record
            | {
                "dll_sha256": state["bundle"].sha256,
                "state": "incompatible",
                "stage": "interop.signature",
            }
        ),
    )
    before = files_under(fm.root)
    identity = fm.target.stat().st_ino
    write_file = MutationFile.write

    def change_stamp(file, data):
        write_file(file, data)
        os.utime(stamp, (100, 100))

    monkeypatch.setattr(MutationFile, "write", change_stamp)
    app.reconcile()
    restart(app).reconcile()
    assert app.status().installed_version == "1.1.1"
    assert fm.target.stat().st_ino == identity and files_under(fm.root) == before
