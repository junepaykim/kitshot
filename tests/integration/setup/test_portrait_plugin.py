import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from support.portrait_plugin import FmFixture, bundle, files_under, write

from kitshot.platform.portrait_plugin_files import MutationFile
from kitshot.setup import portrait_plugin
from kitshot.setup.portrait_plugin import PluginError, PortraitPluginService


@pytest.fixture
def scenario(tmp_path):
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
