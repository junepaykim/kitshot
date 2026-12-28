"""CLI selection and license consent with synthetic pinned artifacts only."""

from __future__ import annotations

import argparse
import hashlib
import io
from pathlib import Path

import pytest
from support.config import write_config
from support.hub import put

from kitshot.cli import cmd_models
from kitshot.core.settings_values import StyleSettings
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_override
from kitshot.setup import model_catalog, model_download, models


@pytest.fixture
def compact_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    for model, components in model_catalog.COMPACT_COMPONENTS.items():
        repo = f"synthetic/{model}"
        files = tuple(
            models.ModelFile(
                repo, f"{part}/{name}", 17, "a" * 40, hashlib.sha256(b"fixture").hexdigest()
            )
            for part in components
            for name in ("config.json", "manifest.json", "weights.safetensors")
        )
        monkeypatch.setitem(model_catalog.COMPACT_PINS, model, files)
        monkeypatch.setitem(models.REPOS, repo, "Synthetic model")
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)


def test_cli_mixed_variants_consent_and_frozen_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact_catalog: None
) -> None:
    config = write_config(tmp_path, style=True)
    with db.connect(load_settings(defaults_path=config).paths.db_path) as conn:
        set_override(conn, "style.model", "animagine", config)
        set_override(conn, "style.staff_model", "zimage_turbo", config)
    cache = models.HubCache(tmp_path / "hub")
    for f in models.files_for("animagine"):
        put(cache.root, f)
    style = StyleSettings("animagine", staff_model="zimage_turbo")
    snapshot = models.status_for_style(style, cache)
    assert snapshot.by_model[0].ready
    assert snapshot.by_model[1].files == model_catalog.compact_files("zimage_turbo")
    args = argparse.Namespace(
        model=None, config=config, child=False, download=True, yes=True, language="ko"
    )
    captured = []

    def transfer(controller, plan, out):
        captured.append(plan)
        return models.DownloadStatus(finished=True)

    monkeypatch.setattr(models, "wait_and_print", transfer)
    out = io.StringIO()
    assert cmd_models(args, out, cache=cache) == 3
    assert "Apache-2.0" in out.getvalue() and "--accept-model-terms" in out.getvalue()
    assert not captured
    args.accept_model_terms = True
    assert cmd_models(args, out, cache=cache) == 0
    [plan] = captured
    assert plan.snapshot == snapshot
    assert model_download.approved_files(snapshot.active_models, cache) == snapshot.files
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    manifest = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)

    def child(out, *, files, approved_manifest):
        assert files == snapshot.files and approved_manifest == manifest
        return 0

    monkeypatch.setattr(models, "run_child", child)
    child_args = argparse.Namespace(
        child=True,
        model=None,
        child_models=list(snapshot.active_models),
        approved_manifest=manifest,
    )
    assert cmd_models(child_args, io.StringIO()) == 0
    assert models.gigabytes(snapshot.missing_bytes) in out.getvalue()
    assert all(f not in snapshot.missing for f in models.files_for("animagine"))


def test_cli_legacy_cache_reused_without_compact_consent(
    tmp_path: Path, compact_catalog: None
) -> None:
    config = write_config(tmp_path, style=True)
    cache = models.HubCache(tmp_path / "hub")
    for f in models.files_for("animagine"):
        put(cache.root, f)
    out = io.StringIO()
    args = argparse.Namespace(
        model="animagine", config=config, child=False, download=True, yes=True
    )
    assert cmd_models(args, out, cache=cache) == 0
    assert "existing upstream files" in out.getvalue()
    assert "nothing to download" in out.getvalue()
    assert "--accept-model-terms" not in out.getvalue()


def test_cli_consent_invalidated_if_variant_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact_catalog: None
) -> None:
    config = write_config(tmp_path, style=True)
    cache = models.HubCache(tmp_path / "hub")
    args = argparse.Namespace(
        model="animagine", config=config, child=False, download=True, yes=False
    )

    def confirm(question: str) -> str:
        assert "accept" in question
        for f in models.files_for("animagine"):
            put(cache.root, f)
        return "y"

    def unexpected(*args, **kwargs):
        pytest.fail("A changed catalog requires fresh consent")

    monkeypatch.setattr(models, "wait_and_print", unexpected)
    out = io.StringIO()
    assert cmd_models(args, out, cache=cache, ask=confirm, interactive=lambda: True) == 3
    assert "files or cache changed" in out.getvalue()
    assert models.status("animagine", cache).ready


@pytest.mark.parametrize("model", ["animagine", "zimage_turbo"])
def test_cli_discloses_compact_terms_before_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact_catalog: None, model: str
) -> None:
    config = write_config(tmp_path, style=True)
    cache = models.HubCache(tmp_path / "hub")
    args = argparse.Namespace(model=model, config=config, child=False, download=True, yes=False)
    out = io.StringIO()
    url = f"https://huggingface.co/synthetic/{model}/blob/{'a' * 40}"

    def confirm(question: str) -> str:
        shown = out.getvalue()
        assert f"{url}/LICENSE" in shown
        if model == "animagine":
            for notice in (
                "CreativeML Open RAIL++-M",
                "Attachment A",
                "junpyungk converted 700 UNet transformer-block Linear weights",
                "Downstream users must be notified",
                "enforceable distribution and use terms",
                f"{url}/TERMS.md",
            ):
                assert notice in shown
        else:
            assert "Apache-2.0" in shown
        assert "accept" in question
        return "y"

    def transfer(controller, plan, output):
        assert isinstance(plan, models.DownloadPlan)
        assert plan.snapshot.files == model_catalog.compact_files(model)
        return models.DownloadStatus(finished=True)

    monkeypatch.setattr(models, "wait_and_print", transfer)
    assert cmd_models(args, out, cache=cache, ask=confirm, interactive=lambda: True) == 0


@pytest.mark.parametrize("drift", ["roles", "destination", "files", "none"])
def test_cli_legacy_plan_rechecks_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    from kitshot.setup.folder_setup import write_local_path

    config = write_config(tmp_path, style=True)
    cache = models.HubCache(tmp_path / "hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    path = load_settings(defaults_path=config).paths.db_path
    with db.connect(path) as conn:
        set_override(conn, "style.model", "realvis", config)
    args = argparse.Namespace(model=None, config=config, child=False, download=True, yes=False)
    style = StyleSettings("realvis")
    shown = models.resolve_download_plan(style, cache)
    captured = []

    def confirm(question: str) -> str:
        assert str(cache.root) in question
        if drift == "roles":
            with db.connect(path) as conn:
                set_override(conn, "style.staff_model", "animagine", config)
        elif drift == "destination":
            write_local_path(
                config.with_name("local.toml"), "model_cache_dir", str(tmp_path / "other")
            )
        elif drift == "files":
            put(cache.root, shown.snapshot.files[0])
        return "y"

    def transfer(controller, plan, output):
        captured.append(plan)
        return models.DownloadStatus(finished=True)

    monkeypatch.setattr(models, "wait_and_print", transfer)
    out = io.StringIO()
    code = cmd_models(args, out, ask=confirm, interactive=lambda: True)
    if drift == "none":
        assert code == 0 and captured == [shown]
    else:
        assert code == 3 and not captured
        assert "changed" in out.getvalue()


def test_cli_refuses_legacy_to_compact_cache_drift(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, compact_catalog: None
) -> None:
    config = write_config(tmp_path, style=True)
    cache = models.HubCache(tmp_path / "hub")
    legacy = models.files_for("animagine")
    for f in legacy:
        if f.repo != models.TAGGER:
            put(cache.root, f)
    assert models.status("animagine", cache).files == legacy
    args = argparse.Namespace(
        model="animagine", config=config, child=False, download=True, yes=False
    )

    def confirm(question: str) -> str:
        assert "accept" not in question
        f = next(f for f in legacy if f.filename.startswith("unet/"))
        (cache.snapshot(f.repo) / f.filename).unlink()
        return "y"

    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("stale approval"))
    out = io.StringIO()
    assert cmd_models(args, out, cache=cache, ask=confirm, interactive=lambda: True) == 3
    assert "changed" in out.getvalue()
    assert models.status("animagine", cache).files == model_catalog.compact_files("animagine")
