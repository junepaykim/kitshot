"""Synthetic pins exercise setup without downloading or importing model libraries."""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from textwrap import dedent

import pytest
from support.hub import put

from kitshot.core.settings_values import StyleSettings
from kitshot.setup import cleanup, model_catalog, model_download, models

COMMIT = "a" * 40


@pytest.fixture
def compact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache = models.HubCache(tmp_path / "hub")
    payloads = {}
    for model, components in model_catalog.COMPACT_COMPONENTS.items():
        repo = f"fixture/{model}"
        pins: list[models.ModelFile] = []

        def pin(
            name: str, data: bytes, repo: str = repo, pins: list[models.ModelFile] = pins
        ) -> models.ModelFile:
            f = models.ModelFile(repo, name, len(data), COMMIT, hashlib.sha256(data).hexdigest())
            pins.append(f)
            payloads[f] = data
            return f

        for component in components:
            codec, dtype, source_dtype, count = {
                "transformer": ("nf4", "torch.bfloat16", "torch.float32", 238),
                "text_encoder": ("int8", "torch.bfloat16", "torch.bfloat16", 252),
                "unet": ("int8", "torch.float16", "torch.float16", 700),
            }[component]
            weight = pin(f"{component}/weights.safetensors", b"synthetic weights")
            pin(f"{component}/config.json", b"{}")
            pin(
                f"{component}/manifest.json",
                json.dumps(
                    {
                        "format_version": 1,
                        "source_repo": models.files_for(model)[0].repo,
                        "source_revision": model_catalog.COMPACT_SOURCE_REVISIONS[model],
                        "component": component,
                        "codec": codec,
                        "dtype": dtype,
                        "source_dtype": source_dtype,
                        "layer_count": count,
                        "layers": {
                            f"layer.{i}": {"in_features": 64, "out_features": 1, "bias": False}
                            for i in range(count)
                        },
                        "tensors": {"fixture": {"dtype": "torch.int8", "shape": [1], "bytes": 1}},
                        "parameters": (
                            {
                                "group_size": 64,
                                "packing": "low-nibble-first",
                                "codebook": list(range(16)),
                            }
                            if codec == "nf4"
                            else {"axis": 0, "maximum": 127, "minimum_scale": 1e-8}
                        ),
                        "file": {
                            "name": "weights.safetensors",
                            "bytes": weight.size,
                            "sha256": weight.sha256,
                        },
                    }
                ).encode(),
            )
        monkeypatch.setitem(model_catalog.COMPACT_PINS, model, tuple(pins))
        monkeypatch.setitem(models.REPOS, repo, "Synthetic compact fixture")

    def fetch(f: models.ModelFile) -> None:
        if f in payloads:
            path = cache.pinned_path(f)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payloads[f])
        else:
            put(cache.root, f)

    return cache, fetch, payloads


@pytest.mark.parametrize("model", ["animagine", "zimage_turbo"])
def test_compact_selection_ready_corrupt_and_legacy(compact, model: str) -> None:
    cache, fetch, _ = compact
    fresh = models.status(model, cache)
    pins = model_catalog.COMPACT_PINS[model]
    assert fresh.files == model_catalog.compact_files(model)
    assert fresh.missing == fresh.files
    replaced = set(models.files_for(model)) - set(fresh.files)
    assert replaced
    assert {f.filename.split("/")[0] for f in replaced} == set(
        model_catalog.COMPACT_COMPONENTS[model]
    )
    with pytest.raises(ValueError, match="incomplete"):
        models.compact_components(model, cache)
    for f in fresh.files:
        fetch(f)
    assert models.status(model, cache).ready
    folders = models.compact_components(model, cache)
    assert set(folders) == set(model_catalog.COMPACT_COMPONENTS[model])
    assert all((folder / "weights.safetensors").is_file() for folder in folders.values())
    weight = pins[0]
    cache.pinned_path(weight).write_bytes(b"x" * weight.size)
    assert models.status(model, cache).missing == (weight,)
    with pytest.raises(ValueError, match="invalid"):
        models.compact_components(model, cache)
    for f in models.files_for(model):
        fetch(f)
    assert models.status(model, cache).files == models.files_for(model)
    assert models.status(model, cache).ready
    assert models.compact_components(model, cache) == {}
    assert cache.pinned_path(weight).exists()


def test_mixed_plan_counts_shared_files_and_rejects_stale_consent(compact, monkeypatch) -> None:
    cache, fetch, _ = compact
    style = StyleSettings("animagine", staff_model="zimage_turbo", journalist_model="realvis")
    for f in models.files_for("realvis"):
        fetch(f)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    plan = models.resolve_download_plan(style, cache)
    assert len(plan.snapshot.files) == len(set(plan.snapshot.files))
    assert not set(model_catalog.TAGGER_FILES) & set(plan.snapshot.missing)
    assert not set(model_catalog.IP_ADAPTER_FILES) & set(plan.snapshot.missing)
    keys = style.active_models()
    assert model_download.approved_files(keys, cache) == plan.snapshot.files
    consent = model_download.manifest_id(
        cache.root, plan.snapshot.missing, required=plan.snapshot.files
    )
    fetch(plan.snapshot.missing[0])
    with pytest.raises(model_download.DownloadPlanChanged):
        models.validate_download_plan(style, plan.token, cache)
    attempted = []
    assert (
        model_download.run_child(
            io.StringIO(),
            files=model_download.approved_files(keys, cache),
            cache=cache,
            fetch=attempted.append,
            approved_manifest=consent,
        )
        == 1
    )
    assert attempted == []


def test_pinned_manifest_rejects_unsupported_format_even_with_matching_digest(compact, monkeypatch):
    cache, fetch, payloads = compact
    model = "animagine"
    pins = model_catalog.COMPACT_PINS[model]
    manifest = next(f for f in pins if f.filename.endswith("manifest.json"))
    raw = json.loads(payloads[manifest])
    raw["format_version"] = 99
    data = json.dumps(raw).encode()
    bad = replace(manifest, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    monkeypatch.setitem(
        model_catalog.COMPACT_PINS, model, tuple(bad if f == manifest else f for f in pins)
    )
    payloads[bad] = data
    for f in model_catalog.compact_files(model):
        fetch(f)
    assert models.status(model, cache).missing == (bad,)


def test_cleanup_protects_both_variants_and_shared_dependencies(compact):
    cache, fetch, _ = compact
    style = StyleSettings("animagine", staff_model="realvis")
    for f in model_catalog.variant_files("animagine"):
        fetch(f)
    compact_repo = model_catalog.COMPACT_PINS["animagine"][0].repo
    used = cleanup.used_repos(style)
    assert {compact_repo, models.ANIMAGINE, models.IP_ADAPTER, models.TAGGER} <= used
    assert all(item.in_use for item in cleanup.stored_models(cache, style))
    cleanup.remove_model(cache, compact_repo)
    assert models.status("animagine", cache).ready
    assert cache.repo_dir(models.TAGGER).exists()
    assert cache.repo_dir(models.ANIMAGINE).exists()


def test_pins_ignore_main_and_reuse_unchanged_digests(compact, monkeypatch):
    cache, fetch, payloads = compact
    model = "zimage_turbo"
    weight = model_catalog.COMPACT_PINS[model][0]
    for f in model_catalog.compact_files(model):
        if f != weight:
            fetch(f)
    stale = cache.pinned_path(replace(weight, revision="b" * 40))
    stale.parent.mkdir(parents=True, exist_ok=True)
    stale.write_bytes(payloads[weight])
    assert models.status(model, cache).missing == (weight,)
    put(cache.root, weight, payloads[weight])
    assert models.status(model, cache).missing == (weight,)
    fetch(weight)
    original = models.hashlib.file_digest
    hashed = []

    def count(stream, algorithm):
        hashed.append(stream.name)
        return original(stream, algorithm)

    models._file_digest.cache_clear()
    monkeypatch.setattr(models.hashlib, "file_digest", count)
    assert models.status(model, cache).ready
    assert len(hashed) == len(model_catalog.COMPACT_PINS[model])
    assert models.status(model, cache).ready
    assert len(hashed) == len(model_catalog.COMPACT_PINS[model])
    cache.pinned_path(weight).write_bytes(b"x" * weight.size)
    assert models.status(model, cache).missing == (weight,)
    assert len(hashed) == len(model_catalog.COMPACT_PINS[model]) + 1


def test_compact_restart_uses_custom_folder(compact, monkeypatch):
    cache, fetch, _ = compact
    model = "animagine"
    for f in model_catalog.compact_files(model):
        fetch(f)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root.parent / "another-cache"))
    assert not models.status(model).ready
    assert models.status(model, model_cache_dir=cache.root.parent).ready
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    assert models.ready_now(model)
    assert models.compact_components(model) == models.compact_components(model, cache)


def test_incomplete_catalog_never_offers_partial_variant(compact, monkeypatch):
    cache, _, _ = compact
    model = "zimage_turbo"
    monkeypatch.setitem(model_catalog.COMPACT_PINS, model, model_catalog.COMPACT_PINS[model][:-1])
    with pytest.raises(ValueError, match="Invalid compact catalog"):
        models.status(model, cache)
    with pytest.raises(models.CacheInspectionError, match="Invalid compact catalog"):
        models.ready_now(model, model_cache_dir=cache.root.parent)


def test_compact_transfer_requires_full_plan_and_space_then_retries(compact, monkeypatch):
    cache, fetch, _ = compact
    model = "animagine"
    snapshot = models.status(model, cache)
    attempted = []
    consent = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)

    def run(token):
        return model_download.run_child(
            io.StringIO(),
            files=snapshot.files,
            cache=cache,
            fetch=attempted.append,
            approved_manifest=token,
        )

    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    assert run(None) == 1
    assert (
        model_download.run_child(
            io.StringIO(), files=models.files_for(model), cache=cache, fetch=attempted.append
        )
        == 1
    )
    assert run(model_download.manifest_id(cache.root, snapshot.missing)) == 1
    monkeypatch.setattr(models, "free_space", lambda _: 0)
    assert run(consent) == 1
    assert attempted == []

    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(model_download, "CACHE_RECHECK_DELAYS", ())
    first = snapshot.missing[0]

    def interrupted(f):
        attempted.append(f)
        if f != first or attempted.count(first) > 1:
            fetch(f)

    assert (
        model_download.run_child(
            io.StringIO(),
            files=snapshot.files,
            cache=cache,
            fetch=interrupted,
            approved_manifest=consent,
        )
        == 0
    )
    assert attempted.count(first) == 2
    assert models.status(model, cache).ready


@pytest.mark.parametrize("configured", [False, True])
def test_cancel_approved_compact_transfer(compact, monkeypatch, tmp_path, configured):
    cache, fetch, payloads = compact
    model = "zimage_turbo"
    style = StyleSettings(model)
    pins = model_catalog.COMPACT_PINS[model]
    complete, weight = [f for f in pins if f.filename.endswith("weights.safetensors")]
    later = next(f for f in pins if f.filename == "text_encoder/config.json")
    for f in model_catalog.compact_files(model):
        if f not in (complete, weight, later):
            fetch(f)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    plan = models.resolve_download_plan(style, cache)
    assert plan.snapshot.missing == (complete, weight, later)
    assert models.validate_download_plan(style, plan.token, cache) == plan
    snapshot = plan.snapshot if configured else plan.snapshot.by_model[0]
    manifest = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)
    assert manifest != model_download.manifest_id(cache.root, snapshot.missing)

    child = tmp_path / "compact_child.py"
    child.write_text(
        dedent(f"""
            import json, os, sys, time
            from pathlib import Path

            assert sys.argv[1:] == ['--approved-manifest', {manifest!r}, '--model', {model!r}]
            assert os.environ['HF_HUB_CACHE'] == {str(cache.root)!r}

            def send(**message):
                print(json.dumps(message), flush=True)

            send(type='plan', files=3, bytes={snapshot.missing_bytes})
            send(type='file', index=1, name={complete.label!r}, size={complete.size})
            Path({str(cache.pinned_path(complete))!r}).write_bytes({payloads[complete]!r})
            send(type='progress', done={complete.size})
            send(type='file', index=2, name={weight.label!r}, size={weight.size})
            Path({str(cache.pinned_path(weight))!r}).write_bytes({payloads[weight][:-1]!r})
            send(type='progress', done={complete.size + weight.size - 1})
            time.sleep(60)
            raise AssertionError('the parent did not cancel the transfer')
            """),
        encoding="utf-8",
    )
    ready = threading.Event()
    done = threading.Event()
    download = model_download.ModelDownload(
        [sys.executable, str(child)], cache_dir=lambda: cache.root.parent, on_done=done.set
    )
    receive = download.receive

    def receive_progress(message):
        receive(message)
        if message.get("done") == complete.size + weight.size - 1:
            ready.set()

    monkeypatch.setattr(download, "receive", receive_progress)
    assert download.start_approved(snapshot)
    try:
        assert ready.wait(5), download.status()
        assert download.status().running
        assert download.status().current == weight.label
        assert cache.pinned_path(weight).stat().st_size == weight.size - 1
    finally:
        download.stop()
        download.join(5)

    assert done.is_set()
    result = download.status()
    assert not result.running and not result.finished
    assert result.error and result.error.startswith("the download stopped (exit code ")
    assert cache.pinned_path(weight).stat().st_size < weight.size

    original = models.hashlib.file_digest
    hashed = []

    def count(stream, algorithm):
        hashed.append(stream.name)
        return original(stream, algorithm)

    models._file_digest.cache_clear()
    monkeypatch.setattr(models.hashlib, "file_digest", count)
    assert not cache.has(weight)
    after = models.status(model, cache)
    assert not after.ready
    assert after.files == snapshot.files
    assert after.missing == (weight, later)
    with pytest.raises(ValueError, match="incomplete or invalid"):
        models.compact_components(model, cache)
    with pytest.raises(model_download.DownloadPlanChanged, match="cache changed"):
        models.validate_download_plan(style, plan.token, cache)
    assert str(cache.pinned_path(complete)) in hashed
    assert str(cache.pinned_path(weight)) not in hashed
