"""The model files and their download (Phase 10b; one list per image model, Phase 15e): no
network, no Hugging Face cache of the PC's.

The cache is a temporary folder laid out as huggingface_hub lays it out; the download process is
either `run_child` with a fake fetch, or a small script standing in for it.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import textwrap
import threading
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from support.hub import COMMIT, put, run_with_fresh_hub
from support.paths import ROOT

from kitshot.cli import cmd_models, main
from kitshot.core.settings_values import IMAGE_MODELS, MODEL_CHOICES, StyleSettings
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_override
from kitshot.setup import model_catalog, model_download, models
from kitshot.setup.model_catalog import (
    ModelFile,
    files_for,
    gigabytes,
    missing,
    total_size,
)
from kitshot.setup.model_download import ModelDownload, child_env, run_child
from kitshot.setup.models import HubCache, status

SMALL = (
    ModelFile("org/one", "config.json", 10),
    ModelFile("org/one", "unet/weights.safetensors", 1000),
    ModelFile("org/two", "model.safetensors", 500),
)


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> str:
    """A made-up model "small" whose files are SMALL."""
    monkeypatch.setitem(model_catalog.MODELS, "small", SMALL)
    return "small"


# --- the list ---------------------------------------------------------------------------------


SDXL_PARTS = {
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder_2/config.json",
    "tokenizer/merges.txt",
    "tokenizer/special_tokens_map.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer_2/merges.txt",
    "tokenizer_2/special_tokens_map.json",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "unet/config.json",
    "vae/config.json",
}
SDXL_WEIGHTS = (
    "text_encoder/model{}.safetensors",
    "text_encoder_2/model{}.safetensors",
    "unet/diffusion_pytorch_model{}.safetensors",
    "vae/diffusion_pytorch_model{}.safetensors",
)
IP_ADAPTER = {
    "sdxl_models/ip-adapter-plus-face_sdxl_vit-h.safetensors",
    "models/image_encoder/config.json",
    "models/image_encoder/model.safetensors",
}
TAGGER = {"config.json", "model.safetensors", "selected_tags.csv"}
COMPACT_REPOS = {
    "animagine": "junpyungk/Animagine-XL-4.0-INT8",
    "zimage_turbo": "junpyungk/Z-Image-Turbo-NF4-INT8",
}


@pytest.fixture
def upstream_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the original download plan and its single main-reference scan."""
    monkeypatch.setattr(model_catalog, "COMPACT_PINS", {})


def test_each_model_downloads_the_files_it_loads() -> None:
    # A missing tokenizer or encoder config can leave a completed download unusable offline.
    # Checked against a cache holding only these files: scripts/spikes/model_file_lists.py.
    expected = {
        "animagine": {
            "cagliostrolab/animagine-xl-4.0": SDXL_PARTS | {w.format("") for w in SDXL_WEIGHTS},
            "h94/IP-Adapter": IP_ADAPTER,
            "SmilingWolf/wd-eva02-large-tagger-v3": TAGGER,
        },
        "realvis": {  # the fp16 files, the VAE's included
            "SG161222/RealVisXL_V5.0": SDXL_PARTS | {w.format(".fp16") for w in SDXL_WEIGHTS},
            "h94/IP-Adapter": IP_ADAPTER,
            "SmilingWolf/wd-eva02-large-tagger-v3": TAGGER,
        },
        "zimage_turbo": {  # all from its own repository; no reference picture, no IP-Adapter
            "Tongyi-MAI/Z-Image-Turbo": {
                "model_index.json",
                "scheduler/scheduler_config.json",
                "text_encoder/config.json",
                *(f"text_encoder/model-0000{i}-of-00003.safetensors" for i in (1, 2, 3)),
                "text_encoder/model.safetensors.index.json",
                "tokenizer/merges.txt",
                "tokenizer/tokenizer.json",
                "tokenizer/tokenizer_config.json",
                "tokenizer/vocab.json",
                "transformer/config.json",
                *(
                    f"transformer/diffusion_pytorch_model-0000{i}-of-00003.safetensors"
                    for i in (1, 2, 3)
                ),
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            },
            "SmilingWolf/wd-eva02-large-tagger-v3": TAGGER,
        },
    }
    assert list(model_catalog.MODELS) == list(MODEL_CHOICES) and set(model_catalog.MODELS) == set(
        expected
    )
    for model, repos in expected.items():
        files = files_for(model)
        assert [f.label for f in files] == list(dict.fromkeys(f.label for f in files))
        assert {f.label for f in files} == {
            f"{repo}/{filename}" for repo, filenames in repos.items() for filename in filenames
        }, model
        assert list(dict.fromkeys(f.repo for f in files)) == list(repos)  # the model first
    image_repos = {repo for repos in expected.values() for repo in repos}
    assert model_catalog.CUTOUT_FILE.repo not in image_repos
    assert set(model_catalog.REPOS) == image_repos | {model_catalog.CUTOUT_FILE.repo} | set(
        COMPACT_REPOS.values()
    )
    with pytest.raises(ValueError, match="no image model"):
        files_for("flux")


def test_every_model_the_settings_offer_has_a_list() -> None:
    assert set(MODEL_CHOICES) <= set(model_catalog.MODELS)
    assert model_catalog.DEFAULT_MODEL == load_settings().style.model == "realvis"


def test_the_files_are_those_the_code_loads() -> None:
    from kitshot.render import renderer, tagger, zimage

    image_repo = {
        "animagine": renderer.ANIMAGINE.repo,
        "realvis": renderer.REALVIS.repo,
        "zimage_turbo": zimage.ZIMAGE_REPO,
    }
    for model, repo in image_repo.items():
        names = {f.label for f in files_for(model)}
        assert files_for(model)[0].repo == repo
        assert f"{tagger.TAGGER_REPO}/selected_tags.csv" in names
        adapter = f"{renderer.IPA_REPO}/{renderer.IPA_SUBFOLDER}/{renderer.IPA_WEIGHT}"
        encoder = f"{renderer.IPA_REPO}/{renderer.IPA_ENCODER}/model.safetensors"
        takes_reference = IMAGE_MODELS[model].reference
        assert (adapter in names) is takes_reference and (encoder in names) is takes_reference
    # What the settings say of a model is what its renderer does (Phase 15g).
    assert zimage.ZImageRenderer.reference_adapter is IMAGE_MODELS["zimage_turbo"].reference
    assert zimage.ZImageRenderer.negative_prompt is IMAGE_MODELS["zimage_turbo"].negative
    assert not hasattr(renderer.SdxlRenderer, "reference_adapter")  # SDXL takes a reference
    assert renderer.REALVIS.variant == "fp16"
    weights = [
        f.filename for f in model_catalog.REALVIS_FILES if f.filename.endswith(".safetensors")
    ]
    assert len(weights) == 4 and all(name.endswith(".fp16.safetensors") for name in weights)


def test_the_downloads_sizes() -> None:
    sizes = {model: gigabytes(total_size(files_for(model))) for model in model_catalog.MODELS}
    assert sizes == {"animagine": "11.6 GB", "realvis": "11.6 GB", "zimage_turbo": "34.1 GB"}
    # The README states the default model's download.
    assert sizes["animagine"] in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        total_size(model_catalog.ZIMAGE_TURBO_FILES) == 32_848_305_294
    )  # "about 33 GB" (decisions)
    assert gigabytes(640_000_000) == "640 MB"


@pytest.mark.parametrize(
    ("style", "active", "n_files", "n_bytes"),
    [
        (StyleSettings("realvis"), ("realvis",), 24, 11_578_381_504),
        (
            StyleSettings("realvis", staff_model="animagine"),
            ("realvis", "animagine"),
            42,
            18_519_569_555,
        ),
        (
            StyleSettings("realvis", staff_model="animagine", journalist_model="zimage_turbo"),
            ("realvis", "animagine", "zimage_turbo"),
            60,
            51_367_874_849,
        ),
    ],
)
def test_configured_manifest_counts_shared_files_once(
    tmp_path: Path,
    upstream_catalog: None,
    style: StyleSettings,
    active: tuple[str, ...],
    n_files: int,
    n_bytes: int,
) -> None:
    snapshot = models.status_for_style(style, HubCache(tmp_path))
    assert snapshot.active_models == snapshot.missing_models == active
    assert snapshot.files == snapshot.missing == model_catalog.files_for_models(active)
    union = {f for key in active for f in files_for(key)}
    assert set(snapshot.files) == union
    assert len({(f.repo, f.revision, f.filename) for f in snapshot.files}) == n_files
    assert (
        len(snapshot.files) == n_files and snapshot.total_bytes == snapshot.missing_bytes == n_bytes
    )
    assert model_catalog.CUTOUT_FILE not in snapshot.files and not snapshot.ready
    assert snapshot.files[: len(files_for(active[0]))] == files_for(active[0])
    assert snapshot.missing_repos() == list(dict.fromkeys(f.repo for f in snapshot.missing))


def test_published_compact_catalog_and_legacy_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    compact = {}
    for key, size in (("animagine", 9_397_680_846), ("zimage_turbo", 9_332_452_659)):
        pins = model_catalog.COMPACT_PINS[key]
        repo = COMPACT_REPOS[key]
        assert {f.repo for f in pins} == {repo}
        assert repo in model_catalog.REPOS
        components = {"unet"} if key == "animagine" else {"transformer", "text_encoder"}
        assert {f.filename for f in pins} == {
            f"{component}/{name}"
            for component in components
            for name in ("config.json", "manifest.json", "weights.safetensors")
        }
        assert len(pins) == 3 * len(components)
        assert len({f.revision for f in pins}) == 1
        assert all(f.revision != "main" and f.sha256 and f.size > 0 for f in pins)
        retained = tuple(
            f
            for f in files_for(key)
            if f.repo != files_for(key)[0].repo or f.filename.split("/")[0] not in components
        )
        compact[key] = (*pins, *retained)
        fresh = status(key, cache)
        assert fresh.files == fresh.missing == compact[key]
        assert fresh.total_bytes == fresh.missing_bytes == size
        assert fresh.missing_repos() == list(dict.fromkeys(f.repo for f in compact[key]))

    style = StyleSettings("animagine", staff_model="zimage_turbo", journalist_model="animagine")
    both = models.status_for_style(style, cache)
    assert both.active_models == both.missing_models == ("animagine", "zimage_turbo")
    expected = compact["animagine"] + tuple(
        f for f in compact["zimage_turbo"] if f not in compact["animagine"]
    )
    assert both.files == both.missing == expected
    assert both.total_bytes == both.missing_bytes == 17_469_028_399
    enough = 17_469_028_399 + models.SPACE_MARGIN
    monkeypatch.setattr(models, "free_space", lambda _: enough)
    assert models.status_for_style(style, cache).enough_space
    monkeypatch.setattr(models, "free_space", lambda _: enough - 1)
    assert not models.status_for_style(style, cache).enough_space
    for f in model_catalog.TAGGER_FILES:
        assert both.files.count(f) == 1
    assert model_catalog.CUTOUT_FILE not in both.files

    for f in files_for("animagine"):
        put(cache.root, f)
    mixed = models.status_for_style(style, cache)
    assert mixed.by_model[0].ready and mixed.by_model[0].files == files_for("animagine")
    assert mixed.by_model[1].files == compact["zimage_turbo"]
    assert mixed.missing == tuple(
        f for f in compact["zimage_turbo"] if f not in files_for("animagine")
    )
    assert mixed.missing_bytes == 8_071_347_553
    for f in files_for("zimage_turbo"):
        put(cache.root, f)
    legacy = models.status_for_style(style, cache)
    assert legacy.ready and legacy.missing == ()
    assert legacy.files == model_catalog.files_for_models(style.active_models())
    assert legacy.total_bytes == 44_426_489_971


@pytest.mark.parametrize("changed", [{"size": 12}, {"sha256": "x"}])
def test_duplicate_descriptors_must_agree_on_size_and_digest(
    monkeypatch: pytest.MonkeyPatch, changed: dict[str, int | str], small: str
) -> None:
    copy = replace(SMALL[0], **changed)
    monkeypatch.setitem(model_catalog.MODELS, "conflicting", (copy,))
    with pytest.raises(ValueError, match="conflicting descriptors for org/one/config.json"):
        model_catalog.files_for_models((small, "conflicting"))


def test_manifest_keeps_identical_filenames_at_distinct_revisions(tmp_path: Path) -> None:
    main = SMALL[0]
    pinned = replace(main, revision="frozen-commit")
    cache = HubCache(tmp_path)
    assert model_catalog.unique_files((main, pinned, main)) == (main, pinned)
    put(tmp_path, main)
    assert cache.missing_files((main, pinned)) == [pinned]
    path = cache.pinned_path(pinned)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x")
    assert cache.has(pinned) and not cache.missing_files((main, pinned))


def test_cache_never_treats_an_unpinned_digest_as_a_main_file(tmp_path: Path) -> None:
    cache = HubCache(tmp_path)
    put(cache.root, SMALL[0])
    invalid = replace(SMALL[0], sha256="digest-requires-a-pinned-revision")
    with pytest.raises(ValueError, match="no pinned revision"):
        cache.has(invalid)
    with pytest.raises(ValueError, match="no pinned revision"):
        cache.missing_files((invalid,))


# --- the cache --------------------------------------------------------------------------------


def test_missing_is_pure() -> None:
    have = {SMALL[0]}
    assert missing(SMALL, lambda f: f in have) == [SMALL[1], SMALL[2]]


def test_the_cache_folder_follows_huggingface_hubs_rules_without_it(tmp_path: Path) -> None:
    """An install without the GPU group (CI's) has no huggingface_hub: the folder is worked out
    by its documented rules, and the model status still answers."""
    home = Path("~").expanduser()
    assert models.hub_cache_root({}) == home / ".cache" / "huggingface" / "hub"
    assert models.hub_cache_root({"XDG_CACHE_HOME": str(tmp_path)}) == (
        tmp_path / "huggingface" / "hub"
    )
    assert models.hub_cache_root({"HF_HOME": str(tmp_path / "hf")}) == tmp_path / "hf" / "hub"
    assert models.hub_cache_root(
        {"HF_HOME": str(tmp_path / "hf"), "HF_HUB_CACHE": str(tmp_path / "c")}
    ) == (tmp_path / "c")
    assert models.hub_cache_root({"HUGGINGFACE_HUB_CACHE": str(tmp_path / "old")}) == (
        tmp_path / "old"
    )


@pytest.mark.parametrize(
    ("variable", "suffix"),
    [
        ("HF_HUB_CACHE", ""),
        ("HUGGINGFACE_HUB_CACHE", ""),
        ("HF_HOME", "hub"),
        ("XDG_CACHE_HOME", "huggingface/hub"),
    ],
)
def test_cache_folder_expands_process_environment_variables(
    variable: str, suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.setenv(key, "")
    monkeypatch.setenv("KITSHOT_TEST_HUB_FOLDER", "expanded")
    value = "~/$KITSHOT_TEST_HUB_FOLDER"
    monkeypatch.setenv(variable, value)
    assert models.hub_cache_root() == Path.home() / "expanded" / suffix
    assert (
        models.hub_cache_root({variable: value})
        == Path.home() / "$KITSHOT_TEST_HUB_FOLDER" / suffix
    )


def test_cache_default_expands_the_resolved_hub_home(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_CACHE", raising=False)
    monkeypatch.setenv("KITSHOT_TEST_BASE", "~/hf")
    monkeypatch.setenv("HF_HOME", "$KITSHOT_TEST_BASE")
    assert models.hub_cache_root() == Path.home() / "hf" / "hub"

    monkeypatch.setenv("HF_HUB_CACHE", "$KITSHOT_TEST_BASE")
    assert models.hub_cache_root() == Path("~/hf")


def test_model_cache_checks_do_not_import_huggingface_hub(tmp_path: Path) -> None:
    run_with_fresh_hub(
        tmp_path,
        """
        import os
        import sys
        from pathlib import Path
        from kitshot.setup import models

        assert models.hub_cache_root() == Path(os.environ["HF_HUB_CACHE"])
        assert "huggingface_hub" not in sys.modules
        assert not models.status("animagine").ready
        assert "huggingface_hub" not in sys.modules
        assert not models.ready_now("animagine")
        assert "huggingface_hub" not in sys.modules
        """,
    )


def test_model_readiness_check_before_gpu_setup_preserves_offline_mode(tmp_path: Path) -> None:
    pytest.importorskip("huggingface_hub")
    run_with_fresh_hub(
        tmp_path,
        """
        from kitshot.setup import models

        assert not models.ready_now("animagine")
        from kitshot.render.gpu import prepare_environment
        prepare_environment()

        from huggingface_hub import constants
        assert constants.HF_HUB_OFFLINE is True
        assert constants.HF_HUB_DISABLE_TELEMETRY is True
        """,
    )


def test_without_huggingface_hub_the_status_still_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # import fails, as without it
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty-cache"))
    assert models.hub_cache_root() == tmp_path / "empty-cache"
    assert not models.status("animagine").ready


def test_with_huggingface_hub_the_folder_is_its_own(monkeypatch: pytest.MonkeyPatch) -> None:
    constants = pytest.importorskip("huggingface_hub.constants")
    assert models.hub_cache_root() == Path(constants.HF_HUB_CACHE)


def test_the_cache_finds_files_through_refs_main(tmp_path: Path) -> None:
    cache = HubCache(tmp_path)
    assert not cache.has(SMALL[0])  # no repository at all
    put(tmp_path, SMALL[0])
    assert cache.has(SMALL[0]) and not cache.has(SMALL[1])
    # A snapshot of another commit does not count: the models load refs/main.
    other = tmp_path / "models--org--one" / "snapshots" / "other" / SMALL[1].filename
    other.parent.mkdir(parents=True)
    other.write_bytes(b"x")
    assert not cache.has(SMALL[1])


def test_a_broken_link_into_blobs_is_missing(tmp_path: Path) -> None:
    put(tmp_path, SMALL[0])
    link = tmp_path / "models--org--one" / "snapshots" / COMMIT / SMALL[1].filename
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(tmp_path / "models--org--one" / "blobs" / "gone")
    except OSError as exc:
        if getattr(exc, "winerror", None) == 1314:
            pytest.skip("Windows does not grant this process symlink creation privileges")
        raise
    assert not HubCache(tmp_path).has(SMALL[1])


def test_partial_bytes_count_unfinished_downloads(tmp_path: Path) -> None:
    blobs = tmp_path / "models--org--one" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc.incomplete").write_bytes(b"x" * 300)
    (blobs / "abc.1234abcd.incomplete").write_bytes(b"x" * 20)
    (blobs / "done").write_bytes(b"x" * 999)
    assert HubCache(tmp_path).partial_bytes("org/one") == 320
    assert HubCache(tmp_path).partial_bytes("org/none") == 0


def test_status_says_what_is_missing_and_the_space(tmp_path: Path, small: str) -> None:
    put(tmp_path, SMALL[0])
    s = status(small, HubCache(tmp_path))
    assert not s.ready and s.missing == (SMALL[1], SMALL[2])
    assert (s.model, s.files) == ("small", SMALL)
    assert s.missing_bytes == 1500 and s.total_bytes == 1510
    assert s.missing_repos() == ["org/one", "org/two"]
    assert s.free_bytes is not None and s.enough_space
    assert s.describe().startswith("small: 2 of 3 files missing (0 MB)")
    for f in SMALL[1:]:
        put(tmp_path, f)
    assert status(small, HubCache(tmp_path)).ready
    assert status(small, HubCache(tmp_path)).describe() == f"small: all 3 files are in {tmp_path}"


def test_only_the_selected_models_files_are_asked_for(tmp_path: Path) -> None:
    """Phase 15e: the IP-Adapter and the tagger are shared; another model's files are never
    missing, and never offered."""
    for f in files_for("animagine"):
        put(tmp_path, f)
    cache = HubCache(tmp_path)
    assert status("animagine", cache).ready
    realvis = status("realvis", cache)
    assert realvis.missing == model_catalog.REALVIS_FILES
    assert realvis.missing_repos() == [model_catalog.REALVIS]
    assert gigabytes(realvis.missing_bytes) == "6.9 GB"
    zimage = status("zimage_turbo", cache)
    assert zimage.missing == tuple(
        f for f in model_catalog.compact_files("zimage_turbo") if f.repo != model_catalog.TAGGER
    )
    assert zimage.missing_bytes == 8_071_347_553
    assert zimage.missing_repos() == [COMPACT_REPOS["zimage_turbo"], model_catalog.ZIMAGE_TURBO]
    with pytest.raises(ValueError):
        status("flux", cache)


def test_role_status_reuses_one_cache_scan_and_combined_space_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, upstream_catalog: None
) -> None:
    chosen = tmp_path / "chosen cache"
    cache = HubCache(chosen / "hub")
    elsewhere = tmp_path / "default"
    monkeypatch.setenv("HF_HUB_CACHE", str(elsewhere))
    selected = StyleSettings("realvis", staff_model="animagine", journalist_model="zimage_turbo")
    for f in files_for("realvis"):
        put(cache.root, f)

    enough = 39_789_493_345 + models.SPACE_MARGIN
    space = Mock(side_effect=[enough, enough - 1, None, 0])
    snapshots = Mock(wraps=HubCache.snapshot)
    monkeypatch.setattr(models, "free_space", space)
    monkeypatch.setattr(HubCache, "snapshot", lambda cache, repo: snapshots(cache, repo))

    first = models.status_for_style(selected, model_cache_dir=chosen)
    assert first.cache == cache.root
    assert first.missing_models == ("animagine", "zimage_turbo")
    assert first.missing_repos() == [models.ANIMAGINE, models.ZIMAGE_TURBO]
    assert first.missing == model_catalog.ANIMAGINE_FILES + model_catalog.ZIMAGE_TURBO_FILES
    assert len(first.missing) == 36 and first.missing_bytes == 39_789_493_345
    assert first.enough_space and first.free_bytes == enough
    assert [(s.model, s.ready) for s in first.by_model] == [
        ("realvis", True),
        ("animagine", False),
        ("zimage_turbo", False),
    ]
    space.assert_called_once_with(cache.root)
    assert len(snapshots.call_args_list) == 5
    assert {call.args[1] for call in snapshots.call_args_list} == {
        models.REALVIS,
        models.IP_ADAPTER,
        models.TAGGER,
        models.ANIMAGINE,
        models.ZIMAGE_TURBO,
    }
    assert not models.status_for_style(selected, cache).enough_space
    unknown = models.status_for_style(selected, cache)
    assert unknown.free_bytes is None and unknown.enough_space
    for f in first.missing:
        put(cache.root, f)
    complete = models.status_for_style(selected, cache)
    assert complete.ready and complete.missing_models == () and complete.missing_bytes == 0
    assert not cache.has(models.CUTOUT_FILE)


def test_missing_shared_files_mark_all_dependent_models(tmp_path: Path) -> None:
    style = StyleSettings("realvis", staff_model="zimage_turbo", journalist_model="animagine")
    cache = HubCache(tmp_path)
    adapter = model_catalog.IP_ADAPTER_FILES[0]
    tagger = model_catalog.TAGGER_FILES[0]
    for f in model_catalog.files_for_models(style.active_models()):
        if f not in (adapter, tagger):
            put(cache.root, f)
    both = models.status_for_style(style, cache)
    assert both.missing == (adapter, tagger)
    assert both.missing_models == ("realvis", "zimage_turbo", "animagine")
    assert {s.model: s.missing for s in both.by_model} == {
        "realvis": (adapter, tagger),
        "zimage_turbo": (tagger,),
        "animagine": (adapter, tagger),
    }
    put(cache.root, tagger)
    only_adapter = models.status_for_style(style, cache)
    assert only_adapter.missing == (adapter,)
    assert only_adapter.missing_models == ("realvis", "animagine")


def test_role_status_accepts_a_per_key_provider(tmp_path: Path) -> None:
    style = StyleSettings("realvis", staff_model="animagine", journalist_model="animagine")
    first = models.ModelsStatus("realvis", tmp_path, SMALL[:2], (), None)
    second = models.ModelsStatus("animagine", tmp_path, (SMALL[0], SMALL[2]), (SMALL[0],), 100)
    provider = Mock(side_effect=[first, second])
    result = models.status_for_style(style, status_provider=provider)
    assert [call.args for call in provider.call_args_list] == [("realvis",), ("animagine",)]
    assert result.by_model == (replace(first, missing=(SMALL[0],)), second)
    assert result.files == SMALL and result.missing == (SMALL[0],) and result.free_bytes == 100
    with pytest.raises(ValueError, match="different cache folders"):
        models.status_for_style(
            style,
            status_provider=Mock(
                side_effect=[
                    first,
                    replace(second, cache=tmp_path / "different"),
                ]
            ),
        )


def test_download_confirmation_tracks_raw_roles_manifest_and_destination(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    style = StyleSettings("realvis", journalist_model="animagine")
    monkeypatch.setattr(models, "free_space", lambda _: None)
    shown = models.status_for_style(style, cache)
    token = models.download_token(style, shown)
    assert len(token) == 64
    assert token == models.download_token(style, models.status_for_style(style, cache))
    assert token == models.download_token(style, replace(shown, free_bytes=99))
    for new_style in (
        replace(style, staff_model="realvis"),  # same → an explicit pin
        replace(style, staff_model="animagine", journalist_model="realvis"),  # swap
    ):
        now = models.status_for_style(new_style, cache)
        assert now == shown  # identical active order, descriptors and destination
        assert models.download_token(new_style, now) != token
    assert models.download_token(style, replace(shown, cache=tmp_path / "new")) != token
    first, *rest = shown.missing
    for changes in (
        {"size": first.size + 1},
        {"sha256": "new"},
        {"revision": "other"},
        {"repo": "new/repo"},
        {"filename": "other"},
    ):
        altered = replace(shown, missing=(replace(first, **changes), *rest))
        assert models.download_token(style, altered) != token
    put(cache.root, first)
    assert models.download_token(style, models.status_for_style(style, cache)) != token


def test_proposed_style_plan_uses_only_its_role_models_and_selected_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    chosen = tmp_path / "chosen"
    cache = HubCache(chosen / "hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "default"))
    proposed = StyleSettings("zimage_turbo")
    fresh = models.resolve_download_plan(proposed, model_cache_dir=chosen)
    assert fresh.snapshot.cache == cache.root
    assert fresh.snapshot.active_models == ("zimage_turbo",)
    assert fresh.snapshot.missing_bytes == 9_332_452_659
    for f in files_for("realvis"):
        put(cache.root, f)
    upgrade = models.resolve_download_plan(proposed, model_cache_dir=chosen)
    assert upgrade.snapshot.missing == tuple(
        f for f in model_catalog.compact_files("zimage_turbo") if f.repo != model_catalog.TAGGER
    )
    assert upgrade.snapshot.missing_bytes == 8_071_347_553
    mixed = models.resolve_download_plan(replace(proposed, staff_model="realvis"), cache)
    assert mixed.snapshot.active_models == ("zimage_turbo", "realvis")
    assert mixed.snapshot.missing == upgrade.snapshot.missing
    assert mixed.snapshot.files == model_catalog.unique_files(
        (*model_catalog.compact_files("zimage_turbo"), *files_for("realvis"))
    )
    assert mixed.snapshot.files.count(model_catalog.TAGGER_FILES[0]) == 1
    for role in ("model", "staff_model", "journalist_model"):
        with pytest.raises(ValueError, match="valid portrait model choices"):
            models.resolve_download_plan(replace(proposed, **{role: models.CUTOUT_MODEL}), cache)


@pytest.mark.parametrize("drift", ["roles", "cache", "missing", "catalog", "space"])
def test_proposed_style_plan_revalidates_current_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(tmp_path / "approved")
    style = StyleSettings("zimage_turbo")
    cached = files_for(style.model)[0]
    put(cache.root, cached)
    plan = models.resolve_download_plan(style, cache)
    assert models.validate_download_plan(style, plan.token, cache) == plan
    if drift == "roles":
        style = replace(style, staff_model=style.model)
    elif drift == "cache":
        cache = HubCache(tmp_path / "different")
        put(cache.root, cached)
    elif drift == "missing":
        put(cache.root, next(f for f in plan.snapshot.missing if f.revision == "main"))
    elif drift == "catalog":
        monkeypatch.setitem(
            model_catalog.MODELS,
            style.model,
            (replace(cached, size=cached.size + 1), *files_for(style.model)[1:]),
        )
    else:
        monkeypatch.setattr(models, "free_space", lambda _: 0)
    with pytest.raises(
        model_download.DownloadPlanChanged,
        match="not enough free space" if drift == "space" else "changed",
    ):
        models.validate_download_plan(style, plan.token, cache)


def test_proposed_style_plan_ready_without_extra_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 0)
    cache = HubCache(tmp_path)
    style = StyleSettings("zimage_turbo")
    for f in files_for(style.model):
        put(cache.root, f)
    plan = models.resolve_download_plan(style, cache)
    assert plan.snapshot.ready and plan.snapshot.missing_bytes == 0
    assert models.validate_download_plan(style, plan.token, cache) == plan


def test_proposed_plan_child_rechecks_even_cached_catalog_descriptors(tmp_path: Path) -> None:
    cache = HubCache(tmp_path)
    put(cache.root, SMALL[0])
    approved = model_download.manifest_id(cache.root, SMALL[1:], required=SMALL)
    changed = (replace(SMALL[0], size=11), *SMALL[1:])
    fetch = Mock()
    out = io.StringIO()
    assert run_child(out, files=changed, cache=cache, fetch=fetch, approved_manifest=approved) == 1
    fetch.assert_not_called()
    assert messages(out)[0]["type"] == "error"


def test_ready_now_asks_about_the_model_it_is_given(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)  # the cache from HF_HUB_CACHE
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    for f in files_for("realvis"):
        put(tmp_path, f)
    assert models.ready_now("realvis")
    assert not models.ready_now("animagine") and not models.ready_now("zimage_turbo")
    with pytest.raises(models.CacheInspectionError, match="no image model called"):
        models.ready_now("flux")


def test_status_reads_each_repository_reference_once_per_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    snapshot = Mock(wraps=cache.snapshot)
    monkeypatch.setattr(cache, "snapshot", snapshot)
    files = (SMALL[1], SMALL[2], SMALL[0])  # interleave the two repositories
    monkeypatch.setitem(model_catalog.MODELS, "mixed", files)

    assert status("mixed", cache).missing == files
    assert sorted(c.args[0] for c in snapshot.call_args_list) == ["org/one", "org/two"]

    snapshot.reset_mock()
    for f in files:
        put(tmp_path, f)
    assert status("mixed", cache).ready
    assert sorted(c.args[0] for c in snapshot.call_args_list) == ["org/one", "org/two"]


def test_status_rechecks_files_reference_changes_and_disk_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small: str
) -> None:
    cache = HubCache(tmp_path)
    for f in SMALL:
        put(tmp_path, f)
    monkeypatch.setattr(models, "free_space", Mock(side_effect=[3000, 2000, 1000]))
    first = status(small, cache)
    assert first.ready and first.free_bytes == 3000

    repo = cache.repo_dir("org/one")
    (repo / "snapshots" / COMMIT / SMALL[0].filename).unlink()
    second = status(small, cache)
    assert second.missing == (SMALL[0],) and second.free_bytes == 2000

    other = repo / "snapshots" / "other"
    other.mkdir()
    (other / SMALL[0].filename).write_bytes(b"x")
    (repo / "refs" / "main").write_text("other", encoding="utf-8")
    third = status(small, cache)
    assert third.missing == (SMALL[1],) and third.free_bytes == 1000


def test_free_space_is_asked_where_the_cache_will_be(tmp_path: Path) -> None:
    assert models.free_space(tmp_path / "not" / "yet") is not None


def test_free_space_budget_includes_the_whole_interrupted_file(
    tmp_path: Path, small: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    put(tmp_path, SMALL[0])
    put(tmp_path, SMALL[2])
    blobs = tmp_path / "models--org--one" / "blobs"
    blobs.mkdir()
    (blobs / "etag.12345678.incomplete").write_bytes(b"x" * 800)
    # The pinned Hub client opens a new temp file on retry, even for the same ETag.
    monkeypatch.setattr(models, "free_space", lambda _path: models.SPACE_MARGIN + 200)
    s = status(small, HubCache(tmp_path))
    assert s.missing == (SMALL[1],) and s.missing_bytes == 1000 and not s.enough_space


# --- the download process ---------------------------------------------------------------------


def fake_fetch(cache: Path, fail_on: str | None = None) -> Callable[[ModelFile], None]:
    def fetch(f: ModelFile) -> None:
        if f.filename == fail_on:
            raise ConnectionError("network is unreachable")
        put(cache, f, b"x" * f.size)

    return fetch


def messages(out: io.StringIO) -> list[dict]:
    return [json.loads(line) for line in out.getvalue().splitlines()]


def approved_child(out, *, cache, files, **kwargs):
    manifest = model_download.manifest_id(
        cache.root, tuple(cache.missing_files(files)), required=files
    )
    return run_child(out, cache=cache, files=files, approved_manifest=manifest, **kwargs)


@pytest.mark.parametrize("approval", ["absent", "missing-only"])
def test_portrait_child_rejects_legacy_approval_without_fetching(tmp_path, approval):
    cache = HubCache(tmp_path)
    put(cache.root, SMALL[0])
    token = None if approval == "absent" else model_download.manifest_id(cache.root, SMALL[1:])
    fetch = Mock()
    out = io.StringIO()
    assert run_child(out, cache=cache, files=SMALL, fetch=fetch, approved_manifest=token) == 1
    fetch.assert_not_called()
    assert [message["type"] for message in messages(out)] == ["error"]


def test_unbound_wait_and_print_rejects_string_dispatch(tmp_path, monkeypatch):
    spawn = Mock(side_effect=AssertionError("must not start a child"))
    monkeypatch.setattr(model_download.procs, "popen_json", spawn)
    controller = ModelDownload(["unused"], cache_dir=lambda: tmp_path)
    result = models.wait_and_print(controller, "realvis", io.StringIO())
    assert result.error and "confirm" in result.error
    assert not controller.status().running
    spawn.assert_not_called()


def test_the_child_fetches_only_what_is_missing_and_says_how_far_it_is(tmp_path: Path) -> None:
    put(tmp_path, SMALL[0])  # finished before: skipped
    out = io.StringIO()
    code = approved_child(out, cache=HubCache(tmp_path), files=SMALL, fetch=fake_fetch(tmp_path))
    assert code == 0
    sent = messages(out)
    assert sent[0] == {"type": "plan", "files": 2, "bytes": 1500}
    assert [m["name"] for m in sent if m["type"] == "file"] == [
        "org/one/unet/weights.safetensors",
        "org/two/model.safetensors",
    ]
    done = [m["done"] for m in sent if m["type"] == "progress"]
    assert done == sorted(done) and done[-1] == 1500
    assert sent[-1] == {"type": "done", "bytes": 1500}


def test_the_child_waits_for_the_snapshot_reference_before_retrying(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    f = SMALL[0]
    ref = cache.repo_dir(f.repo) / "refs" / "main"

    def download(file: ModelFile) -> None:
        put(tmp_path, file)
        ref.unlink()

    fetch = Mock(side_effect=download)
    sleep = Mock(side_effect=lambda _: ref.write_text(COMMIT, encoding="utf-8"))
    monkeypatch.setattr(model_download.time, "sleep", sleep)
    out = io.StringIO()
    assert approved_child(out, cache=cache, files=[f], fetch=fetch) == 0
    fetch.assert_called_once_with(f)
    assert sleep.call_args.args[0] > 0
    assert messages(out)[-1] == {"type": "done", "bytes": f.size}


def test_the_child_retries_only_the_missing_file_and_waits_for_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached, delayed, complete = SMALL
    put(tmp_path, cached)
    fetched = []
    waits = []

    def fetch(f: ModelFile) -> None:
        fetched.append(f)
        if f == complete:
            put(tmp_path, f)

    def wait(seconds: float) -> None:
        assert seconds > 0
        waits.append(len(fetched))
        if fetched.count(delayed) == 2:
            put(tmp_path, delayed)

    monkeypatch.setattr(model_download.time, "sleep", wait)
    out = io.StringIO()
    assert approved_child(out, cache=HubCache(tmp_path), files=SMALL, fetch=fetch) == 0
    assert fetched == [delayed, complete, delayed]
    assert 2 in waits and 3 in waits
    sent = messages(out)
    total = delayed.size + complete.size
    assert sent[0] == {"type": "plan", "files": 2, "bytes": total}
    progress = [m["done"] for m in sent if m["type"] == "progress"]
    assert progress == sorted(progress) and progress[-1] == total
    assert sent[-1] == {"type": "done", "bytes": total}


def test_the_child_reports_every_remaining_miss_after_one_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cached, absent, complete = SMALL
    cache = HubCache(tmp_path)
    put(tmp_path, cached)
    put(tmp_path, complete)
    calls = []

    def fetch(f: ModelFile) -> None:
        calls.append(f)
        if len(calls) == 2:
            # A new main revision during the retry invalidates a previously cached file too.
            (cache.repo_dir(cached.repo) / "refs" / "main").write_text("new", encoding="utf-8")

    monkeypatch.setattr(model_download.time, "sleep", Mock())
    out = io.StringIO()
    assert approved_child(out, cache=cache, files=SMALL, fetch=fetch) == 1
    assert calls == [absent, absent]
    sent = messages(out)
    assert all(m["type"] != "done" for m in sent)
    assert sent[-1] == {
        "type": "error",
        "message": f"still missing after the download: {cached.label}, {absent.label}",
    }


def test_the_child_reports_an_error_and_a_second_run_resumes(tmp_path: Path) -> None:
    out = io.StringIO()
    fetch = fake_fetch(tmp_path, fail_on="model.safetensors")
    assert approved_child(out, cache=HubCache(tmp_path), files=SMALL, fetch=fetch) == 1
    assert messages(out)[-1] == {
        "type": "error",
        "message": "ConnectionError: network is unreachable",
    }
    out = io.StringIO()
    assert (
        approved_child(out, cache=HubCache(tmp_path), files=SMALL, fetch=fake_fetch(tmp_path)) == 0
    )
    assert messages(out)[0] == {"type": "plan", "files": 1, "bytes": 500}


@pytest.mark.parametrize("drift", ["gained file", "lost file", "destination", "space"])
def test_approved_child_refuses_drift_before_any_fetch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    cache = HubCache(tmp_path / "approved")
    put(cache.root, SMALL[0])
    shown = model_download.manifest_id(cache.root, SMALL[1:], required=SMALL)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    if drift == "gained file":
        put(cache.root, SMALL[1])
    elif drift == "lost file":
        (cache.repo_dir(SMALL[0].repo) / "snapshots" / COMMIT / SMALL[0].filename).unlink()
    elif drift == "destination":
        cache = HubCache(tmp_path / "other")
        put(cache.root, SMALL[0])
    else:
        monkeypatch.setattr(models, "free_space", lambda _: models.SPACE_MARGIN + 1499)
    out = io.StringIO()
    fetch = Mock()
    assert run_child(out, cache=cache, files=SMALL, fetch=fetch, approved_manifest=shown) == 1
    fetch.assert_not_called()
    [error] = messages(out)
    assert error["type"] == "error"
    assert ("not enough free space" if drift == "space" else "check the download again") in error[
        "message"
    ]


def test_approved_child_retries_the_frozen_union_and_keeps_completed_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    cached, first, second = SMALL
    shared = ModelFile("org/shared", "tags.json", 61)
    monkeypatch.setitem(model_catalog.MODELS, "realvis", (cached, first, shared))
    monkeypatch.setitem(model_catalog.MODELS, "animagine", (second, shared))
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(model_download.time, "sleep", Mock())
    style = StyleSettings("realvis", staff_model="animagine")
    put(cache.root, cached)
    plan = models.status_for_style(style, cache)
    assert plan.files == (cached, first, shared, second)
    calls: list[ModelFile] = []

    def interrupt(f: ModelFile) -> None:
        calls.append(f)
        if f == shared:
            raise ConnectionError("middle file failed")
        put(cache.root, f)

    out = io.StringIO()
    assert (
        run_child(
            out,
            cache=cache,
            files=plan.files,
            fetch=interrupt,
            approved_manifest=model_download.manifest_id(
                plan.cache, plan.missing, required=plan.files
            ),
        )
        == 1
    )
    assert calls == [first, shared]
    assert messages(out)[0] == {"type": "plan", "files": 3, "bytes": 1561}
    assert messages(out)[-1] == {"type": "error", "message": "ConnectionError: middle file failed"}

    retry = models.status_for_style(style, cache)
    assert retry.missing == (shared, second)
    calls.clear()

    def cache_changes_during_run(f: ModelFile) -> None:
        calls.append(f)
        put(cache.root, f)
        if f == second:
            (cache.repo_dir(cached.repo) / "snapshots" / COMMIT / cached.filename).unlink()

    out = io.StringIO()
    assert (
        run_child(
            out,
            cache=cache,
            files=retry.files,
            fetch=cache_changes_during_run,
            approved_manifest=model_download.manifest_id(
                retry.cache, retry.missing, required=retry.files
            ),
        )
        == 1
    )
    assert calls == [shared, second]  # the newly missing cached file needs separate approval
    sent = messages(out)
    assert sent[0] == {"type": "plan", "files": 2, "bytes": 561}
    assert [m["done"] for m in sent if m["type"] == "progress"] == [61, 561]
    assert sent[-1] == {
        "type": "error",
        "message": f"still missing after the download: {cached.label}",
    }

    retry = models.status_for_style(style, cache)
    assert retry.missing == (cached,)
    fetch = Mock(side_effect=fake_fetch(cache.root))
    out = io.StringIO()
    assert (
        run_child(
            out,
            cache=cache,
            files=retry.files,
            fetch=fetch,
            approved_manifest=model_download.manifest_id(
                retry.cache, retry.missing, required=retry.files
            ),
        )
        == 0
    )
    fetch.assert_called_once_with(cached)
    assert models.status_for_style(style, cache).ready


def test_download_reports_only_current_file_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("tqdm")
    for key in model_download.CHILD_ENV_DROP:
        monkeypatch.setenv(key, "1")
    blobs = tmp_path / "models--org--one" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "previous.12345678.incomplete").write_bytes(b"x" * 800)
    (blobs / "other.incomplete").write_bytes(b"x" * 300)
    f = SMALL[1]

    def download(repo: str, filename: str, *, revision: str, tqdm_class: type) -> None:
        assert (repo, filename, revision) == (f.repo, f.filename, "main")
        with tqdm_class(total=f.size) as bar:
            bar.update(400)
            bar.update_transfer(375)  # Xet's transfer bytes are a separate measure
            bar.set_transfer_postfix_str("speed", refresh=False)
            bar.update(500)
        put(tmp_path, f)

    monkeypatch.setitem(sys.modules, "huggingface_hub", Mock(hf_hub_download=download))
    out = io.StringIO()
    assert approved_child(out, cache=HubCache(tmp_path), files=[f], interval=0) == 0
    assert [m["done"] for m in messages(out) if m["type"] == "progress"] == [400, 900, 1000]


def test_the_child_runs_online_and_quiet() -> None:
    env = child_env({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PATH": "/bin"})
    assert "HF_HUB_OFFLINE" not in env and "TRANSFORMERS_OFFLINE" not in env
    assert env["PATH"] == "/bin" and env["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert model_download.child_command(("python", "-m", "kitshot.cli"))[-2:] == [
        "models",
        "--child",
    ]


# --- the parent's side ------------------------------------------------------------------------


def script(tmp_path: Path, body: str) -> list[str]:
    """A stand-in for the download process."""
    path = tmp_path / "child.py"
    path.write_text(textwrap.dedent(body), encoding="utf-8")
    return [sys.executable, str(path)]


@pytest.mark.parametrize(
    ("keys", "error"),
    [
        ((), "distinct model keys"),
        (("realvis", "realvis"), "distinct model keys"),
        (("realvis", models.CUTOUT_MODEL), "separate download"),
        (("realvis", "flux"), "no image model"),
    ],
)
def test_invalid_download_keys_are_rejected_before_cache_checks_or_spawn(
    monkeypatch: pytest.MonkeyPatch, keys: tuple[str, ...], error: str
) -> None:
    cache_probe = Mock(side_effect=AssertionError("must not probe the cache"))
    monkeypatch.setattr(models, "hub_cache_root", cache_probe)
    monkeypatch.setattr(models, "selected_files", cache_probe)
    spawn = Mock(side_effect=AssertionError("must not start a child"))
    monkeypatch.setattr(model_download.procs, "popen_json", spawn)
    download = ModelDownload(["unused"], cache_dir=cache_probe)
    with pytest.raises(ValueError, match=error):
        model_download.approved_files(keys)
    snapshot = models.ConfiguredModelsStatus(
        Path("unused"),
        (),
        (),
        None,
        tuple(models.ModelsStatus(key, Path("unused"), (), (), None) for key in keys),
    )
    with pytest.raises(ValueError, match=error):
        download.start_approved(snapshot)
    download.join(5)
    assert not download.status().running
    assert download.status().model_keys == ()
    cache_probe.assert_not_called()
    spawn.assert_not_called()


def test_the_parent_follows_the_child_to_the_end(tmp_path: Path) -> None:
    command = script(
        tmp_path,
        """
        import json, os, sys
        def send(**m): print(json.dumps(m), flush=True)
        assert "HF_HUB_OFFLINE" not in os.environ
        assert sys.argv[-2:] == ["--model", "realvis"], sys.argv  # the model agreed to
        send(type="plan", files=2, bytes=1000)
        send(type="file", index=1, name="org/one/a", size=600)
        print("a library's notice", file=sys.stderr)
        send(type="progress", done=600)
        print("not a message")
        send(type="file", index=2, name="org/one/b", size=400)
        send(type="progress", done=1000)
        send(type="done", bytes=1000)
        """,
    )
    woken = []
    download = ModelDownload(
        command,
        on_done=lambda: woken.append(1),
        env={"HF_HUB_OFFLINE": "1", "HF_HUB_CACHE": str(tmp_path)},
    )
    with pytest.raises(ValueError):
        download.start_approved(models.ModelsStatus("flux", tmp_path, (), (), None))
    assert download.start_approved(status("realvis", HubCache(tmp_path)))
    download.join(30)
    s = download.status()
    assert not s.running and s.finished and s.error is None and s.model == "realvis"
    assert (s.done_bytes, s.total_bytes, s.files, s.index, s.percent) == (1000, 1000, 2, 2, 100)
    assert woken == [1]


def test_a_child_that_fails_says_why(tmp_path: Path) -> None:
    command = script(
        tmp_path,
        """
        import json, sys
        print(json.dumps({"type": "plan", "files": 1, "bytes": 10}), flush=True)
        print("Traceback: something broke", file=sys.stderr)
        sys.exit(3)
        """,
    )
    download = ModelDownload(command, env={"HF_HUB_CACHE": str(tmp_path)})
    download.start_approved(status("animagine", HubCache(tmp_path)))
    download.join(30)
    s = download.status()
    assert not s.running and not s.finished
    assert s.error == "the download stopped (Traceback: something broke)"
    assert download.start_approved(
        status("animagine", HubCache(tmp_path))
    )  # it can be started again
    download.join(30)


def test_one_download_at_a_time(tmp_path: Path) -> None:
    command = script(tmp_path, "import time\ntime.sleep(30)\n")
    download = ModelDownload(command, env={"HF_HUB_CACHE": str(tmp_path)})
    assert download.start_approved(status("animagine", HubCache(tmp_path)))
    assert not download.start_approved(status("realvis", HubCache(tmp_path)))
    download.stop()
    download.join(30)
    assert not download.status().running


def test_a_child_that_cannot_be_started(tmp_path: Path) -> None:
    download = ModelDownload(
        [str(tmp_path / "no-such-program")], env={"HF_HUB_CACHE": str(tmp_path)}
    )
    download.start_approved(status("animagine", HubCache(tmp_path)))
    download.join(30)
    assert "could not be started" in (download.status().error or "")


@pytest.mark.parametrize("model", ["animagine", "realvis", models.CUTOUT_MODEL])
def test_every_approved_transfer_requires_an_explicit_done_message(
    tmp_path: Path, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(tmp_path / "hub")
    woke = threading.Event()
    download = ModelDownload(
        script(tmp_path, "pass\n"), cache_dir=lambda: tmp_path, on_done=woke.set
    )
    assert download.start_approved(status(model, cache))
    download.join(5)
    assert woke.is_set()
    result = download.status()
    assert not result.running and not result.finished
    assert result.error == "the download exited without reporting completion"


def test_approved_batch_and_idle_cache_operation_exclude_each_other(tmp_path: Path) -> None:
    cache = HubCache(tmp_path / "approved" / "hub")
    selected = [cache.root.parent]
    style = StyleSettings("realvis", staff_model="animagine")
    snapshot = models.status_for_style(style, cache)
    ready = threading.Event()
    done = threading.Event()
    started: list[bool] = []
    command = script(tmp_path, "import time\ntime.sleep(20)\n")
    controller = ModelDownload(command, cache_dir=lambda: selected[0], on_done=done.set)
    selected[0] = tmp_path / "wrong"
    with pytest.raises(model_download.DownloadPlanChanged, match="cache changed"):
        controller.start_approved(snapshot)
    assert not controller.status().running
    selected[0] = cache.root.parent

    def start() -> None:
        ready.set()
        started.append(controller.start_approved(snapshot))

    with controller.idle_guard() as idle:
        assert idle
        starter = threading.Thread(target=start)
        starter.start()
        assert ready.wait(5)
        starter.join(0.05)
        assert starter.is_alive() and not controller.status().running
    starter.join(5)
    assert started == [True]
    assert controller.status().model_keys == ("realvis", "animagine")
    assert controller.status().model is None  # distinct from a single cutout transfer
    with controller.idle_guard() as idle:
        assert not idle
    assert not controller.start_approved(snapshot)
    controller.stop()
    controller.join(5)
    assert done.wait(5)
    assert not controller.status().running and not controller.status().finished


def test_validated_proposed_plan_passes_full_manifest_to_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(tmp_path / "hub")
    style = StyleSettings("zimage_turbo", staff_model="realvis")
    preview = models.resolve_download_plan(style, cache)
    validated = models.validate_download_plan(style, preview.token, cache)
    snapshot = validated.snapshot
    token = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)
    command = script(
        tmp_path,
        f"""
        import json, os, sys
        assert sys.argv[1:] == ['--approved-manifest', {token!r}, '--child-models',
                                'zimage_turbo', 'realvis'], sys.argv
        assert os.environ['HF_HUB_CACHE'] == {str(cache.root)!r}
        print(json.dumps({{'type': 'done', 'bytes': {snapshot.missing_bytes}}}), flush=True)
        """,
    )
    download = ModelDownload(command, cache_dir=lambda: tmp_path)
    assert download.start_approved(validated)
    download.join(5)
    assert download.status().finished and download.status().error is None


# --- kitshot models ---------------------------------------------------------------------------


def args(**kw: object) -> argparse.Namespace:
    return argparse.Namespace(
        **{
            "download": False,
            "yes": False,
            "child": False,
            "model": "animagine",
            "config": None,
            **kw,
        }
    )


def all_files(cache: Path, model: str = "animagine") -> None:
    for f in files_for(model):
        put(cache, f)


def test_status_lists_each_model_and_says_what_to_run(tmp_path: Path) -> None:
    out = io.StringIO()
    assert cmd_models(args(), out, cache=HubCache(tmp_path)) == 1
    text = out.getvalue()
    assert "cagliostrolab/animagine-xl-4.0" in text and "file(s) missing" in text
    assert "kitshot models --download" in text
    all_files(tmp_path)
    out = io.StringIO()
    assert cmd_models(args(), out, cache=HubCache(tmp_path)) == 0
    assert "nothing to download" in out.getvalue()


def test_nothing_is_downloaded_without_the_confirmation(tmp_path: Path) -> None:
    """AGENTS.md hard rule 4: the download asks once; no answer, no download."""
    started: list[str] = []
    command = script(tmp_path, "open(r'%s', 'w').write('ran')\n" % (tmp_path / "ran"))
    out = io.StringIO()
    code = cmd_models(
        args(download=True), out, cache=HubCache(tmp_path / "hub"), command=command,
        interactive=lambda: False,
    )  # fmt: skip
    assert code == 3 and "--yes" in out.getvalue()
    out = io.StringIO()
    code = cmd_models(
        args(download=True), out, cache=HubCache(tmp_path / "hub"), command=command,
        interactive=lambda: True, ask=lambda q: started.append(q) or "n",
    )  # fmt: skip
    assert code == 3 and "Not downloaded." in out.getvalue()
    assert len(started) == 1 and "9.4 GB" in started[0]
    assert "accept the applicable model license and use terms" in started[0]
    repo = COMPACT_REPOS["animagine"]
    revision = model_catalog.COMPACT_PINS["animagine"][0].revision
    assert f"https://huggingface.co/{repo}/blob/{revision}/LICENSE" in out.getvalue()
    assert f"https://huggingface.co/{repo}/blob/{revision}/TERMS.md" in out.getvalue()
    out = io.StringIO()
    code = cmd_models(
        args(download=True, yes=True),
        out,
        cache=HubCache(tmp_path / "hub"),
        command=command,
        interactive=lambda: False,
    )
    assert code == 3 and "--accept-model-terms" in out.getvalue()
    assert not (tmp_path / "ran").exists()


def test_a_confirmed_download_runs_the_child(tmp_path: Path) -> None:
    command = script(
        tmp_path,
        """
        import json
        for m in ({"type": "plan", "files": 1, "bytes": 5}, {"type": "file", "index": 1,
                  "name": "org/one/a", "size": 5}, {"type": "done", "bytes": 5}):
            print(json.dumps(m), flush=True)
        """,
    )
    out = io.StringIO()
    code = cmd_models(
        args(download=True), out, cache=HubCache(tmp_path / "hub"), command=command,
        interactive=lambda: True, ask=lambda q: "y",
    )  # fmt: skip
    assert code == 0 and "All model files are here." in out.getvalue()
    out = io.StringIO()
    code = cmd_models(
        args(download=True, yes=True, accept_model_terms=True), out, cache=HubCache(tmp_path / "hub"), command=command,
        interactive=lambda: False,
    )  # fmt: skip
    assert code == 0


def test_not_enough_space_is_refused_before_anything(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda path: 10**9)
    out = io.StringIO()
    code = cmd_models(
        args(download=True, yes=True, accept_model_terms=True), out, cache=HubCache(tmp_path)
    )
    assert code == 3 and "Not enough free space" in out.getvalue()


def test_models_lists_only_the_chosen_models_repositories(tmp_path: Path) -> None:
    all_files(tmp_path)  # Animagine's, with the IP-Adapter and the tagger
    out = io.StringIO()
    assert cmd_models(args(model="zimage_turbo"), out, cache=HubCache(tmp_path)) == 1
    text = out.getvalue()
    assert "Image model  zimage_turbo" in text
    rows = text.splitlines()
    compact = next(row for row in rows if row.startswith(COMPACT_REPOS["zimage_turbo"]))
    upstream = next(row for row in rows if row.startswith("Tongyi-MAI/Z-Image-Turbo"))
    assert "6 file(s) missing" in compact and "8 file(s) missing" in upstream
    assert rows.index(compact) < rows.index(upstream)
    assert COMPACT_REPOS["animagine"] not in text
    assert "SmilingWolf/wd-eva02-large-tagger-v3" in text and "ready" in text
    assert "h94/IP-Adapter" not in text and "animagine" not in text
    assert "To download (8.1 GB)" in text


def test_models_follows_the_model_saved_in_settings(tmp_path: Path, config_file: Path) -> None:
    """Without --model, `kitshot models` checks the model chosen in Settings; before the first
    start there is no database, and it is not created."""
    db_path = load_settings(defaults_path=config_file).paths.db_path
    out = io.StringIO()
    cmd_models(args(model=None, config=config_file), out, cache=HubCache(tmp_path / "hub"))
    assert "Image model  animagine" in out.getvalue() and not db_path.exists()

    conn = db.connect(db_path)
    set_override(conn, "style.model", "realvis", config_file)
    conn.close()
    out = io.StringIO()
    cmd_models(args(model=None, config=config_file), out, cache=HubCache(tmp_path / "hub"))
    assert "Image model  realvis" in out.getvalue()
    assert "SG161222/RealVisXL_V5.0" in out.getvalue()


def test_the_child_downloads_the_model_it_is_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    snapshot = status("realvis", HubCache(tmp_path))
    token = model_download.manifest_id(tmp_path, snapshot.missing, required=snapshot.files)
    seen = Mock(return_value=0)
    monkeypatch.setattr(models, "run_child", seen)
    out = io.StringIO()
    assert cmd_models(args(child=True, model="realvis"), out) == 2
    assert cmd_models(args(child=True, model="realvis", frozen_cache=True), out) == 2
    assert (
        cmd_models(
            args(child=True, model="realvis", frozen_cache=True, approved_manifest=token), out
        )
        == 2
    )
    seen.assert_not_called()
    assert cmd_models(args(child=True, model="realvis", approved_manifest=token), out) == 0
    seen.assert_called_once_with(out, files=snapshot.files, approved_manifest=token)


def test_a_confirmed_download_is_for_the_model_shown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(tmp_path / "hub")
    shown = status("realvis", cache)
    token = model_download.manifest_id(cache.root, shown.missing, required=shown.files)
    command = script(
        tmp_path,
        f"""
        import json, os, sys
        assert sys.argv[1:] == ['--approved-manifest', {token!r}, '--model', 'realvis'], sys.argv
        assert os.environ['HF_HUB_CACHE'] == {str(cache.root)!r}
        for m in ({{"type": "plan", "files": 1, "bytes": 5}}, {{"type": "done", "bytes": 5}}):
            print(json.dumps(m), flush=True)
        """,
    )
    asked: list[str] = []
    out = io.StringIO()
    code = cmd_models(
        args(download=True, model="realvis"), out, cache=cache,
        command=command, interactive=lambda: True, ask=lambda q: asked.append(q) or "y",
    )  # fmt: skip
    assert code == 0 and "11.6 GB" in asked[0]


@pytest.mark.parametrize("roles_changed", [False, True])
def test_default_cli_approves_one_frozen_batch_and_explicit_model_stays_single(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch, roles_changed: bool
) -> None:
    cache = HubCache(tmp_path / "approved cache")
    with db.connect(load_settings(defaults_path=config_file).paths.db_path) as conn:
        set_override(conn, "style.staff_model", "realvis", config_file)
    all_files(cache.root)  # only the secondary RealVis files are missing
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    spawn = Mock(wraps=model_download.procs.popen_json)
    monkeypatch.setattr(model_download.procs, "popen_json", spawn)
    seen = tmp_path / "child.jsonl"
    command = script(
        tmp_path,
        f"""
        import json, os, sys
        with open({str(seen)!r}, 'a', encoding='utf-8') as stream:
            print(json.dumps([sys.argv[1:], os.environ['HF_HUB_CACHE']]), file=stream)
        print(json.dumps({{'type': 'done', 'bytes': 6941188051}}), flush=True)
        """,
    )
    asked: list[str] = []

    def confirm(question: str) -> str:
        asked.append(question)
        if roles_changed:
            with db.connect(load_settings(defaults_path=config_file).paths.db_path) as conn:
                set_override(conn, "style.journalist_model", "zimage_turbo", config_file)
        return "y"

    out = io.StringIO()
    code = cmd_models(
        args(model=None, config=config_file, download=True),
        out,
        cache=cache,
        command=command,
        ask=confirm,
        interactive=lambda: True,
    )
    assert len(asked) == 1 and "6.9 GB" in asked[0]
    assert "Image models  animagine, realvis" in out.getvalue()
    if roles_changed:
        assert code == 3
        assert "model choices or cache changed" in out.getvalue()
        assert not seen.exists()
        spawn.assert_not_called()
    else:
        assert code == 0
        spawn.assert_called_once()
        [entry] = [json.loads(line) for line in seen.read_text(encoding="utf-8").splitlines()]
        argv, destination = entry
        assert destination == str(cache.root)
        assert argv[-3:] == ["--child-models", "animagine", "realvis"]
        shown = models.status_for_style(StyleSettings("animagine", staff_model="realvis"), cache)
        assert argv[:2] == [
            "--approved-manifest",
            model_download.manifest_id(cache.root, shown.missing, required=shown.files),
        ]

    out = io.StringIO()
    assert cmd_models(args(model="realvis", config=config_file), out, cache=cache) == 1
    assert "Image model  realvis" in out.getvalue() and "zimage_turbo" not in out.getvalue()
    assert "IP-Adapter" in out.getvalue() and "Tongyi-MAI" not in out.getvalue()


@pytest.mark.parametrize("drift", ["files", "space"])
def test_cli_rechecks_approval_when_files_or_space_change_during_consent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    cache = HubCache(tmp_path)
    child = Mock(side_effect=AssertionError("must not start a child"))
    monkeypatch.setattr(model_download.procs, "popen_json", child)

    def confirm(_: str) -> str:
        if drift == "files":
            put(cache.root, files_for("animagine")[0])
        else:
            monkeypatch.setattr(models, "free_space", lambda _: 0)
        return "y"

    out = io.StringIO()
    assert (
        cmd_models(args(download=True), out, cache=cache, ask=confirm, interactive=lambda: True)
        == 3
    )
    assert (
        "files or cache changed" if drift == "files" else "Not enough free space"
    ) in out.getvalue()
    child.assert_not_called()


def test_cli_distinguishes_drive_loss_during_consent_from_changed_files(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.setup.folder_setup import write_local_path

    drive = tmp_path / "drive"
    folder = drive / "models"
    write_local_path(config_file.with_name("local.toml"), "model_cache_dir", str(folder))
    put(folder / "hub", files_for("realvis")[0])
    monkeypatch.setattr(
        models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
    )
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(models, "wait_and_print", lambda *args: pytest.fail("unexpected transfer"))

    def confirm(_: str) -> str:
        drive.rename(tmp_path / "detached")
        return "y"

    out = io.StringIO()
    with pytest.raises(models.CacheInspectionError, match="drive is unavailable"):
        cmd_models(
            args(model="realvis", config=config_file, download=True),
            out,
            ask=confirm,
            interactive=lambda: True,
        )
    assert "check the download again" not in out.getvalue().lower()


def test_approved_cli_child_uses_only_private_keys_and_the_frozen_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path / "fixed hub")
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    files = model_catalog.unique_files(
        (*model_catalog.compact_files("animagine"), *files_for("realvis"))
    )
    token = model_download.manifest_id(cache.root, files, required=files)
    load = Mock(side_effect=AssertionError("approved children do not reload settings"))
    monkeypatch.setattr("kitshot.cli.load_saved_settings", load)
    monkeypatch.setattr("kitshot.cli.load_model_cache_dir", load)
    seen = Mock(return_value=0)
    monkeypatch.setattr(models, "run_child", seen)
    child_args = args(
        child=True, model=None, child_models=["animagine", "realvis"], approved_manifest=token
    )
    out = io.StringIO()
    assert cmd_models(child_args, out) == 0
    seen.assert_called_once_with(out, files=files, approved_manifest=token)
    seen.reset_mock()
    child_args.child_models = ["animagine", "animagine"]
    assert cmd_models(child_args, out) == 2
    child_args.child_models = ["animagine", models.CUTOUT_MODEL]
    assert cmd_models(child_args, out) == 2
    child_args.child_models = ["animagine", "realvis"]
    child_args.approved_manifest = None
    assert cmd_models(child_args, out) == 2
    seen.assert_not_called()
    load.assert_not_called()


def test_optional_cutout_only_downloads_after_specific_consent(tmp_path: Path) -> None:
    cache = HubCache(tmp_path)
    model = model_catalog.CUTOUT_MODEL
    plan = status(model, cache)
    assert plan.files == plan.missing == (model_catalog.CUTOUT_FILE,)
    assert plan.total_bytes == 88_965_896
    for generator in MODEL_CHOICES:
        assert model_catalog.CUTOUT_FILE not in files_for(generator)
    out = io.StringIO()
    assert cmd_models(args(model=model), out, cache=cache) == 1
    assert f"--model {model} --download" in out.getvalue()
    ask = Mock(return_value="n")
    assert (
        cmd_models(
            args(model=model, download=True), out, cache=cache, interactive=lambda: True, ask=ask
        )
        == 3
    )
    assert "89 MB" in ask.call_args.args[0]
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("complete", [True, False])
def test_confirmed_cutout_cli_transfers_to_approved_cache(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch, complete: bool
) -> None:
    cache = HubCache(tmp_path / "approved cache")
    data = b"synthetic cutout weights"
    file = replace(
        model_catalog.CUTOUT_FILE, size=len(data), sha256=hashlib.sha256(data).hexdigest()
    )
    monkeypatch.setattr(model_catalog, "CUTOUT_FILE", file)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setenv("HF_HUB_CACHE", str(cache.root))
    snapshot = status(models.CUTOUT_MODEL, cache)
    manifest = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)
    progress_seen = tmp_path / "progress-seen"
    trace = tmp_path / "protocol.jsonl"
    command = script(
        tmp_path,
        f"""
        import json, os, sys, time
        from dataclasses import replace
        from pathlib import Path
        from kitshot.cli import main
        from kitshot.setup import model_catalog, model_download, models

        assert os.environ['HF_HUB_CACHE'] == {str(cache.root)!r}
        assert sys.argv[1:] == ['--config', {str(config_file)!r}, 'models', '--child',
            '--approved-manifest', {manifest!r}, '--model', 'birefnet_lite_matting']
        file = replace(model_catalog.CUTOUT_FILE, size={file.size}, sha256={file.sha256!r})
        model_catalog.CUTOUT_FILE = file
        models.free_space = lambda _: 10**12
        cache = models.HubCache(models.hub_cache_root())
        calls = []

        def fetch(item, report):
            calls.append(item)
            assert calls == [file]
            report(file.size // 2)
            deadline = time.monotonic() + 15
            while not Path({str(progress_seen)!r}).exists():
                assert time.monotonic() < deadline, 'CLI did not display progress'
                time.sleep(0.01)
            path = cache.pinned_path(item)
            path.parent.mkdir(parents=True)
            path.write_bytes({data!r})

        class Protocol:
            def write(self, line):
                with open({str(trace)!r}, 'a', encoding='utf-8') as stream:
                    stream.write(line)
                if {complete!r} or json.loads(line)['type'] != 'done':
                    sys.stdout.write(line)

            def flush(self):
                sys.stdout.flush()

        model_download.hf_fetch = fetch
        code = main(sys.argv[1:], out=Protocol())
        assert calls == [file]
        sys.exit(code)
        """,
    )
    popen = model_download.procs.popen_json

    def intercept(command_line, **kwargs):
        assert command_line[:3] == [sys.executable, "-m", "kitshot.cli"]
        return popen([*command, *command_line[3:]], **kwargs)

    monkeypatch.setattr(model_download.procs, "popen_json", intercept)
    halfway = int(100 * (file.size // 2) / file.size)

    class ProgressOutput(io.StringIO):
        def write(self, line: str) -> int:
            if f"file 1 of 1: {file.label}" in line and f"{halfway}%" in line:
                progress_seen.touch()
            return super().write(line)

    out = ProgressOutput()
    code = main(
        [
            "--config",
            str(config_file),
            "models",
            "--model",
            "birefnet_lite_matting",
            "--download",
            "--yes",
        ],
        out=out,
    )
    assert str(cache.root) in out.getvalue() and progress_seen.exists()
    assert cache.has(file)
    assert [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()] == [
        {"type": "plan", "files": 1, "bytes": file.size},
        {"type": "file", "index": 1, "name": file.label, "size": file.size},
        {"type": "progress", "done": file.size // 2},
        {"type": "progress", "done": file.size},
        {"type": "done", "bytes": file.size},
    ]
    if complete:
        assert code == 0 and "All model files are here." in out.getvalue()
    else:
        assert code == 3 and "exited without reporting completion" in out.getvalue()
        assert "All model files are here." not in out.getvalue()


@pytest.mark.parametrize("drift", ["destination", "missing", "catalog", "space", "none"])
def test_cutout_parent_and_child_revalidate_full_proposal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, drift: str
) -> None:
    cache = HubCache(tmp_path / "A" / "hub")
    model = model_catalog.CUTOUT_MODEL
    file = SMALL[0]
    monkeypatch.setattr(model_catalog, "CUTOUT_FILE", file)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    snapshot = status(model, cache)
    token = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)
    chosen = cache.root.parent
    if drift == "destination":
        chosen = tmp_path / "B"
    elif drift == "missing":
        put(cache.root, file)
    elif drift == "catalog":
        monkeypatch.setattr(model_catalog, "CUTOUT_FILE", replace(file, size=file.size + 1))
    elif drift == "space":
        monkeypatch.setattr(models, "free_space", lambda _: 0)

    launch = Mock()
    controller = ModelDownload(cache_dir=lambda: chosen)
    monkeypatch.setattr(controller, "_run", launch)
    if drift != "none":
        with pytest.raises(model_download.DownloadPlanChanged):
            controller.start_approved(snapshot)
        launch.assert_not_called()
        assert not controller.status().running
    else:
        assert controller.start_approved(snapshot)
        controller.join(5)
        launch.assert_called_once()
        command, env = launch.call_args.args
        assert command[-4:] == ["--approved-manifest", token, "--model", model]
        assert env["HF_HUB_CACHE"] == str(cache.root)
        assert not controller.start_approved(snapshot)

    child_cache = HubCache(chosen / "hub")
    out = io.StringIO()
    fetch = Mock(side_effect=fake_fetch(child_cache.root))
    monkeypatch.setenv("HF_HUB_CACHE", str(child_cache.root))

    def intercepted_child(out, *, files, approved_manifest):
        return run_child(
            out, cache=child_cache, files=files, fetch=fetch, approved_manifest=approved_manifest
        )

    monkeypatch.setattr(models, "run_child", intercepted_child)
    result = cmd_models(args(child=True, model=model, approved_manifest=token), out)
    if drift != "none":
        assert result == 1
        fetch.assert_not_called()
        assert [m["type"] for m in messages(out)] == ["error"]
    else:
        assert result == 0
        fetch.assert_called_once_with(file)
        assert messages(out)[-1] == {"type": "done", "bytes": file.size}


def test_cutout_child_requires_complete_manifest_and_explicit_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path)
    file = SMALL[0]
    monkeypatch.setattr(model_catalog, "CUTOUT_FILE", file)
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    monkeypatch.setattr(model_download.time, "sleep", Mock())
    snapshot = status(model_catalog.CUTOUT_MODEL, cache)
    incomplete = model_download.manifest_id(cache.root, snapshot.missing)
    fetch = Mock()
    controller = ModelDownload(cache_dir=lambda: tmp_path)
    with pytest.raises(model_download.DownloadPlanChanged, match="confirm"):
        controller.start_approved(model_catalog.CUTOUT_MODEL)
    assert not controller.status().running
    unapproved = io.StringIO()
    assert run_child(unapproved, files=snapshot.files, cache=cache, fetch=fetch) == 1
    fetch.assert_not_called()
    assert messages(unapproved)[-1]["type"] == "error"
    out = io.StringIO()
    assert (
        run_child(out, files=snapshot.files, cache=cache, fetch=fetch, approved_manifest=incomplete)
        == 1
    )
    fetch.assert_not_called()
    assert [message["type"] for message in messages(out)] == ["error"]

    manifest = model_download.manifest_id(cache.root, snapshot.missing, required=snapshot.files)
    out = io.StringIO()
    assert (
        run_child(out, files=snapshot.files, cache=cache, fetch=fetch, approved_manifest=manifest)
        == 1
    )
    fetch.assert_called_once_with(file)
    assert messages(out)[-1]["type"] == "error"
    retry = status(model_catalog.CUTOUT_MODEL, cache)
    assert retry == snapshot
    fetch = Mock(side_effect=fake_fetch(cache.root))
    out = io.StringIO()
    assert (
        run_child(out, files=retry.files, cache=cache, fetch=fetch, approved_manifest=manifest) == 0
    )
    fetch.assert_called_once_with(file)
    assert messages(out)[-1] == {"type": "done", "bytes": file.size}


def test_cutout_simultaneous_starts_require_done_and_allow_explicit_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = HubCache(tmp_path / "hub")
    monkeypatch.setattr(model_catalog, "CUTOUT_FILE", SMALL[0])
    monkeypatch.setattr(models, "free_space", lambda _: 10**12)
    model = model_catalog.CUTOUT_MODEL
    snapshot = status(model, cache)
    release = tmp_path / "release"
    command = script(
        tmp_path,
        f"""
        import json
        import time
        from pathlib import Path
        release = Path({str(release)!r})
        while not release.exists():
            time.sleep(0.01)
        if release.read_text() == "complete":
            print(json.dumps({{"type": "done", "bytes": {SMALL[0].size}}}), flush=True)
        """,
    )
    controller = ModelDownload(command, cache_dir=lambda: tmp_path)
    barrier = threading.Barrier(3)
    started = []

    def start():
        barrier.wait(timeout=5)
        started.append(controller.start_approved(snapshot))

    threads = [threading.Thread(target=start) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        barrier.wait(timeout=5)
        for thread in threads:
            thread.join(5)
        assert sorted(started) == [False, True]
        release.write_text("interrupted", encoding="utf-8")
        controller.join(5)
        result = controller.status()
        assert not result.running and not result.finished
        assert result.error == "the download exited without reporting completion"
        release.write_text("complete", encoding="utf-8")
        assert controller.start_approved(status(model, cache))
        controller.join(5)
        result = controller.status()
        assert result.finished and not result.running and result.error is None
        assert result.model == model and result.percent == 100
    finally:
        controller.stop()
        controller.join(5)


def test_pinned_model_accepts_only_matching_content_in_its_revision(tmp_path: Path) -> None:
    data = b"local test weights"
    spec = ModelFile(
        "example/cutout",
        "model.safetensors",
        len(data),
        revision="a" * 40,
        sha256=hashlib.sha256(data).hexdigest(),
    )
    cache = HubCache(tmp_path)
    put(tmp_path, spec, data)
    assert not cache.has(spec)  # main points at a different revision
    path = cache.pinned_path(spec)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * len(data))
    assert cache.missing_files([spec]) == [spec]
    out = io.StringIO()
    assert (
        approved_child(out, files=(spec,), cache=cache, fetch=lambda _: path.write_bytes(data)) == 0
    )
    assert cache.has(spec) and not cache.missing_files([spec])


@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_readiness_inspection_failure(model, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    assert not models.ready_now(model)
    for file in files_for(model):
        put(tmp_path, file)
    assert models.ready_now(model)

    read_text = Path.read_text

    def denied(path, *args, **kwargs):
        if path.name == models.REVISION and path.parent.name == "refs":
            raise PermissionError("synthetic denied")
        return read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", denied)
    with pytest.raises(models.CacheInspectionError, match="synthetic denied"):
        models.ready_now(model)


@pytest.mark.parametrize("model", MODEL_CHOICES)
def test_worker_cache_environment_checks_explicit_folder(tmp_path, monkeypatch, model):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "default"))
    assert models.worker_cache_env(None)["HF_HUB_CACHE"] == str(tmp_path / "default")
    folder = tmp_path / "configured"
    assert models.worker_cache_env(folder)["HF_HUB_CACHE"] == str(folder / "hub")
    assert not folder.exists()
    assert not models.ready_now(model, model_cache_dir=folder)
    drive = tmp_path / "unavailable-drive"
    unavailable = drive / "configured"
    monkeypatch.setattr(
        models, "_drive_root", lambda path, kind: drive if path.is_relative_to(drive) else None
    )
    with pytest.raises(models.CacheInspectionError, match="drive is unavailable"):
        models.worker_cache_env(unavailable)
    with pytest.raises(models.CacheInspectionError, match="drive is unavailable"):
        models.ready_now(model, model_cache_dir=unavailable)
    folder.mkdir()
    env = models.worker_cache_env(folder)
    assert env["HF_HUB_CACHE"] == str(folder / "hub")
    monkeypatch.setenv(models.WORKER_CACHE_FOLDER, str(folder))
    with pytest.raises(models.CacheInspectionError, match="changed"):
        models.apply_worker_cache_env(None)


def test_worker_cache_folder_denies_inaccessible_and_uncreatable_paths(tmp_path, monkeypatch):
    import os

    folder = tmp_path / "configured"
    folder.mkdir()
    scandir = os.scandir

    def denied(path):
        if path == folder:
            raise PermissionError("synthetic folder denied")
        return scandir(path)

    monkeypatch.setattr(os, "scandir", denied)
    with pytest.raises(models.CacheInspectionError, match="synthetic folder denied"):
        models.worker_cache_env(folder)
    monkeypatch.setattr(os, "scandir", scandir)
    access = os.access

    def read_only(path, mode):
        if path == folder and mode == os.W_OK:
            return False
        return access(path, mode)

    monkeypatch.setattr(os, "access", read_only)
    with pytest.raises(models.CacheInspectionError, match="cannot be created"):
        models.worker_cache_env(folder / "new-cache")
    assert models.worker_cache_env(folder)["HF_HOME"] == str(folder)


def test_cutout_cache_inspection_is_independent(tmp_path, monkeypatch):
    from kitshot.pipeline.masking import model_ready

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    for file in files_for("realvis"):
        put(tmp_path, file)
    assert models.ready_now("realvis")
    assert not model_ready(models.CUTOUT_MODEL)
    data = b"synthetic cutout weights"
    file = replace(
        model_catalog.CUTOUT_FILE, size=len(data), sha256=hashlib.sha256(data).hexdigest()
    )
    monkeypatch.setattr(model_catalog, "CUTOUT_FILE", file)
    target = models.HubCache(tmp_path).pinned_path(file)
    target.parent.mkdir(parents=True)
    target.write_bytes(data)
    assert model_ready(models.CUTOUT_MODEL)
    original_stat = Path.stat

    def denied(path, *args, **kwargs):
        if path == target:
            raise PermissionError("synthetic cutout cache denied")
        return original_stat(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", denied)
    assert not model_ready(models.CUTOUT_MODEL)
    assert models.ready_now("realvis")
