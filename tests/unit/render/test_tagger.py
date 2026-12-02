from __future__ import annotations

from unittest.mock import call

import pytest
from PIL import Image
from support.hub import make_snapshot, run_with_fresh_hub
from support.tagger import TaggerBackend

from kitshot.render.tagger import TAGGER_REPO, Eva02Tagger


def test_loads_catalog_files_from_the_local_snapshot(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    Eva02Tagger()
    assert backend.hf_hub_download.call_args_list == [
        call(TAGGER_REPO, filename, local_files_only=True)
        for filename in ("config.json", "model.safetensors", "selected_tags.csv")
    ]
    backend.timm.create_model.assert_called_once_with(
        f"local-dir:{backend.cache_dir}", pretrained=True
    )


def test_rejects_weights_from_another_snapshot(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.hf_hub_download.side_effect = [
        tmp_path / "config.json",
        tmp_path / "another-revision" / "model.safetensors",
        tmp_path / "selected_tags.csv",
    ]
    with pytest.raises(RuntimeError, match="different cache snapshots"):
        Eva02Tagger()
    backend.timm.create_model.assert_not_called()


def test_timm_tags_an_image_from_an_offline_cache(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("huggingface_hub")
    pytest.importorskip("httpx2")
    timm = pytest.importorskip("timm")
    from timm.models._hub import save_for_hf

    snapshot = make_snapshot(tmp_path, TAGGER_REPO)
    model = timm.create_model("resnet10t", pretrained=False, num_classes=2)
    # Known classifier outputs distinguish the saved weights from a fresh model.
    with torch.no_grad():
        model.get_classifier().weight.zero_()
        model.get_classifier().bias.zero_()
    save_for_hf(model, snapshot, safe_serialization=True, data_config={"input_size": (3, 32, 32)})
    (snapshot / "selected_tags.csv").write_text(
        "name,category\ngeneral,9\nsolo,0\n", encoding="utf-8"
    )

    run_with_fresh_hub(
        tmp_path,
        """
        import os
        import sys
        from unittest.mock import patch

        import httpx2
        from PIL import Image
        from kitshot.render.tagger import TAGGER_REPO, Eva02Tagger

        os.environ["OMP_NUM_THREADS"] = "1"
        with patch.object(
            httpx2.Client, "send", side_effect=AssertionError("unexpected HTTP request")
        ) as send:
            assert "huggingface_hub" not in sys.modules
            tagger = Eva02Tagger(device="cpu")
            from huggingface_hub import constants
            assert constants.HF_HUB_OFFLINE is True
            assert constants.HF_HUB_DISABLE_TELEMETRY is True
            assert tagger.model.pretrained_cfg["source"] == "local-dir"
            result, = tagger([Image.new("RGB", (8, 8))])
            assert result.ratings == {"general": 0.5}
            assert result.tags == {"solo": 0.5}
            send.assert_not_called()

        from timm.data import resolve_data_config
        from timm.models._hub import load_model_config_from_hf

        # The reference loader uses the Hub's offline hook to resolve the same cached config.
        hf_cfg, _, _ = load_model_config_from_hf(TAGGER_REPO)
        # timm preserves JSON lists for pretrained_cfg statistics and returns tuples for args.
        for key in ("mean", "std"):
            hf_cfg[key] = tuple(hf_cfg[key])
        local_data = resolve_data_config(tagger.model.pretrained_cfg, model=tagger.model)
        hf_data = resolve_data_config(pretrained_cfg=hf_cfg)
        assert hf_cfg["input_size"] == (3, 32, 32)
        assert local_data == hf_data
        assert local_data["input_size"] == (3, 32, 32)
        """,
        timeout=90,
    )


def test_resident_and_transient_transfers_leave_identical_qc_tags(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    tagger = Eva02Tagger()
    image = Image.new("RGB", (4, 5))
    tagger.set_keep_on_gpu(True)
    tags = tagger([image, image])
    tagger.set_keep_on_gpu(True)
    assert tagger([image]) == tags[:1]
    assert tags[0].ratings == {"general": 0.99, "sensitive": 0.01}
    assert tags[0].tags == {"solo": 0.98, "1girl": 0.99}
    assert backend.moves == ["cpu", "cuda"]
    backend.empty_cache.assert_not_called()
    tagger.set_keep_on_gpu(False)
    tagger.set_keep_on_gpu(False)
    backend.empty_cache.assert_called_once()
    assert backend.device == "cpu"
    assert tagger([image, image]) == tags
    assert backend.moves == ["cpu", "cuda", "cpu", "cuda", "cpu"]
    assert backend.empty_cache.call_count == 2


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
def test_cuda_oom_retries_entire_batch_and_stays_on_cpu(tmp_path, monkeypatch, keep, oom_at):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    tagger = Eva02Tagger(offload=not keep)
    images = [Image.new("RGB", (4, 5)) for _ in range(3)]
    first = tagger(images)
    backend.oom_at = None
    tagger.set_keep_on_gpu(True)
    assert tagger(images) == first
    assert len(first) == len(images)
    assert (backend.device, backend.dtype) == ("cpu", "fp32")
    assert backend.moves.count("cuda") == 1
    assert backend.empty_cache.called
    assert backend.batches == ([("cuda", 3)] if oom_at == "inference" else []) + [
        ("cpu", 3),
        ("cpu", 3),
    ]


@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
def test_cuda_driver_oom_triggers_cpu_retry(tmp_path, monkeypatch, oom_at):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    backend.error = lambda: RuntimeError("CUDA error: out of memory")
    tagger = Eva02Tagger()
    tagger.set_keep_on_gpu(True)
    assert tagger([Image.new("RGB", (4, 5))])[0].rating == "general"
    assert backend.device == "cpu" and backend.empty_cache.called


def test_fatal_cleanup_after_inference_oom_prevents_cpu_retry(tmp_path, monkeypatch):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = "inference"
    fatal = RuntimeError("CUDA error: an illegal memory access was encountered")
    backend.empty_cache.side_effect = [fatal, None]
    tagger = Eva02Tagger()

    with pytest.raises(RuntimeError) as caught:
        tagger([Image.new("RGB", (4, 5))])

    assert caught.value is fatal
    assert tagger.device == "cuda"
    assert backend.batches == [("cuda", 1)]


@pytest.mark.parametrize("oom_at", ["transfer", "inference"])
@pytest.mark.parametrize("wrapped", [False, True], ids=["fatal", "oom_with_fatal_cause"])
def test_fatal_cuda_error_propagates_without_cpu_retry(tmp_path, monkeypatch, oom_at, wrapped):
    backend = TaggerBackend(monkeypatch, tmp_path)
    backend.oom_at = oom_at
    fatal = RuntimeError("CUDA error: an illegal memory access was encountered")
    error = fatal
    if wrapped:
        error = RuntimeError("CUDA out of memory")
        error.__cause__ = fatal
    backend.error = lambda: error
    tagger = Eva02Tagger()

    with pytest.raises(RuntimeError) as raised:
        tagger.set_keep_on_gpu(True)
        tagger([Image.new("RGB", (4, 5))])

    assert raised.value is error
    assert backend.moves == ["cpu", "cuda"]
    assert backend.batches == ([("cuda", 1)] if oom_at == "inference" else [])
