"""Offline contract for the optional matting model and original-resolution alpha."""

from __future__ import annotations

import builtins
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from support.hub import run_with_fresh_hub

from kitshot.render import cutout
from kitshot.render.cutout import PortraitMasker, create_masker
from kitshot.setup.models import CUTOUT_MODEL, HubCache


def test_model_unavailable_fails_locally_before_loading_libraries(tmp_path: Path) -> None:
    cache = HubCache(tmp_path)
    with pytest.raises(FileNotFoundError, match="--download"):
        create_masker(CUTOUT_MODEL, cache=cache)
    with pytest.raises(ValueError, match="unknown cutout"):
        create_masker("other", cache=cache)
    assert not any(tmp_path.iterdir())


def test_create_masker_prepares_environment_before_cache_and_model_imports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prepare = Mock()
    monkeypatch.setattr(cutout, "prepare_environment", prepare)

    def cache_root() -> Path:
        prepare.assert_called_once_with()
        return tmp_path

    monkeypatch.setattr(cutout, "hub_cache_root", cache_root)
    monkeypatch.setattr(HubCache, "has", lambda self, file: True)
    import_module = builtins.__import__
    backend = Mock()

    def import_backend(name, *args, **kwargs):
        if name in {"safetensors.torch", "kitshot.render._birefnet"}:
            prepare.assert_called_once_with()
            return backend
        return import_module(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", import_backend)
    create_masker(CUTOUT_MODEL, cpu_only=True)
    backend.load_file.assert_called_once()


@pytest.mark.parametrize("entry", ["create_masker", "_custom_mask"])
def test_cutout_startup_sets_offline_mode_before_hub_import(tmp_path: Path, entry: str) -> None:
    pytest.importorskip("huggingface_hub")
    run_with_fresh_hub(
        tmp_path,
        """
        import os
        import sys
        from pathlib import Path
        from unittest.mock import patch
        from kitshot.render import cutout

        assert cutout.hub_cache_root() == Path(os.environ["HF_HUB_CACHE"])
        assert "huggingface_hub" not in sys.modules
        if sys.argv[1] == "create_masker":
            try:
                cutout.create_masker(cutout.CUTOUT_MODEL)
            except FileNotFoundError:
                pass
            else:
                raise AssertionError("expected an empty model cache")
        else:
            with (
                open(os.devnull) as stdin,
                patch.object(sys, "stdin", stdin),
                patch.object(cutout, "create_masker", side_effect=FileNotFoundError),
            ):
                assert cutout._custom_mask() == 2

        assert not {"huggingface_hub", "torch", "timm", "safetensors"}.intersection(sys.modules)
        from huggingface_hub import constants
        assert constants.HF_HUB_OFFLINE is True
        assert constants.HF_HUB_DISABLE_TELEMETRY is True
        """,
        entry,
    )


@pytest.mark.parametrize("size", [(13, 19), (20, 20)])
def test_matte_uses_normalized_rgb_and_returns_soft_original_geometry(size) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    colour = (37, 107, 211)

    def predict(tensor):
        assert tensor.shape == (1, 3, 1024, 1024)
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        torch.testing.assert_close(tensor[0, :, 0, 0], (torch.tensor(colour) / 255 - mean) / std)
        assert torch.is_inference_mode_enabled()
        return torch.tensor([[[[-2.0, 2.0], [-2.0, 2.0]]]])

    mask = PortraitMasker(predict)(Image.new("RGB", size, colour))
    assert mask.mode == "L" and mask.size == size
    assert mask.getpixel((0, 0)) == 30 and mask.getpixel((size[0] - 1, 0)) == 225
    assert 115 <= mask.getpixel((size[0] // 2, size[1] // 2)) <= 142


def test_nonfinite_matte_fails_before_publication():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    with pytest.raises(ValueError, match="non-finite"):
        PortraitMasker(lambda _: torch.full((1, 1, 2, 2), float("nan")))(Image.new("RGB", (10, 10)))


def test_device_falls_back_when_windows_torchvision_has_no_cuda_kernel(monkeypatch):
    from kitshot.render.cutout import _matting_device

    torch = pytest.importorskip("torch")
    ops = pytest.importorskip("torchvision.ops")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert _matting_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    real_ones = torch.ones
    monkeypatch.setattr(torch, "ones", lambda *shape, **kw: real_ones(*shape, dtype=kw["dtype"]))

    def absent(*args, **kwargs):
        raise NotImplementedError("CUDA backend unavailable")

    monkeypatch.setattr(ops, "deform_conv2d", absent)
    assert _matting_device() == "cpu"
    monkeypatch.setattr(ops, "deform_conv2d", lambda tile, *a, **kw: tile)
    assert _matting_device() == "cuda"


@pytest.mark.parametrize("oom_at", ["transfer", "prediction"])
def test_cuda_oom_retries_same_image_on_cpu_and_stays_there(monkeypatch, oom_at):
    import sys
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock, call

    class OutOfMemoryError(RuntimeError):
        pass

    torch = SimpleNamespace(
        inference_mode=nullcontext,
        float32=object(),
        cuda=SimpleNamespace(OutOfMemoryError=OutOfMemoryError, empty_cache=Mock()),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)

    def move(device, *, dtype=None):
        if device == "cuda" and oom_at == "transfer":
            raise OutOfMemoryError("out of memory")
        if device == "cpu" and dtype is None:
            raise RuntimeError("could not offload after OOM")

    net = Mock()
    net.to.side_effect = move
    worker = PortraitMasker(net, device="cuda")
    inputs = []

    def predict(image):
        inputs.append((worker.device, image.size))
        if worker.device == "cuda":
            raise OutOfMemoryError("out of memory")
        return Image.new("L", image.size, 128)

    monkeypatch.setattr(worker, "_predict", predict)
    image = Image.new("RGB", (16, 20))
    assert worker(image).getextrema() == (128, 128)
    assert worker(image).size == image.size
    devices = (["cuda"] if oom_at == "prediction" else []) + ["cpu", "cpu"]
    assert inputs == [(device, image.size) for device in devices]
    assert net.to.call_args_list == [call("cuda"), call("cpu"), call("cpu", dtype=torch.float32)]
