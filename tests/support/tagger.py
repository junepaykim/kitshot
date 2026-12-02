"""Offline EVA02 weights and tensor transfers for exercising the real adapter."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from kitshot.render.tagger import Eva02Tagger


class OutOfMemoryError(RuntimeError):
    pass


class TaggerBackend:
    def __init__(self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
        self.device = "cpu"
        self.dtype = "fp16"
        self.moves: list[str] = []
        self.batches: list[tuple[str, int]] = []
        self.empty_cache = Mock()
        self.oom_at: str | None = None
        self.error = lambda: OutOfMemoryError("CUDA out of memory")
        self.sensitive = False
        model = Mock()
        model.eval.return_value = model

        def move(device, dtype=None):
            self.moves.append(device)
            # A model may have moved some weights before the allocator raises.
            self.device = device
            if dtype is not None:
                self.dtype = dtype
            if device == "cuda" and self.oom_at == "transfer":
                raise self.error()
            return model

        def stack(images):
            batch = MagicMock()

            def select(channels):
                assert channels == (slice(None), [2, 1, 0])
                pixels = Mock()

                def to(device, dtype):
                    assert (device, dtype) == (self.device, self.dtype)
                    return images

                pixels.to.side_effect = to
                return pixels

            batch.__getitem__.side_effect = select
            return batch

        def predict(images):
            self.batches.append((self.device, len(images)))
            if self.device == "cuda" and self.oom_at == "inference":
                raise self.error()
            general, sensitive = (0.1, 0.9) if self.sensitive else (0.99, 0.01)
            probs = Mock()
            probs.float.return_value.cpu.return_value.tolist.return_value = [
                [general, sensitive, 0.98, 0.99, 0.001] for _ in images
            ]
            return probs

        model.to.side_effect = move
        model.side_effect = predict
        torch = SimpleNamespace(
            stack=stack,
            no_grad=nullcontext,
            sigmoid=lambda probs: probs,
            float16="fp16",
            float32="fp32",
            cuda=SimpleNamespace(OutOfMemoryError=OutOfMemoryError, empty_cache=self.empty_cache),
        )
        self.timm = Mock()
        self.timm.create_model.return_value = model
        self.timm.data.resolve_data_config.return_value = {}
        self.timm.data.create_transform.return_value = lambda image: image
        self.cache_dir = tmp_path
        self.hf_hub_download = Mock(
            side_effect=lambda repo, filename, **kwargs: tmp_path / filename
        )
        csv = self.cache_dir / "selected_tags.csv"
        csv.write_text(
            "name,category\ngeneral,9\nsensitive,9\nsolo,0\n1girl,0\nother,0\n", encoding="utf-8"
        )
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "timm", self.timm)
        monkeypatch.setitem(
            sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=self.hf_hub_download)
        )

    def load(self) -> Eva02Tagger:
        return Eva02Tagger()
