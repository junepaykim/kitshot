"""WD EVA02-Large inference, loaded lazily when the worker needs it."""

from __future__ import annotations

import csv
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.render.gpu import is_cuda_oom, is_fatal
from kitshot.render.quality_checks import TagResult

if TYPE_CHECKING:
    from PIL.Image import Image

TAGGER_REPO = "SmilingWolf/wd-eva02-large-tagger-v3"
_KEEP_FLOOR = 0.01  # probabilities below this are dropped from TagResult.tags


class Eva02Tagger:
    """WD EVA02-Large tagger v3 through timm, as in the bake-off, in fp16.

    With `offload` (the default) the model (0.6 GiB) waits in system memory and comes onto
    the GPU only while it tags, so it holds no VRAM while the UNet runs (gpu.on_gpu).
    """

    name = TAGGER_REPO

    def __init__(self, device: str = "cuda", *, offload: bool = True) -> None:
        from kitshot.render.gpu import prepare_environment

        prepare_environment()
        import timm
        import torch
        from huggingface_hub import hf_hub_download

        self._torch = torch
        self.device = device
        self.offload = device != "cpu"
        self._dtype = torch.float16
        config_path = Path(hf_hub_download(TAGGER_REPO, "config.json", local_files_only=True))
        weights_path = Path(
            hf_hub_download(TAGGER_REPO, "model.safetensors", local_files_only=True)
        )
        tags_path = Path(hf_hub_download(TAGGER_REPO, "selected_tags.csv", local_files_only=True))
        if weights_path.parent != config_path.parent:
            raise RuntimeError("Tagger config and weights belong to different cache snapshots")
        model = timm.create_model(f"local-dir:{config_path.parent}", pretrained=True)
        self.model = model.eval().to("cpu", self._dtype)
        config = timm.data.resolve_data_config(model.pretrained_cfg, model=model)
        self.transform = timm.data.create_transform(**config)
        with tags_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.names = [r["name"].replace("_", " ") for r in rows]
        categories = [int(r["category"]) for r in rows]
        self.rating_idx = [i for i, c in enumerate(categories) if c == 9]
        self.general_idx = [i for i, c in enumerate(categories) if c == 0]
        if not offload:
            self.set_keep_on_gpu(True)

    @property
    def gpu_resident(self) -> bool:
        """Whether the weights occupy GPU memory between tagging calls."""
        return self.device != "cpu" and not self.offload

    def set_keep_on_gpu(self, keep: bool) -> None:
        """Keep weights on the card across tagging calls, or park them until the next call."""
        if self.device == "cpu" or keep == (not self.offload):
            return
        if not keep:
            self.model.to("cpu")
            self.offload = True
            self._torch.cuda.empty_cache()
            return
        try:
            self.model.to(self.device)
        except RuntimeError as exc:
            if not is_cuda_oom(exc) or is_fatal(exc):
                raise
        else:
            self.offload = False
            return
        self._use_cpu()

    def _use_cpu(self) -> None:
        """Recover even if only some parameters made it onto the card."""
        logging.getLogger("kitshot").warning("Tagging ran out of VRAM; using CPU for this worker.")
        self.device, self.offload, self._dtype = "cpu", False, self._torch.float32
        self.model.to(self.device, self._dtype)
        self._torch.cuda.empty_cache()

    def close(self) -> None:
        """Free the GPU memory the tagger holds."""
        import contextlib
        import gc

        try:
            self.set_keep_on_gpu(False)
        finally:
            self.model = None
            gc.collect()
            with contextlib.suppress(Exception):  # after a CUDA fault this fails too
                self._torch.cuda.empty_cache()

    def __call__(self, images: Sequence[Image]) -> list[TagResult]:
        from kitshot.render.gpu import on_gpu

        torch = self._torch
        batch = torch.stack([self.transform(im.convert("RGB")) for im in images])
        try:
            with on_gpu(self.model, device=self.device, enabled=self.offload):
                probs = self._predict(batch)
        except RuntimeError as exc:
            if self.device == "cpu" or not is_cuda_oom(exc) or is_fatal(exc):
                raise
        else:
            return self._tags(probs)
        # Outside the exception scope so tensors in the failed forward's frames are freed.
        self._use_cpu()
        return self._tags(self._predict(batch))

    def _predict(self, batch: Any) -> list[list[float]]:
        with self._torch.no_grad():
            x = batch[:, [2, 1, 0]].to(self.device, self._dtype)  # the model wants BGR
            return self._torch.sigmoid(self.model(x)).float().cpu().tolist()

    def _tags(self, probs: list[list[float]]) -> list[TagResult]:
        out = []
        for row in probs:
            ratings = {self.names[i]: row[i] for i in self.rating_idx}
            tags = {self.names[i]: row[i] for i in self.general_idx if row[i] >= _KEEP_FLOOR}
            out.append(TagResult(ratings, tags))
        return out
