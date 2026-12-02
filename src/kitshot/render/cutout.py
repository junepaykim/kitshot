"""Local BiRefNet Lite Matting adapter. Only setup downloads checkpoint files."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from kitshot.core.settings_values import CUTOUT_MODEL
from kitshot.render.gpu import on_gpu, prepare_environment
from kitshot.setup.models import CUTOUT_FILE, HubCache, hub_cache_root

if TYPE_CHECKING:
    from PIL.Image import Image


class PortraitMasker:
    """Run the author's RGB normalization and return a soft alpha at the original size."""

    def __init__(self, network: Any, device: str = "cpu"):
        self.network = network
        self.device = device

    def __call__(self, image: Image) -> Image:
        import torch

        # Between queued jobs the weights wait in RAM. Return all intermediate tensors
        # to the allocator before on_gpu offloads weights and releases unused VRAM.
        try:
            with (
                torch.inference_mode(),
                on_gpu(self.network, device=self.device, enabled=self.device == "cuda"),
            ):
                return self._predict(image)
        except torch.cuda.OutOfMemoryError:
            if self.device != "cuda":
                raise
        # Leave the exception scope to release CUDA intermediates in the traceback.
        # Also recover from OOM midway through moving the model to the card.
        logging.getLogger("kitshot").warning("Matting ran out of VRAM; using CPU for this worker.")
        self.network.to("cpu", dtype=torch.float32)
        self.device = "cpu"
        torch.cuda.empty_cache()
        with torch.inference_mode():
            return self._predict(image)

    def _predict(self, image: Image) -> Image:
        import torch
        from torchvision.transforms import functional as pixels

        rgb = image.convert("RGB")
        # The official 1024-square transform stretches a portrait; resizing the prediction
        # straight back to its original dimensions restores the alignment on both axes.
        resized = pixels.resize(rgb, [1024, 1024])
        tensor = pixels.normalize(
            pixels.to_tensor(resized), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        logits = self.network(tensor.unsqueeze(0).to(self.device, dtype))
        if logits.ndim != 4 or logits.shape[:2] != (1, 1):
            raise ValueError(f"invalid matting output shape {tuple(logits.shape)}")
        alpha = logits.float().sigmoid()
        alpha = torch.nn.functional.interpolate(
            alpha, size=(image.height, image.width), mode="bilinear", align_corners=False
        )
        if not torch.isfinite(alpha).all():
            raise ValueError("matting model returned a non-finite mask")
        mask = alpha[0, 0].mul(255).round().to(torch.uint8).cpu()
        return pixels.to_pil_image(mask)


def _matting_device() -> str:
    """Use CUDA when both PyTorch and torchvision's deformable convolution support it."""
    import torch
    from torchvision import ops

    if not torch.cuda.is_available():
        return "cpu"
    # torchvision can have a CPU-only wheel alongside a CUDA torch (the Windows setup).
    # Probe the installed kernel using the same precision as inference. A backend missing
    # this operator raises NotImplementedError without poisoning the CUDA context.
    try:
        with torch.inference_mode():
            tile = torch.ones(1, 1, 2, 2, device="cuda", dtype=torch.float16)
            offsets = tile.new_zeros((1, 2, 2, 2))
            ops.deform_conv2d(tile, offsets, tile.new_ones((1, 1, 1, 1)), mask=tile).cpu()
    except (NotImplementedError, torch.cuda.OutOfMemoryError):
        return "cpu"
    return "cuda"


def create_masker(
    model: str, *, cache: HubCache | None = None, cpu_only: bool = False
) -> PortraitMasker:
    """Load the pinned local checkpoint. No pretrained backbone or remote code is fetched."""
    if model != CUTOUT_MODEL:
        raise ValueError(f"unknown cutout model {model!r}")
    prepare_environment()
    cache = cache or HubCache(hub_cache_root())
    if not cache.has(CUTOUT_FILE):
        raise FileNotFoundError(
            f"Background removal weights missing or invalid. Run kitshot models "
            f"--model {CUTOUT_MODEL} --download."
        )
    from safetensors.torch import load_file

    from kitshot.render._birefnet import BiRefNetLiteMatting

    device = "cpu" if cpu_only else _matting_device()
    network = BiRefNetLiteMatting()
    network.load_state_dict(
        load_file(str(cache.pinned_path(CUTOUT_FILE)), device="cpu"), strict=True
    )
    if device == "cuda":
        network.half()
    return PortraitMasker(network.eval(), device)


def _custom_mask() -> int:
    """One local CPU matte on binary pipes. The web process can run alongside the GPU worker."""
    prepare_environment()
    import io
    import os
    import sys

    from PIL import Image

    if os.name == "nt":
        import msvcrt

        msvcrt.setmode(sys.stdin.fileno(), os.O_BINARY)
        msvcrt.setmode(sys.stdout.fileno(), os.O_BINARY)
    data = sys.stdin.buffer.read()
    try:
        masker = create_masker(CUTOUT_MODEL, cpu_only=True)
    except (FileNotFoundError, ImportError):
        return 2
    with Image.open(io.BytesIO(data), formats=("PNG",)) as source:
        mask = masker(source)
    output = io.BytesIO()
    mask.save(output, format="PNG")
    sys.stdout.buffer.write(output.getvalue())
    return 0


if __name__ == "__main__":
    raise SystemExit(_custom_mask())
