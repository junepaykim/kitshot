"""Coarse foreground framing for Classic Gunzo match photos."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from kitshot.render.cutout import PortraitMasker
from kitshot.render.picture import Box

if TYPE_CHECKING:
    from PIL.Image import Image

COARSE_SIZE = 512


class CoarseMasker(PortraitMasker):
    """Reuse the local matting adapter's inference and offload lifecycle at 512 square."""

    def _predict(self, image: Image) -> Image:
        import torch
        from torchvision.transforms import functional as pixels

        resized = pixels.resize(image.convert("RGB"), [COARSE_SIZE, COARSE_SIZE])
        tensor = pixels.normalize(
            pixels.to_tensor(resized), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
        )
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        logits = self.network(tensor.unsqueeze(0).to(self.device, dtype))
        if logits.ndim != 4 or logits.shape[:2] != (1, 1):
            raise ValueError(f"invalid matting output shape {tuple(logits.shape)}")
        alpha = logits.float().sigmoid()
        alpha = torch.nn.functional.interpolate(
            alpha, size=(COARSE_SIZE, COARSE_SIZE), mode="bilinear", align_corners=False
        )
        if not torch.isfinite(alpha).all():
            raise ValueError("matting model returned a non-finite mask")
        return pixels.to_pil_image(alpha[0, 0].mul(255).round().to(torch.uint8).cpu())


def create_coarse_masker() -> CoarseMasker:
    from kitshot.core.settings_values import CUTOUT_MODEL
    from kitshot.render.cutout import create_masker

    # CPU matting avoids competing with the resident diffusion model and tagger for VRAM.
    masker = create_masker(CUTOUT_MODEL, cpu_only=True)
    return CoarseMasker(masker.network, masker.device)


@dataclass(frozen=True, slots=True)
class Framing:
    head_top: float | None
    head_width: float | None = None
    raised_arm: bool = False
    crop_box: Box | None = None

    def failures(self) -> list[str]:
        if self.head_top is None:
            return ["no head found in foreground mask"]
        failures = []
        if not 0.015 <= self.head_top <= 0.28:
            failures.append(f"headroom outside match range ({self.head_top:.1%})")
        if self.head_width is None or not 0.23 <= self.head_width <= 0.50:
            failures.append(f"head width outside match range ({self.head_width or 0:.1%})")
        if self.raised_arm:
            failures.append("raised arm in lateral foreground")
        return failures


def analyze(mask: Image, size: tuple[int, int]) -> Framing:
    """Measure the central head silhouette and look for high foreground outside it.

    The square network grid stretches both axes independently. Convert the measured
    contour to the master coordinates before calculating the square card crop.
    """
    from kitshot.render.card import head_normalized_crop

    n = COARSE_SIZE
    binary = mask.convert("L").resize((n, n)).point([0] * 128 + [1] * 128).tobytes()
    foreground = [binary[y : y + n] for y in range(0, len(binary), n)]
    top = next(
        (
            y
            for y, row in enumerate(foreground)
            if row[n // 4 : 3 * n // 4].count(1) >= round(n * 0.02)
        ),
        None,
    )
    if top is None or binary.count(0) == 0:
        return Framing(None)
    # Measure deeper into wider heads. A fixed shallow strip underestimates the
    # width of a rounded crown, especially on large square headshots.
    aspect = size[0] / size[1]
    head_band = max(1, round(n * 0.24 * aspect))
    spans = _head_spans(foreground[top : top + head_band])
    if not spans:
        return Framing(top / n)
    left, right = _stable_span(spans)
    deeper_band = round((right - left) * aspect * 0.85)
    if deeper_band > head_band:
        left, right = _stable_span(_head_spans(foreground[top : top + deeper_band]))
    width = (right - left) / n
    # Outer bands use the measured contour plus clearance for loose hair. Consider
    # foreground at crown/face height only, before shoulders normally broaden.
    margin = round(n * 0.05)
    face_depth = round((right - left) * size[0] / size[1] * 0.65)
    upper = foreground[: min(n, top + face_depth)]
    outer_left = min(round(n * 0.22), max(0, left - margin))
    outer_right = max(round(n * 0.78), min(n, right + margin))
    raised = any(
        sum(row[band].count(1) >= round(n * 0.035) for row in upper) >= round(n * 0.025)
        for band in (slice(0, outer_left), slice(outer_right, n))
    )
    w, h = size
    head_box = (
        round(left * w / n),
        round(top * h / n),
        round(right * w / n),
        min(h, max(round(top * h / n) + 1, round(top * h / n + width * w * 1.4))),
    )
    crop = None
    if head_box[0] < head_box[2] and head_box[1] < head_box[3]:
        crop = head_normalized_crop(size, head_box)
    return Framing(top / n, width, bool(raised), crop)


def _head_spans(rows: list[bytes]) -> list[tuple[int, int]]:
    """Trace the central silhouette, bridging small gaps within the hair."""
    n = COARSE_SIZE
    spans = []
    for row in rows:
        xs = [x for x, value in enumerate(row) if value]
        if not xs:
            if spans:
                break
            continue
        runs = []
        left = prev = xs[0]
        for x in xs[1:]:
            # A deep central hair part may exceed the usual small gap, while
            # separate foreground in the outer bands must stay separate.
            central_gap = prev >= n * 0.30 and x <= n * 0.70
            gap = round(n * (0.08 if central_gap else 0.035))
            if x - prev > gap:
                runs.append((left, prev + 1))
                left = x
            prev = x
        runs.append((left, prev + 1))
        span = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - n / 2))
        if span[1] <= n // 4 or span[0] >= 3 * n // 4:
            break
        spans.append(span)
    return spans


def _stable_span(spans: list[tuple[int, int]]) -> tuple[int, int]:
    """Use a broad, stable part of the head, suppressing isolated wide rows."""
    spans.sort(key=lambda span: span[1] - span[0])
    return spans[min(len(spans) - 1, int(len(spans) * 0.85))]
