"""Synthetic BiRefNet masks and network-input geometry."""

import pytest
from PIL import Image, ImageDraw

from kitshot.render.framing import CoarseMasker, analyze


def silhouette(width=172, top=48, *, notch=False, arm=False):
    mask = Image.new("L", (512, 512))
    draw = ImageDraw.Draw(mask)
    left = (512 - width) // 2
    draw.rectangle((left, top, left + width - 1, top + 125), fill=255)
    draw.rectangle((60, top + 132, 451, 511), fill=255)
    if notch:
        draw.rectangle((238, top, 273, top + 90), fill=0)
    if arm:
        draw.rectangle((35, top + 10, 70, top + 150), fill=255)
    return mask


@pytest.mark.parametrize(
    "width,top,passes",
    [
        (118, 8, True),
        (256, 143, True),
        (117, 48, False),
        (257, 48, False),
        (172, 7, False),
        (172, 144, False),
    ],
)
def test_mask_limits(width, top, passes):
    measured = analyze(silhouette(width, top), (768, 1024))
    assert measured.head_top == top / 512
    assert measured.head_width == width / 512
    assert (not measured.failures()) is passes


@pytest.mark.parametrize("size", [(768, 1024), (768, 768)])
@pytest.mark.parametrize("width,passes", [(118, True), (256, True), (270, False)])
def test_rounded_head_width_is_measured_below_the_crown(size, width, passes):
    mask = Image.new("L", (512, 512))
    top, left = 50, (512 - width) // 2
    height = round(width * size[0] / size[1] * 1.4)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((left, top, left + width - 1, top + height), fill=255)
    draw.rectangle((210, top + height - 5, 300, top + height + 20), fill=255)
    draw.rectangle((45, top + height + 20, 466, 511), fill=255)
    result = analyze(mask, size)
    assert result.head_width == pytest.approx(width / 512, abs=0.005)
    assert (not result.failures()) is passes


def test_notched_crown_and_lateral_arm():
    clean = analyze(silhouette(notch=True), (768, 1024))
    assert not clean.failures()
    assert clean.crop_box is not None
    x0, y0, x1, y1 = clean.crop_box
    assert x1 - x0 == y1 - y0
    assert 0.40 <= (172 * 768 / 512) / (x1 - x0) <= 0.42
    assert (96 - y0) / (y1 - y0) == pytest.approx(0.06, abs=0.002)
    raised = analyze(silhouette(notch=True, arm=True), (768, 1024))
    assert raised.raised_arm
    assert raised.failures() == ["raised arm in lateral foreground"]


@pytest.mark.parametrize("value", [0, 255])
def test_invalid_mask(value):
    assert analyze(Image.new("L", (512, 512), value), (512, 512)).failures()


def test_network_receives_512_square_tensor():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")

    def network(tensor):
        assert tensor.shape == (1, 3, 512, 512)
        return torch.zeros((1, 1, 128, 128))

    mask = CoarseMasker(network)(Image.new("RGB", (896, 1152)))
    assert mask.size == (512, 512)
    assert mask.getextrema() == (128, 128)
