"""A person's 건조폼 card: their name and their current club's colours (FEAT-006)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from kitshot.core.card import CARD_RGB, NEUTRAL, CardSpec, CardStyle
from kitshot.core.kit_values import ClubKits, Kit, KitError, KitTable
from kitshot.pipeline import cards
from kitshot.pipeline.cards import card_kits, card_spec

RED = ClubKits(Kit(("red", "white")), Kit(("green",), goalkeeper=True))
GREY = ClubKits(Kit(("grey",)), Kit(("grey",), goalkeeper=True))
KITS = KitTable(clubs={5: RED}, fallback=GREY)


@pytest.mark.parametrize(
    ("club", "kits", "colours"),
    [
        (5, KITS, (CARD_RGB["red"], CARD_RGB["white"])),
        (6, KITS, NEUTRAL),  # only the fallback kit
        (None, KITS, NEUTRAL),
        (5, None, NEUTRAL),  # kits that could not be read
    ],
)
def test_card_spec_takes_the_home_colours_of_a_known_club(
    club: int | None, kits: KitTable | None, colours: tuple
) -> None:
    assert card_spec("Name", club, kits, published_background="gunzo:0123456789abcdef") == CardSpec(
        "Name", *colours
    )
    assert card_spec(None, club, kits).name == ""


def test_card_kits_are_read_once_and_give_neutral_frames_when_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = card_kits(tmp_path, None)
    assert first is not None and card_kits(tmp_path, None) is first

    def broken(data_dir: Path, install_dir: Path | None) -> KitTable:
        raise KitError("bad kit table")

    monkeypatch.setattr(cards, "current_kits", broken)
    assert card_kits(tmp_path, None) is None


@pytest.mark.parametrize("background", [None, "studio", "cutout", "gunzo:0123456789abcdef"])
def test_classic_draw_provenance_overrides_background(background, tmp_path):
    master = tmp_path / "master.png"
    Image.new("RGB", (100, 140)).save(master)
    render = json.dumps(
        {"card_style": "classic", "crop_box": [12, 8, 92, 88], "prompt_mode": "white_studio"}
    )
    assert card_spec(
        "Name", 5, KITS, published_background=background, render=render, master=master
    ) == CardSpec(
        "Name", *NEUTRAL, style=CardStyle.CLASSIC, crop_box=(12, 8, 92, 88), white_studio=True
    )


def test_selected_crop_uses_matching_master_or_valid_mask(tmp_path, monkeypatch):
    from kitshot.render import framing

    master = tmp_path / "masters" / "v001-pick-a0c1.png"
    master.parent.mkdir()
    Image.new("RGB", (100, 140)).save(master)
    mask = tmp_path / "mask.png"
    matte = Image.new("L", (100, 140))
    ImageDraw.Draw(matte).ellipse((35, 10, 65, 50), fill=255)
    ImageDraw.Draw(matte).rectangle((18, 45, 82, 139), fill=255)
    matte.save(mask)
    expected = framing.analyze(matte, (100, 140))
    assert not expected.failures() and expected.crop_box is not None
    render = {
        "card_style": "classic",
        "crop_box": [0, 0, 70, 70],
        "selected_appearance": {
            "master_path": "masters/v001.png",
            "card": {"style": "classic", "crop_box": [0, 0, 80, 80]},
        },
    }

    def spec(mask_path=mask):
        return card_spec("Name", 5, KITS, master=master, mask=mask_path, render=json.dumps(render))

    assert spec(None).crop_box is None
    assert spec().crop_box == expected.crop_box
    with monkeypatch.context() as patch:
        patch.setattr(framing, "analyze", lambda *_: pytest.fail("repeated mask analysis"))
        assert spec().crop_box == expected.crop_box
    mask.write_bytes(b"invalid matte")
    assert spec().crop_box is None
    render["selected_appearance"]["master_path"] = "masters/v001-pick-a0c1.png"
    assert spec().crop_box == (0, 0, 80, 80)
    render["selected_appearance"]["card"]["crop_box"] = [0, 0, 110, 110]
    assert spec().crop_box is None


def test_classic_recipe_restores_crop_and_scrim_without_draw_metadata(tmp_path):
    master = tmp_path / "masters" / "v001.png"
    master.parent.mkdir()
    Image.new("RGB", (100, 140)).save(master)
    render = json.dumps(
        {
            "selected_appearance": {
                "master_path": "masters/v001.png",
                "card": {"style": "classic", "crop_box": [12, 8, 92, 88], "white_studio": True},
            }
        }
    )
    assert card_spec(
        "Name",
        5,
        KITS,
        published_background="gunzo:0123456789abcdef",
        render=render,
        master=master,
    ) == CardSpec(
        "Name", *NEUTRAL, style=CardStyle.CLASSIC, crop_box=(12, 8, 92, 88), white_studio=True
    )
