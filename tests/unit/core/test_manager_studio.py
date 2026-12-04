"""Studio presets and free text are independent of the seeded portrait sheets."""

import json
from dataclasses import replace

import pytest

from kitshot.core import man_traits, traits, wardrobe
from kitshot.core.manager_studio import (
    MAN_HAIR_STYLES,
    OUTFITS,
    TEXT_LIMIT,
    WOMAN_HAIR_STYLES,
    StudioLook,
    apply_to_man_sheet,
    apply_to_sheet,
)


def test_choices_follow_the_wardrobe_and_sheet_vocabularies() -> None:
    assert OUTFITS == tuple(
        dict.fromkeys((*wardrobe.ROLES["manager"].looks, *wardrobe.ROLES["director"].looks))
    )
    assert MAN_HAIR_STYLES == tuple(man_traits.HAIR_STYLE)
    assert WOMAN_HAIR_STYLES == tuple(traits.HAIR_STYLE)


def test_form_and_stored_look_round_trip() -> None:
    look = StudioLook.parse(
        {
            "outfit": "three-piece suit",
            "glasses": "off",
            "facial_hair": "none",
            "hair_style": "swept back",
            "expression": "serious",
            "text": "  웃는\r\n\t감독님\x00  (파란색:1.2), 👩‍💻!  ",
            "future_field": "ignore",
        }
    )
    assert look == StudioLook(
        "three-piece suit",
        False,
        "none",
        "swept back",
        "serious",
        "웃는 감독님 (파란색:1.2), 👩‍💻!",
    )
    assert not look.is_empty
    assert look.text in look.describe()
    keys = list(json.loads(look.to_json()))
    assert keys == sorted(("outfit", "glasses", "facial_hair", "hair_style", "expression", "text"))
    assert StudioLook.from_json(look.to_json()) == look


def test_missing_and_obsolete_presets_leave_the_draw_in_place() -> None:
    invalid = {
        "outfit": "lab coat and tie",
        "hair_style": [],
        "glasses": 1,
        "text": 3,
        "expression": "auto",
        "facial_hair": "",
        "future": "value",
    }
    assert StudioLook.parse(invalid).is_empty
    assert StudioLook.from_json(json.dumps(invalid)).to_json() == "{}"
    surviving = StudioLook.from_json(json.dumps({**invalid, "expression": "shy", "glasses": False}))
    assert surviving == StudioLook(expression="shy", glasses=False)
    assert surviving.to_json() == '{"expression": "shy", "glasses": false}'
    assert StudioLook.parse({"glasses": "auto", "text": "auto"}) == StudioLook(text="auto")


@pytest.mark.parametrize(
    ("value", "expected"), [("on", True), ("false", False), (True, True), ("unknown", None)]
)
def test_glasses_form_choices(value: object, expected: bool | None) -> None:
    assert StudioLook.parse({"glasses": value}).glasses is expected


def test_text_is_limited_after_normalization() -> None:
    look = StudioLook.parse({"text": " \n" + "가" * (TEXT_LIMIT - 2) + "\x85 \t나다"})
    assert look.text == "가" * 298 + " 나"
    assert len(look.text) == TEXT_LIMIT == 300
    assert StudioLook.from_json(look.to_json()) == look
    assert StudioLook(text="\t\x1f\n").is_empty


@pytest.mark.parametrize("glasses", [False, True])
def test_man_sheet_overrides_preserve_age_rules_and_other_traits(glasses: bool) -> None:
    sheet = replace(man_traits.sample_man_sheet("club", 7, 1), glasses=not glasses)
    look = StudioLook(
        glasses=glasses, facial_hair="full beard", hair_style="shaved", expression="serious"
    )
    effective = apply_to_man_sheet(sheet, look)
    assert effective == replace(
        sheet, glasses=glasses, facial_hair="full beard", hair_style="shaved", expression="serious"
    )
    assert man_traits.drawn(effective, 17).facial_hair == "none"
    assert man_traits.drawn(effective, 20).facial_hair == "stubble"
    assert man_traits.drawn(effective, 21).facial_hair == "full beard"
    assert apply_to_man_sheet(sheet, StudioLook(hair_style="braid")) == sheet
    assert apply_to_man_sheet(sheet, StudioLook.from_json(look.to_json())) == effective


@pytest.mark.parametrize(
    ("before", "glasses", "after"),
    [
        ("ribbon", True, "glasses"),
        ("glasses", False, "none"),
        ("clip", False, "clip"),
        ("glasses", None, "glasses"),
    ],
)
def test_woman_sheet_overrides_preserve_other_traits(
    before: str, glasses: bool | None, after: str
) -> None:
    sheet = replace(traits.sample_sheet("club", 7, 1), accessory=before)
    look = StudioLook(glasses=glasses, hair_style="braid", expression="shy", facial_hair="goatee")
    assert apply_to_sheet(sheet, look) == replace(
        sheet, accessory=after, hair_style="braid", expression="shy"
    )
    assert apply_to_sheet(sheet, StudioLook(hair_style="shaved")) == sheet
