"""Model, gender and framing determine each portrait's prompt and guidance."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core import woman_photo
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import PHOTO_NEGATIVE, anime_prompt, photo_prompt
from kitshot.core.man_traits import HAIR_COLOUR as MAN_HAIR_COLOUR
from kitshot.core.man_traits import ManSheet, drawn, sample_man_sheet
from kitshot.core.prompt import build_prompt
from kitshot.core.settings_values import IMAGE_MODELS, MODEL_CHOICES, MyClubSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, HAIR_FAMILIES, Backdrop, Pose
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import CharacterSheet, sample_sheet

SHEET = sample_sheet("career", 7, 1, height_cm=180, strength=12)
MAN = sample_man_sheet("career", 7, 1, nation=765)
KIT = Kit(shirt=("red", "white"), pattern="stripes", shorts="black")
POSE = Pose("crossed")
BACKDROP = Backdrop("gradient", ("blue",))
MY_CLUB = MyClubSettings(frozenset({"freckles"}), round_eyes=1.0)


def prompt(model: str, gender: str, **kw: object):
    args: dict[str, object] = {
        "sheet": SHEET,
        "man": MAN,
        "wording": "W07",
        "age": 27,
        "wear": KIT,
        "pose": POSE,
        "backdrop": BACKDROP,
        "my_club": None,
    }
    args.update(kw)
    return portrait_prompt(model, gender, **args)  # type: ignore[arg-type]


def test_the_choices_are_the_models() -> None:
    assert MODEL_CHOICES == ("realvis", "zimage_turbo", "animagine")  # Settings' order
    assert [m for m in MODEL_CHOICES if IMAGE_MODELS[m].photo] == ["realvis", "zimage_turbo"]
    assert [m for m in MODEL_CHOICES if not IMAGE_MODELS[m].reference] == ["zimage_turbo"]
    assert [m for m in MODEL_CHOICES if not IMAGE_MODELS[m].negative] == ["zimage_turbo"]


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("gender", ["man", "woman"])
def test_extra_reaches_every_selected_model_and_gender(model: str, gender: str) -> None:
    base = prompt(model, gender)
    assert base is not None and base == prompt(model, gender, extra="")
    result = prompt(model, gender, extra="은빛 단추")
    assert result is not None
    segment = "은빛 단추. " if IMAGE_MODELS[model].photo else "은빛 단추, "
    assert result.positive.count(segment) == 1
    assert result.positive.replace(segment, "") == base.positive
    assert result.negative == base.negative


@pytest.mark.parametrize("my_club", [None, MY_CLUB])
@pytest.mark.parametrize("framing", ["face", "varied"])
def test_a_woman_is_drawn_from_her_sheet_on_every_model(
    my_club: MyClubSettings | None, framing: str
) -> None:
    """Animagine draws her age wording in tags; a photo model her age in years in sentences
    (woman_photo.py; user, 2026-12-01). Her sheet and my club's rules apply on both."""
    anime = build_prompt(SHEET, "W07", KIT, POSE, my_club, backdrop=BACKDROP, framing=framing)
    assert prompt("animagine", "woman", my_club=my_club, framing=framing, man=None) == anime
    photo = woman_photo.photo_prompt(
        SHEET, 27, KIT, my_club=my_club, backdrop=BACKDROP, framing=framing, pose=POSE
    )
    assert prompt("realvis", "woman", my_club=my_club, framing=framing, man=None) == photo
    turbo = prompt("zimage_turbo", "woman", my_club=my_club, framing=framing, man=None)
    assert turbo is not None and turbo.positive == photo.positive and turbo.negative == ""
    assert "27-year-old woman" in photo.positive
    # The wording is her age band only on a photo model.
    assert prompt("realvis", "woman", wording="W02", framing=framing, my_club=my_club) == photo


def test_a_woman_without_an_age_has_no_photo_prompt() -> None:
    for model in MODEL_CHOICES:
        result = prompt(model, "woman", age=None)
        assert (result is None) == IMAGE_MODELS[model].photo


@pytest.mark.parametrize("framing", ["face", "varied"])
def test_a_man_is_drawn_from_his_sheet_at_his_age(framing: str) -> None:
    assert prompt("animagine", "man", framing=framing) == anime_prompt(
        MAN, 27, KIT, POSE, backdrop=BACKDROP, framing=framing
    )
    photo = photo_prompt(MAN, 27, KIT, backdrop=BACKDROP, pose=POSE, framing=framing)
    assert prompt("realvis", "man", framing=framing) == photo and photo.negative == PHOTO_NEGATIVE
    turbo = prompt("zimage_turbo", "man", framing=framing)
    assert turbo is not None and turbo.positive == photo.positive and turbo.negative == ""
    assert "27-year-old" in photo.positive
    older = prompt("realvis", "man", age=28, framing=framing)
    assert older is not None and "28-year-old" in older.positive
    assert prompt("realvis", "man", wording="W09", framing=framing) == photo
    for model in MODEL_CHOICES:
        assert prompt(model, "man", my_club=MY_CLUB, framing=framing) == prompt(
            model, "man", framing=framing
        )


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("gender", ["woman", "man"])
def test_default_headshot_and_varied_portrait_show_the_selected_framing(
    model: str, gender: str
) -> None:
    headshot = prompt(model, gender)
    varied = prompt(model, gender, framing="varied")
    assert headshot == prompt(model, gender, framing="face")
    assert headshot is not None and varied is not None
    assert "head and shoulders" in headshot.positive and "crossed arms" not in headshot.positive
    assert "head and shoulders" not in varied.positive and "crossed arms" in varied.positive
    assert "standing" in varied.positive
    with pytest.raises(ValueError, match="unknown portrait framing"):
        prompt(model, gender, framing="other")


def test_a_man_without_an_age_has_no_prompt() -> None:
    for model in MODEL_CHOICES:
        assert prompt(model, "man", age=None) is None
    with pytest.raises(ValueError, match="needs his sheet"):
        prompt("realvis", "man", man=None)
    with pytest.raises(ValueError, match="no gender"):
        prompt("realvis", "other")
    with pytest.raises(KeyError):
        prompt("flux", "woman")


def test_the_backdrop_keeps_clear_of_the_hair_drawn() -> None:
    assert shoot_hair(SHEET, None, 30) == SHEET.hair_colour
    man = ManSheet(
        look="northern european",
        skin="fair",
        hair_colour="blond",
        hair_style="side parting",
        facial_hair="none",
        eye_colour="blue",
        expression="cheerful",
        greying_from=40,
        glasses=False,
        base_seed=1,
    )
    assert shoot_hair(SHEET, man, 30) == shoot_hair(SHEET, man, None) == "blond"
    assert shoot_hair(SHEET, man, 52) == drawn(man, 52).hair_colour == "grey"
    shaved = replace(man, hair_style="shaved")
    assert shoot_hair(SHEET, shaved, 30) == ""
    assert set(MAN_HAIR_COLOUR) <= set(HAIR_FAMILIES)
    assert DEFAULT_BACKDROP.kind == "plain"


def test_the_same_inputs_give_the_same_prompt() -> None:
    again = sample_man_sheet("career", 7, 1, nation=765)
    assert again == MAN
    for model in MODEL_CHOICES:
        for gender in ("woman", "man"):
            assert prompt(model, gender) == prompt(model, gender, man=again)
    assert isinstance(SHEET, CharacterSheet)


def test_womens_fm_shades_use_the_selected_models_colour_words() -> None:
    sheet = replace(SHEET, hair_colour="red", hair_shade="russet auburn", skin="dark", skin_tone=12)
    for model in MODEL_CHOICES:
        result = prompt(model, "woman", sheet=sheet)
        assert result is not None
        assert "medium warm brown skin" in result.positive
        assert bool(result.negative) == IMAGE_MODELS[model].negative
        if IMAGE_MODELS[model].photo:
            assert result.positive.startswith(
                "Professional studio headshot photograph of a 27-year-old dark-skinned woman, "
            )
            assert "She has medium warm brown skin, " in result.positive
            assert "russet auburn hair" in result.positive and "brown hair" not in result.positive
        else:
            assert result.positive.startswith("1girl, solo, safe, ")
            assert "brown hair, russet auburn hair" in result.positive
            assert "dark-skinned female" not in result.positive
