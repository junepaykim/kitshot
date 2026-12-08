"""Model, gender and framing determine each portrait's prompt and guidance."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core import woman_photo
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import (
    PHOTO_NEGATIVE,
    anime_prompt,
    outfit_sentence,
    photo_prompt,
    prop_sentence,
)
from kitshot.core.man_traits import HAIR_COLOUR as MAN_HAIR_COLOUR
from kitshot.core.man_traits import ManSheet, drawn, sample_man_sheet
from kitshot.core.prompt import build_prompt
from kitshot.core.settings_values import IMAGE_MODELS, MODEL_CHOICES, MyClubSettings, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, HAIR_FAMILIES, Backdrop, Pose
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import CharacterSheet, sample_sheet
from kitshot.core.wardrobe import HELD_PROPS, dress, outfit_for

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
            assert result.positive.startswith("1girl, safe, solo, ")
            assert "brown hair, russet auburn hair" in result.positive
            assert "dark-skinned female" not in result.positive


@pytest.mark.parametrize("model", MODEL_CHOICES)
@pytest.mark.parametrize("gender", ["man", "woman"])
@pytest.mark.parametrize("prop", ["microphone", "lanyard"])
def test_studio_prompt_replaces_only_clothes_and_props(model, gender, prop):
    home = Kit(shirt=("white", "navy"))
    args = (home, "manager", 42, 1234, 1)
    ordinary = outfit_for(*args)
    assert outfit_for(*args, custom="") == ordinary
    custom = outfit_for(*args, custom="{club} 옷, {accent} 단추 {literal}.")
    assert custom.rank_tags() == {} and ordinary.rank_tags()
    assert "custom" in custom.describe()
    wear = dress(home, ordinary.role, ordinary.look, prop, ordinary.tone)
    auto = prompt(model, gender, wear=wear, framing="varied")
    actual = prompt(model, gender, wear=replace(wear, custom=custom.custom), framing="varied")
    assert actual.negative == auto.negative
    expected = "white 옷, navy blue 단추 {literal}."
    if IMAGE_MODELS[model].photo:
        clothes = outfit_sentence(wear, woman=gender == "woman")
        positive = auto.positive.replace(clothes, expected.removesuffix("."))
        if prop in HELD_PROPS:
            positive = positive.replace(" " + prop_sentence(prop, woman=gender == "woman"), "")
        assert "fully clothed" in positive
    else:
        positive = auto.positive.replace(wear.words(), expected)
    assert actual.positive == positive
    assert actual.positive.count("옷") == 1


@pytest.mark.parametrize("staff", [True, False])
def test_gender_override_wins_over_global_setting_and_save(staff):
    style = StyleSettings("realvis")
    assert style.portrait_gender(staff_or_media=staff, female=False, override="woman") == "woman"
    assert style.portrait_gender(staff_or_media=staff, female=True, override="man") == "man"
    for override in (None, "unknown"):
        assert (
            style.portrait_gender(staff_or_media=staff, female=True, override=override) == "woman"
        )


@pytest.mark.parametrize("model_key", [*MODEL_CHOICES, "illustrated_prose"])
@pytest.mark.parametrize("gender", ["woman", "man"])
def test_v2_capability_dialects_preserve_every_wardrobe_role(model_key, gender):
    from kitshot.core.settings_values import ImageModel
    from kitshot.core.shoot import ResolvedShot
    from kitshot.core.wardrobe import ROLES

    spec = (
        ImageModel("Illustrated prose", "fixture", False, True, True, dialect="sentences")
        if model_key == "illustrated_prose"
        else IMAGE_MODELS[model_key]
    )
    sheet = sample_sheet("dialects", 121, 1, palette_mode="free")
    man = sample_man_sheet("dialects", 121, 1, palette_mode="free")
    roles = {"player": KIT, "goalkeeper": replace(KIT, goalkeeper=True, gloves="blue")}
    roles.update({role: dress(KIT, role, next(iter(bank.looks))) for role, bank in ROLES.items()})
    for role, wear in roles.items():
        shot = ResolvedShot("bust", "side", "above", "three_quarter")
        result = portrait_prompt(
            spec,
            gender,
            sheet=sheet,
            man=man,
            wording="W02",
            age=17,
            wear=wear,
            pose="",
            shot=shot,
            framing="varied",
            backdrop=BACKDROP,
        )
        assert result is not None
        words = result.positive
        assert bool(result.negative) is spec.negative
        assert "looking at viewer" not in words and "Pose:" not in words
        if spec.dialect == "tags" and not spec.photo:
            # Role nouns are prose to Danbooru ("football", "staff"): the wear carries the role.
            assert "football" not in words and "staff member" not in words
        else:
            # A player is an athlete; a keeper's jersey says goalkeeper (FEAT-017).
            expected = {"medical": "physiotherapist", "player": "athlete"}.get(role, role)
            assert expected in words
        if spec.dialect == "tags":
            assert words.startswith("1boy, safe, solo" if gender == "man" else "1girl, safe, solo")
            assert "safe" in words and ("teenage" if gender == "man" else "young girl") in words
            assert "looking to the side" in words and "chest up" in words
            assert (
                "soccer uniform" if role in ("player", "goalkeeper") else "long sleeves"
            ) in words
            assert "nsfw" in result.negative
        else:
            assert ("photograph" if spec.photo else "illustration") in words
            assert "17-year-old" in words and "fully clothed" in words and "only person" in words
            assert "just off camera" in words and "mid-chest" in words
            if not spec.photo:
                assert "realistic photo" not in words and "illustration" not in result.negative
        # Bound clause growth for every role, independently of availability of model tokenizers.
        assert len(words.split()) <= (140 if spec.dialect == "tags" else 220)
