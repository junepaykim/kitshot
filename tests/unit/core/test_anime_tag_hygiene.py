"""Animagine tag prompts carry Danbooru tags, not prose or colliding words (audit phase 1)."""

from __future__ import annotations

from dataclasses import replace

import pytest

from kitshot.core.hair_catalog import BASE_CUTS
from kitshot.core.kit_values import COLOURS, Kit
from kitshot.core.man_prompt import anime_prompt, photo_prompt
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.prompt import build_prompt, skin_tags
from kitshot.core.shoot import LOOKS, KitLook, ResolvedShot
from kitshot.core.traits import EYE_SHAPES_V2, CharacterSheet
from kitshot.core.wardrobe import track_jacket_words

HOME = Kit(("red", "white", "blue"), "stripes", shorts="black")
SHOT = ResolvedShot("upper", gaze="side")


def _terms(positive: str) -> list[str]:
    return positive.split(", ")


@pytest.mark.parametrize("mode", ["faithful", "stylized"])
@pytest.mark.parametrize("shape", ["jitome", "tsurime", "tareme", "half-closed"])
def test_grounded_man_eye_shape_is_a_tag_not_a_photo_sentence(mode: str, shape: str) -> None:
    man = sample_man_sheet("hygiene", 3, 1, palette_mode=mode)
    appearance = replace(
        man.appearance, eye_shape=shape, sanpaku=True, iris_effect="gradient", pupil_shape="slit"
    )
    man = replace(man, appearance=appearance)
    terms = _terms(anime_prompt(man, 32, HOME, SHOT).positive)
    outline = EYE_SHAPES_V2[shape]
    assert outline.tag in terms
    assert outline.photo not in ", ".join(terms)
    for prose in ("sliver of white", "round pupils", "iris gradient", "limbal"):
        assert all(prose not in term for term in terms)
    assert ("sanpaku" in terms) is (shape in ("jitome", "tsurime"))
    # The photo sentence model keeps its grounded natural wording.
    assert outline.photo in photo_prompt(man, 32, HOME, shot=SHOT).positive


def test_tag_prompts_name_no_football_role_and_put_the_rating_second() -> None:
    man = sample_man_sheet("hygiene", 4, 1)
    tags = anime_prompt(man, 30, HOME, SHOT).positive
    assert tags.startswith("1boy, safe, solo, male focus, ")
    assert "football" not in tags
    # Sentence models drew American football or rugby for "football" (FEAT-016) and famous
    # players for "soccer player" (FEAT-017): a player is an athlete in a sports shirt.
    sentences = photo_prompt(man, 30, HOME, shot=SHOT).positive
    assert "football" not in sentences and "soccer player" not in sentences
    assert "male athlete" in sentences and "sports shirt" in sentences


def test_three_colour_kits_bind_every_colour_to_a_garment() -> None:
    assert HOME.shirt_words() == "vertical-striped shirt, red shirt, white shirt, blue shirt"
    assert not {"red", "white", "blue"}.intersection(_terms(HOME.words(crop="upper")))
    jacket = Kit(("navy", "white", "red"), "sash")
    assert jacket.shirt_words() == "navy blue shirt, white and red diagonal sash"


def test_wolf_cut_keeps_its_layers_without_the_word_wolf() -> None:
    # "wolf" pulls wolf ears on Danbooru models; the cut stays shaggy and layered.
    assert BASE_CUTS["wolf cut"].words.tags == "medium hair, messy hair, layered hair"
    assert BASE_CUTS["slicked back"].words.tags == "hair slicked back, short hair"


def test_tan_skin_adds_the_tanlines_negative() -> None:
    _, tan_negative = skin_tags(10, "stylized")
    assert "tanlines" in tan_negative.split(", ")
    _, light_negative = skin_tags(4, "stylized")
    assert "tanlines" not in light_negative


@pytest.mark.parametrize(
    "colour,shade,family",
    [
        ("brown", "bittersweet chocolate brown", "brown hair"),
        ("black", "blue-black", "black hair"),
        ("silver", "pewter grey", "grey hair"),
        ("blonde", "honey blonde", "blonde hair"),
    ],
)
def test_legacy_woman_shade_keeps_a_danbooru_family_anchor(
    colour: str, shade: str, family: str
) -> None:
    sheet = CharacterSheet(
        hair_colour=colour,
        hair_style="long",
        fringe="blunt",
        eye_colour="brown",
        eye_shape="gentle",
        skin="fair",
        height="average",
        build="average",
        accessory="none",
        mark="none",
        expression="cheerful",
        base_seed=11,
        hair_shade=shade,
    )
    terms = _terms(build_prompt(sheet, "W07", HOME, "v").positive)
    assert family in terms and f"{shade} hair" in terms


@pytest.mark.parametrize("trim", COLOURS)
@pytest.mark.parametrize("goalkeeper", [False, True])
def test_kit_trim_is_one_tag_on_the_outer_garment(trim: str, goalkeeper: bool) -> None:
    kit = Kit(("white",), trim=trim, goalkeeper=goalkeeper)
    colour = COLOURS[trim].words
    tag = f"{colour} trim"
    for words in (kit.shirt_words(), kit.jacket_words(), kit.words(), track_jacket_words(kit)):
        assert _terms(words).count(tag) == 1
        assert f"{colour} collar" not in _terms(words)
    for look in LOOKS:
        tags = _terms(KitLook(kit, look).words())
        assert tags.count(tag) == 1
        assert f"{colour} collar" not in tags
        if look in ("collared shirt", "high collar"):
            assert look in tags
        if look == "open jacket":
            assert tags.index(tag) < tags.index(look) < tags.index("white shirt")


def test_black_trim_in_anime_keeps_photo_collar_and_kit_identity() -> None:
    kit = Kit(("white",), trim="black")
    assert kit.signature() == "home|white|plain|trim=black|shorts="
    man = sample_man_sheet("hygiene", 4, 1)
    wear = KitLook(kit, "open jacket")
    prompt = anime_prompt(man, 30, wear, SHOT)
    assert _terms(prompt.positive).count("black trim") == 1
    assert "black collar" not in prompt.positive
    assert (
        prompt.negative
        == anime_prompt(man, 30, KitLook(Kit(("white",)), "open jacket"), SHOT).negative
    )
    assert "with a black collar" in photo_prompt(man, 30, wear, shot=SHOT).positive
