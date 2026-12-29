"""Narrative integration contracts for the Z-Image-only recipe."""

from dataclasses import replace

import pytest

from kitshot.core import zimage_prompt
from kitshot.core.body import BodyThresholds
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.hair_catalog import BASE_CUTS
from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.settings_values import MyClubSettings, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, ResolvedShot
from kitshot.core.swatch import _SWATCH_BY_ID, expanded_hair_shade
from kitshot.core.traits import sample_sheet
from kitshot.core.wardrobe import dress
from kitshot.core.zimage_anatomy import select_editorial_lighting


def _prompt(sheet, man=None, **kwargs):
    defaults = {
        "sheet": sheet,
        "man": man,
        "age": 27,
        "wear": Kit(("red", "white"), "stripes"),
        "pose": "",
        "backdrop": DEFAULT_BACKDROP,
    }
    return zimage_prompt.portrait_prompt("man" if man else "woman", **(defaults | kwargs))


@pytest.mark.parametrize("palette", [None, "free"])
@pytest.mark.parametrize("male", [False, True])
def test_identity_first_and_redraw_anatomy(palette, male):
    sheet = sample_sheet("narrative", 31, 1, palette_mode=palette, nation=765)
    man = sample_man_sheet("narrative", 31, 1, palette_mode=palette) if male else None
    subject = man or sheet
    realism = resolve_face_realism(
        subject.base_seed, mode="realistic", appearance_schema=subject.appearance_schema, photo=True
    )
    _, anatomy = zimage_prompt.portrait_anatomy(
        subject, sheet, age=27, realism=realism, is_player=True
    )
    prompts = [_prompt(sheet, man, face_realism="realistic", image_version=v) for v in range(1, 9)]
    for version, prompt in enumerate(prompts, 1):
        assert prompt.negative == ""
        text = prompt.positive
        assert all(cue in text for cue in anatomy.cues)
        assert (
            text.index("facial features include")
            < text.index(", fully clothed.")
            < text.index("filling the entire frame")
        )
        assert text.endswith("is the only person in the picture.")
        assert select_editorial_lighting(subject.base_seed, version, role="player")[1] in text
        assert not any(
            term in text
            for term in ("football", "soccer player", "softbox", "broadcast", "catchlights")
        )
    assert len(set(prompts)) > 1


def test_body_thresholds_and_bans_reach_narrative():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="faithful")
    man = sample_man_sheet("narrative", 31, 1, palette_mode="faithful")
    body = BodyThresholds(tall_from_cm=180, muscular_strength_from=10)
    facts = {"height_cm": 181, "strength": 11, "body": body}
    text = _prompt(sheet, man, **facts).positive
    assert "tall, broad-shouldered, powerfully built" in text
    banned = MyClubSettings(frozenset({"tall", "muscular", "glasses"}))
    assert "powerfully built" not in _prompt(sheet, man, my_club=banned, **facts).positive
    youth = _prompt(sheet, man, age=17, face_realism="realistic", **facts).positive
    assert not any(word in youth for word in ("rugged", "full beard", "jawline", "stocky", "gaunt"))


@pytest.mark.parametrize(
    "prop", ["wristwatch", "portfolio", "smartphone", "notebook", "microphone"]
)
def test_active_prop_follows_wardrobe(prop):
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free")
    agent = prop in {"wristwatch", "portfolio", "smartphone"}
    wear = dress(
        None if agent else Kit(("red",)),
        "agent" if agent else "journalist",
        "pinstripe suit" if agent else "press trench coat",
        prop,
    )
    shot = ResolvedShot(
        "upper", role="media", gesture="crossed" if prop == "wristwatch" else "none", prop=prop
    )
    text = _prompt(sheet, wear=wear, shot=shot).positive
    assert text.index("fully clothed") < text.index(prop) < text.index("85mm")
    if prop == "wristwatch":
        assert "forearms are folded" not in text


def test_all_catalog_cuts_and_accent_swatches_are_well_formed():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free")
    appearance = sheet.appearance
    assert len(BASE_CUTS) == 51
    for cut in BASE_CUTS:
        text = zimage_prompt._cohesive_hair_sentence(
            replace(appearance, base_cut=cut), pronoun="She", poss="Her", male=False, banned=()
        )
        assert text.endswith(".") and "hair is styled as hair" not in text
    for swatch in _SWATCH_BY_ID.values():
        if swatch.accent:
            text = zimage_prompt._cohesive_hair_sentence(
                replace(appearance, base_cut="long", swatch_id=swatch.swatch_id),
                pronoun="She",
                poss="Her",
                male=False,
                banned=(),
            )
            assert expanded_hair_shade(swatch.accent, photo=True, free=True) in text


def test_unknown_age_automatic_studio_and_verbatim_custom():
    sheet = sample_sheet("narrative", 31, 1, palette_mode="free", nation=765)
    style = StyleSettings("zimage_turbo", framing="varied")
    auto = zimage_prompt.assemble_manager(
        style, "woman", "", "a navy coat", automatic_subject=sheet, nation=765
    )
    assert "facial features include" in auto.positive and "None" not in auto.positive
    appearance = "  자연스러운 검은 머리. " * 100
    outfit = "  짙은 남색의 재킷.  "
    first = zimage_prompt.assemble_manager(style, "woman", appearance, outfit)
    last = zimage_prompt.assemble_manager(style, "woman", appearance, outfit, image_version=8)
    assert appearance in first.positive and outfit in first.positive
    assert first.negative == last.negative == ""
    assert (
        first.positive.split("filling the entire frame")[1]
        == last.positive.split("filling the entire frame")[1]
    )


def test_compound_iris_colours_and_intensity_are_grammatical():
    appearance = sample_sheet("narrative", 31, 1, palette_mode="free").appearance
    appearance = replace(
        appearance,
        eye_primary="purple",
        eye_secondary=None,
        eye_shape="round",
        eye_intensity="moderate",
        iris_effect="plain",
    )
    words = zimage_prompt._cohesive_eye_phrase(appearance, base_seed=1, my_club=None, male=False)
    assert "naturally rounded grey eyes" in words
    assert "a violet undertone" in words
    assert "moderate pigmentation" in words
    hetero = replace(appearance, eye_secondary="pink", iris_effect="heterochromia")
    words = zimage_prompt._cohesive_eye_phrase(hetero, base_seed=1, my_club=None, male=False)
    assert "left iris grey with a violet undertone" in words
    assert "right iris hazel with a copper undertone" in words
