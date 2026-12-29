"""Assigned FM colors and independent fallbacks in the final model prompts."""

from dataclasses import replace

import pytest

from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import SKIN as MAN_SKIN
from kitshot.core.man_traits import ManSheet, sample_man_sheet
from kitshot.core.settings_values import IMAGE_MODELS, PALETTE_MODES, ImageModel
from kitshot.core.shoot import DEFAULT_BACKDROP
from kitshot.core.style import portrait_prompt
from kitshot.core.swatch import expanded_hair_shade, skin_presentation, skin_shade, swatch_by_id
from kitshot.core.traits import sample_sheet
from kitshot.core.woman_photo import SKIN as WOMAN_SKIN

MODELS = (
    IMAGE_MODELS["animagine"],
    IMAGE_MODELS["realvis"],
    IMAGE_MODELS["zimage_turbo"],
    ImageModel("Illustrated prose", "fixture", False, True, True, dialect="sentences"),
)
KIT = Kit(shirt=("red",))


def sheets(mode, hair, skin, version=1):
    inputs = {"fm_hair_colour": hair, "fm_skin_tone": skin, "palette_mode": mode}
    return sample_sheet("WP7 palette", 0, version, **inputs), sample_man_sheet(
        "WP7 palette", 0, version, **inputs
    )


def prompts(sheet, man):
    for gender, person in (("woman", sheet), ("man", man)):
        for spec in MODELS:
            result = portrait_prompt(
                spec,
                gender,
                sheet=sheet,
                man=man,
                wording="W08",
                age=24,
                wear=KIT,
                pose="",
                backdrop=DEFAULT_BACKDROP,
            )
            assert result is not None and bool(result.negative) == spec.negative
            yield person, spec, result


def assert_zimage_palette(person, text, mode):
    appearance = person.appearance
    swatch = swatch_by_id(appearance.swatch_id)
    male = isinstance(person, ManSheet)
    poss = "His" if male else "Her"
    shade = expanded_hair_shade(swatch.shade, photo=True, free=mode == "free")
    if swatch.placement == "split":
        hair_start = f"{poss} hair "
    elif " with " in shade:
        lead, tail = shade.split(" with ", 1)
        hair_start = f"{poss} {lead} hair with {tail} "
    elif swatch.photo.startswith("Natural roots show"):
        hair_start = f"{poss} {shade}-dyed hair "
    else:
        hair_start = f"{poss} {shade} hair "
    hair_sentence = next(
        (sentence for sentence in text.split(". ") if sentence.startswith(hair_start)), ""
    )
    assert hair_sentence, (hair_start, text)
    if swatch.accent:
        accent = expanded_hair_shade(swatch.accent, photo=True, free=mode == "free")
        placement = {
            "inner": f"a subtle {accent} underlayer beneath the outer strands",
            "streak": f"fine {accent} highlights woven through",
            "tip": f"a gradual blend into {accent} tips",
            "split": f"{shade} dye on the left and {accent} dye on the right beneath natural roots",
        }[swatch.placement]
        assert placement in hair_sentence
    elif swatch.photo.startswith("Natural roots show"):
        assert "visible natural roots" in hair_sentence

    if appearance.skin_step is None:
        skin = MAN_SKIN[person.skin].photo if male else WOMAN_SKIN[person.skin]
    else:
        skin = skin_shade(appearance.skin_step, mode=mode)
    assert (
        f"{poss} natural {skin} skin has a clean, even texture" in text
        or f"{poss} natural, unretouched {skin} skin shows fine visible pores" in text
    )


@pytest.mark.parametrize("mode", PALETTE_MODES)
def test_assigned_hair_and_skin_reach_every_prompt_dialect(mode):
    for code in range(1, 19):
        for version in range(1, 9):
            tone = ((code - 1) * 8 + version - 1) % 20
            for person, spec, result in prompts(*sheets(mode, code, tone, version)):
                appearance = person.appearance
                assert (appearance.source_hair_code, appearance.source_skin_code) == (code, tone)
                hair = swatch_by_id(appearance.swatch_id)
                skin = skin_presentation(appearance.skin_step, mode=mode)
                if spec.dialect == "tags":
                    tags = set(result.positive.split(", "))
                    assert set(hair.tags) | set(skin.tags) <= tags
                elif spec is IMAGE_MODELS["zimage_turbo"]:
                    assert_zimage_palette(person, result.positive, mode)
                else:
                    assert (hair.photo if spec.photo else hair.illustration) in result.positive
                    assert (skin.photo if spec.photo else skin.illustration) in result.positive


@pytest.mark.parametrize("mode", PALETTE_MODES)
def test_missing_or_invalid_fm_inputs_preserve_each_independent_fallback(mode):
    for hair, skin in (
        (None, 0),
        (15, None),
        (None, None),
        (0, 0),
        (-1, 19),
        (17, -1),
        (20, 20),
        (99, 99),
    ):
        valid_hair = hair if hair in range(1, 19) else None
        valid_skin = skin if skin in range(20) else None
        pair = sheets(mode, hair, skin)
        assert pair == sheets(mode, valid_hair, valid_skin)
        for person, spec, result in prompts(*pair):
            a = person.appearance
            assert (a.source_hair_code, a.source_skin_code) == (valid_hair, valid_skin)
            assert (a.skin_origin == "fallback") == (valid_skin is None)
            assert (a.skin_step is None) == (valid_skin is None)
            assert a.hair_origin == (
                "free" if mode == "free" else "fallback" if valid_hair is None else "fm"
            )
            swatch = swatch_by_id(a.swatch_id)
            if spec.dialect == "tags":
                assert set(swatch.tags) <= set(result.positive.split(", "))
            elif spec is IMAGE_MODELS["zimage_turbo"]:
                assert_zimage_palette(person, result.positive, mode)
            else:
                assert (swatch.photo if spec.photo else swatch.illustration) in result.positive
                if valid_skin is None:
                    subject, skin_word = (
                        ("She", WOMAN_SKIN[person.skin])
                        if person is pair[0]
                        else ("He", MAN_SKIN[person.skin].photo)
                    )
                    assert f"{subject} has {skin_word} skin." in result.positive
                else:
                    complexion = skin_presentation(a.skin_step, mode=mode)
                    assert (
                        complexion.photo if spec.photo else complexion.illustration
                    ) in result.positive


def test_free_final_prompts_ignore_only_the_changed_fm_hair_code():
    initial = sheets("free", None, 19)
    expected = [result for _, _, result in prompts(*initial)]
    for code in range(1, 19):
        pair = sheets("free", code, 19)
        for before, after in zip(initial, pair, strict=True):
            assert after == replace(
                before, appearance=replace(before.appearance, source_hair_code=code)
            )
        assert [result for _, _, result in prompts(*pair)] == expected
