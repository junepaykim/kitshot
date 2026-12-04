from kitshot.core.manager_studio import (
    BUILTIN_PRESETS,
    StudioSettings,
    fill_colours,
    normalize_preset_name,
    normalize_prompt,
)


def test_normalization():
    assert normalize_prompt("  짙은\x00\x1f\x7f\x91\t 청색 {club} ") == "짙은 청색 {club}"
    assert normalize_prompt("가" * 299 + " 나") == "가" * 299
    assert normalize_prompt("가" * 301) == "가" * 300
    assert normalize_prompt(None) == normalize_prompt(123) == ""
    assert normalize_preset_name("  가\x01 나  ") == "가 나"
    assert normalize_preset_name("가" * 26) == "가" * 24
    assert normalize_preset_name(False) == ""


def test_gender_and_prompt():
    for gender in ["man", "woman", None]:
        assert StudioSettings(gender, " 은빛  단추 ").gender == gender
    assert StudioSettings("unknown", " 은빛  단추 ") == StudioSettings(None, "은빛 단추")


def test_presets_and_colour_tokens():
    assert [p.id for p in BUILTIN_PRESETS] == [
        "auto",
        "suit",
        "smart_casual",
        "touchline_coat",
        "training_kit",
    ]
    assert BUILTIN_PRESETS[0].prompt == ""
    assert (
        fill_colours("{club} + {accent} {a.b} {} {bad", "navy blue", "red")
        == "navy blue + red {a.b} {} {bad"
    )


def test_manager_defaults_use_save_colours_and_gender_sheet():
    from kitshot.core.fm_palette import fm_hair_shade
    from kitshot.core.manager_prompt import default_appearance
    from kitshot.core.swatch import skin_shade

    facts = {"age": 51, "nation": None, "fm_skin_tone": 10, "fm_hair_colour": 4}
    man = default_appearance("man", "career", 100, **facts)
    woman = default_appearance("woman", "career", 100, **facts)
    for appearance in (man, woman):
        assert "51 years old" in appearance and skin_shade(10) + " skin" in appearance
        assert fm_hair_shade(4) in appearance and "eyes" in appearance
        assert len(appearance) <= 300
    assert man != woman


def test_manager_outfit_uses_club_trim_or_secondary_and_a_neutral_fallback():
    from kitshot.core.kit_values import Kit
    from kitshot.core.manager_prompt import NEUTRAL_KIT, resolve_outfit

    template = "{club} jacket, {primary} shirt, {accent} tie"
    assert resolve_outfit(template, Kit(("blue", "red"), trim="white")) == (
        "blue jacket, blue shirt, white tie"
    )
    assert resolve_outfit(template, Kit(("red", "white"))) == "red jacket, red shirt, white tie"
    assert (
        resolve_outfit(template, NEUTRAL_KIT) == "navy blue jacket, navy blue shirt, navy blue tie"
    )
