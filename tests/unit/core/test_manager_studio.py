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
