"""The men's sheet (Phase 15f): seeded, a look from the nation's region, features that suit it."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace

import pytest
from factories import PLAIN_PERSONALITY

from kitshot.core import man_traits
from kitshot.core.hair_catalog import legacy_hair_style
from kitshot.core.man_traits import (
    EXPRESSION,
    FACIAL_HAIR,
    GREY_AFTER_YEARS,
    HAIR_COLOUR,
    HAIR_STYLE,
    LOOKS,
    SHAVEN_BELOW_AGE,
    SKIN,
    STUBBLE_BELOW_AGE,
    TEXTURES,
    ManSheet,
    drawn,
    sample_man_sheet,
)
from kitshot.core.man_traits import EYE_COLOUR as MAN_EYES
from kitshot.core.traits import EXPRESSION as WOMEN_EXPRESSION
from kitshot.core.traits import Option, pick, sample_sheet

ENGLAND, JAPAN, NIGERIA = 765, 116, 38


def sheets(
    nation: int | None, n: int = 2000, career: str = "c", *, palette_mode: str | None = None
) -> list[ManSheet]:
    return [
        sample_man_sheet(career, uid, 1, nation=nation, palette_mode=palette_mode)
        for uid in range(1, n + 1)
    ]


def test_same_inputs_same_sheet_and_the_womens_base_seed() -> None:
    a = sample_man_sheet("career-1", 29141735, 1, nation=ENGLAND)
    assert a == sample_man_sheet("career-1", 29141735, 1, nation=ENGLAND)
    # Picture seeds come from the base seed as for the women's sheet.
    assert a.base_seed == sample_sheet("career-1", 29141735, 1).base_seed
    others = [
        sample_man_sheet("career-2", 29141735, 1, nation=ENGLAND),
        sample_man_sheet("career-1", 29141736, 1, nation=ENGLAND),
        sample_man_sheet("career-1", 29141735, 2, nation=ENGLAND),
    ]
    assert all(o != a for o in others)


def test_the_tables_name_what_exists() -> None:
    for name, look in LOOKS.items():
        assert set(look.skin) <= set(SKIN), name
        assert set(look.hair) <= set(HAIR_COLOUR) - {"grey"}, name  # grey comes with age
        assert set(look.eyes) <= set(MAN_EYES), name
        assert set(look.texture) <= set(TEXTURES), name
    for texture, styles in TEXTURES.items():
        assert set(styles) <= set(HAIR_STYLE), texture
    assert {s for styles in TEXTURES.values() for s in styles} == set(HAIR_STYLE)
    for style in HAIR_STYLE.values():
        assert ("{c}" in style.photo) == style.coloured
    assert set(EXPRESSION) == set(WOMEN_EXPRESSION)  # personality leans the same way


def test_skin_hair_and_eyes_suit_the_look() -> None:
    for s in sheets(None, 3000):
        look = LOOKS[s.look]
        assert s.skin in look.skin and s.hair_colour in look.hair and s.eye_colour in look.eyes
        assert any(s.hair_style in TEXTURES[t] for t in look.texture), s


def test_the_look_follows_the_nations_region() -> None:
    england = Counter(s.look for s in sheets(ENGLAND))
    assert 0.56 < england["northern european"] / 2000 < 0.68  # 62 in REGIONS
    assert england["caribbean"] and england["west african"] and england["mixed"]
    assert Counter(s.look for s in sheets(JAPAN))["east asian"] / 2000 > 0.92  # 96
    assert Counter(s.look for s in sheets(NIGERIA))["west african"] / 2000 > 0.90  # 94


def test_without_a_known_nation_the_world_mix_is_drawn() -> None:
    world = sheets(None, 500)
    assert world == sheets(8_162_661, 500)  # a nation not in the table
    assert len({s.look for s in world}) > 10


def test_only_the_look_and_what_suits_it_depend_on_the_nation() -> None:
    for uid in range(1, 200):
        a = sample_man_sheet("c", uid, 1, nation=ENGLAND)
        b = sample_man_sheet("c", uid, 1, nation=JAPAN)
        assert (a.facial_hair, a.expression, a.greying_from, a.glasses, a.base_seed) == (
            b.facial_hair, b.expression, b.greying_from, b.glasses, b.base_seed,
        )  # fmt: skip


def test_personality_leans_the_expression() -> None:
    bold = replace(PLAIN_PERSONALITY, pressure=20, ambition=20)  # two leans to "confident"
    plain = Counter(sample_man_sheet("c", u, 1).expression for u in range(2000))
    leaning = Counter(sample_man_sheet("c", u, 1, personality=bold).expression for u in range(2000))
    assert leaning["confident"] > 1.5 * plain["confident"]
    # Weight 0 leaves the draw as without a personality.
    assert [
        sample_man_sheet("c", u, 1, personality=bold, personality_weight=0) for u in (1, 2)
    ] == [sample_man_sheet("c", u, 1) for u in (1, 2)]


def test_every_option_is_drawn_and_the_rare_ones_stay_rare() -> None:
    many = sheets(None, 4000)
    assert {s.facial_hair for s in many} == set(FACIAL_HAIR)
    assert 0.08 < sum(s.glasses for s in many) / 4000 < 0.22  # 1 in 7
    assert {s.greying_from for s in many} == set(range(33, 66))


@pytest.mark.parametrize(
    ("nation", "clean_shaven", "stubble", "heavier"),
    [
        (ENGLAND, (0.48, 0.56), (0.18, 0.26), (0.22, 0.30)),
        (None, (0.48, 0.56), (0.18, 0.26), (0.22, 0.30)),
        (135, (0.80, 0.88), (0.07, 0.14), (0, 0.09)),  # South Korea
        (JAPAN, (0.80, 0.88), (0.07, 0.14), (0, 0.09)),
        (140, (0.67, 0.77), (0.12, 0.20), (0.08, 0.17)),  # Thailand
        (145, (0.67, 0.77), (0.12, 0.20), (0.08, 0.17)),  # Vietnam
    ],
)
def test_v2_facial_hair_distribution(nation, clean_shaven, stubble, heavier):
    n = 4000
    counts = Counter(s.facial_hair for s in sheets(nation, n, palette_mode="faithful"))
    assert set(counts) == set(FACIAL_HAIR)
    assert clean_shaven[0] <= counts["none"] / n <= clean_shaven[1]
    assert stubble[0] <= counts["stubble"] / n <= stubble[1]
    heavier_share = (n - counts["none"] - counts["stubble"]) / n
    assert heavier[0] <= heavier_share <= heavier[1]


def test_v2_facial_hair_prior_follows_the_sampled_look(monkeypatch):
    weights = {
        "northern european": (52, 22, 14, 6, 2, 2, 2),
        "east asian": (84, 10, 2, 1, 1, 1, 1),
        "southeast asian": (72, 16, 5, 2, 2, 2, 1),
    }
    monkeypatch.setattr(man_traits, "WORLD", dict.fromkeys(weights, 1))
    many = sheets(None, 300, palette_mode="faithful")
    assert {s.look for s in many} == set(weights)
    for uid, sheet in enumerate(many, 1):
        options = {
            name: Option("", weight) for name, weight in zip(FACIAL_HAIR, weights[sheet.look])
        }
        assert sheet.facial_hair == pick(options, "man sheet", "c", uid, 1, "facial hair")


@pytest.mark.parametrize("nation", (None, ENGLAND, JAPAN, 140))
def test_v2_facial_hair_weights_are_isolated_from_other_fields(nation, monkeypatch):
    modes = ("faithful", "stylized", "free")
    original = {mode: sheets(nation, 100, palette_mode=mode) for mode in modes}
    legacy = sheets(nation, 100)
    legacy_weights = {name: word.weight for name, word in FACIAL_HAIR.items()}
    monkeypatch.setattr(man_traits, "_V2_FACIAL_HAIR_WEIGHTS", legacy_weights)
    monkeypatch.setattr(man_traits, "_LOOK_FACIAL_HAIR_WEIGHTS", {})
    for mode in modes:
        resampled = sheets(nation, 100, palette_mode=mode)
        assert any(a.facial_hair != b.facial_hair for a, b in zip(original[mode], resampled))
        for a, b, v1, faithful in zip(original[mode], resampled, legacy, original["faithful"]):
            assert a.facial_hair == faithful.facial_hair
            assert b.facial_hair == v1.facial_hair
            assert replace(a, facial_hair=b.facial_hair) == b
    assert sheets(nation, 100) == legacy


@pytest.mark.parametrize("mode", (None, "faithful", "stylized", "free"))
@pytest.mark.parametrize("facial_hair", FACIAL_HAIR)
def test_stored_facial_hair_round_trips_and_age_clamps(mode, facial_hair):
    sheet = replace(
        sample_man_sheet("stored facial hair", 1, 1, nation=JAPAN, palette_mode=mode),
        facial_hair=facial_hair,
    )
    stored = sheet.to_json()
    restored = ManSheet.from_json(stored, sheet.base_seed)
    assert restored == sheet and restored.to_json() == stored
    assert drawn(restored, 17).facial_hair == "none"
    for age in (18, 20):
        assert drawn(restored, age).facial_hair == ("none" if facial_hair == "none" else "stubble")
    assert drawn(restored, 21).facial_hair == facial_hair
    assert restored.to_json() == stored


def test_facial_hair_follows_the_age() -> None:
    bearded = next(s for s in sheets(None) if s.facial_hair == "full beard")
    assert drawn(bearded, SHAVEN_BELOW_AGE - 1).facial_hair == "none"
    assert drawn(bearded, SHAVEN_BELOW_AGE).facial_hair == "stubble"
    assert drawn(bearded, STUBBLE_BELOW_AGE - 1).facial_hair == "stubble"
    assert drawn(bearded, STUBBLE_BELOW_AGE).facial_hair == "full beard"
    stubble = next(s for s in sheets(None) if s.facial_hair == "stubble")
    assert drawn(stubble, 18).facial_hair == "stubble"


def test_hair_greys_from_the_sheets_age() -> None:
    s = next(s for s in sheets(None) if HAIR_STYLE[s.hair_style].coloured)
    g = s.greying_from
    before = drawn(s, g - 1)
    assert (before.hair_colour, before.greying) == (drawn(s, 16).hair_colour, False)
    assert not drawn(s, g - 1).greying and drawn(s, g - 1).hair_colour == s.hair_colour
    assert drawn(s, g).greying and drawn(s, g).hair_colour == s.hair_colour
    assert drawn(s, g + GREY_AFTER_YEARS).hair_colour == "grey"
    assert not drawn(s, g + GREY_AFTER_YEARS).greying
    shaved = replace(s, hair_style="shaved")
    assert drawn(shaved, 90).hair_colour == s.hair_colour and not drawn(shaved, 90).greying


def test_fm_hair_shade_is_visible_only_while_the_hair_shows_its_colour() -> None:
    sheet = replace(sample_man_sheet("career", 1, 1, fm_hair_colour=11), hair_style="close fade")
    assert sheet.hair_shade
    assert drawn(sheet, sheet.greying_from - 1).hair_shade == sheet.hair_shade
    assert drawn(sheet, sheet.greying_from).hair_shade == sheet.hair_shade
    assert drawn(sheet, sheet.greying_from + GREY_AFTER_YEARS).hair_shade is None
    assert drawn(replace(sheet, hair_style="shaved"), 21).hair_shade is None


def test_json_round_trip_keeps_the_base_seed_apart() -> None:
    s = sample_man_sheet("c", 7, 3, nation=ENGLAND)
    data = json.loads(s.to_json())
    assert "base_seed" not in data and data["look"] == s.look
    assert ManSheet.from_json(s.to_json(), s.base_seed) == s
    # Fields a later version adds are ignored by this one.
    assert ManSheet.from_json(json.dumps({**data, "later": 1}), s.base_seed) == s


@pytest.mark.parametrize("nation", [ENGLAND, JAPAN, NIGERIA, None])
def test_describe_names_the_look(nation: int | None) -> None:
    s = sample_man_sheet("c", 1, 1, nation=nation)
    assert s.describe().startswith(f"{s.look}, {s.skin} skin")


@pytest.mark.parametrize(
    ("mode", "shade"),
    [
        (None, "light beige"),
        ("faithful", "light beige"),
        ("stylized", "light neutral beige"),
        ("free", "light beige"),
    ],
)
def test_describe_names_the_fm_shade_for_the_stored_mode(mode, shade):
    sheet = sample_man_sheet("description", 1, 1, palette_mode=mode, fm_skin_tone=5)
    assert sheet.fm_skin_tone == 5
    assert sheet.describe().startswith(f"{sheet.look}, {shade} skin,")


@pytest.mark.parametrize(
    ("uid", "cut", "texture"),
    [
        (391, "medium", "wavy"),
        (223, "medium", "curly"),
        (152, "shoulder length", "wavy"),
        (4, "shoulder length", "curly"),
    ],
)
def test_sampled_medium_male_styles_keep_the_stored_texture_in_legacy_prompts(uid, cut, texture):
    sheet = sample_man_sheet("medium styles", uid, 1, palette_mode="free")
    assert (sheet.appearance.base_cut, sheet.appearance.texture) == (cut, texture)
    assert sheet.hair_style == f"medium {texture}"
    assert legacy_hair_style(cut, male=True) == "medium"
    assert legacy_hair_style(cut, male=False, texture=texture) == (
        "bob" if cut == "medium" else "long"
    )


@pytest.mark.parametrize("mode", ("faithful", "stylized", "free"))
def test_v2_man_round_trip_preserves_semantics_and_legacy_prompt_keys(mode):
    from kitshot.core.swatch import PALETTE_REVISION, swatch_by_id
    from kitshot.core.traits import effective_palette_mode

    sheet = sample_man_sheet(
        "round trip", 202, 3, nation=NIGERIA, palette_mode=mode, fm_hair_colour=11, fm_skin_tone=0
    )
    a = sheet.appearance
    assert a is not None and a.appearance_schema == 2
    assert (a.palette_revision, effective_palette_mode(sheet)) == (PALETTE_REVISION, mode)
    assert (sheet.source_hair_code, sheet.source_skin_code) == (11, 0)
    assert a.skin_step == sheet.fm_skin_tone and a.skin_step in (0, 1)
    assert a.hair_family == swatch_by_id(a.swatch_id).family
    data = json.loads(sheet.to_json())
    assert {
        "appearance_schema",
        "palette_mode",
        "palette_revision",
        "skin_step",
        "hair_origin",
        "skin_origin",
        "swatch_id",
        "hair_family",
        "base_cut",
        "texture",
        "fringe",
        "eye_primary",
        "eye_shape",
        "sanpaku",
        "iris_effect",
        "pupil_shape",
        "expression",
    } <= data.keys()
    assert ("eye_secondary" in data) == (a.eye_secondary is not None)
    assert "appearance" not in data and "base_seed" not in data and None not in data.values()
    assert data["expression"] == a.expression and data["legacy_expression"] == sheet.expression
    assert (
        sheet.expression in EXPRESSION
        and sheet.eye_colour in MAN_EYES
        and sheet.hair_style in HAIR_STYLE
    )
    assert ManSheet.from_json(sheet.to_json(), sheet.base_seed) == sheet
    assert ManSheet.from_json(sheet.to_json(), sheet.base_seed).to_json() == sheet.to_json()


def test_legacy_json_stays_exactly_in_its_saved_vocabulary():
    from kitshot.core.traits import effective_palette_mode

    row = {
        "look": "mixed",
        "skin": "olive",
        "hair_colour": "dark brown",
        "hair_style": "undercut",
        "facial_hair": "stubble",
        "eye_colour": "hazel",
        "expression": "confident",
        "greying_from": 48,
        "glasses": False,
    }
    text = json.dumps(row, sort_keys=True)
    sheet = ManSheet.from_json(text, 4217)
    assert sheet.appearance_schema == 1 and sheet.appearance is None
    assert effective_palette_mode(sheet) == "faithful" and sheet.to_json() == text


def test_fallbacks_are_independent_and_free_hair_ignores_all_fm_hair_inputs():
    for mode in ("faithful", "stylized", "free"):
        for hair, skin, expected_hair_code, expected_skin_code in (
            (0, 0, None, 0),
            (17, None, 17, None),
            (True, False, None, None),
            (19, 21, None, None),
            (None, 19, None, 19),
        ):
            s = sample_man_sheet(
                "nullable",
                JAPAN,
                3,
                nation=JAPAN,
                palette_mode=mode,
                fm_hair_colour=hair,
                fm_skin_tone=skin,
            )
            a = s.appearance
            assert (a.source_hair_code, a.source_skin_code) == (
                expected_hair_code,
                expected_skin_code,
            )
            if expected_skin_code is None:
                assert a.skin_step is None and s.skin in LOOKS[s.look].skin
            if expected_hair_code is None and mode != "free":
                assert (
                    a.hair_origin == "fallback"
                    and s.hair_colour in LOOKS[s.look].hair
                    and s.hair_shade is None
                )
            if mode == "free":
                other = sample_man_sheet(
                    "nullable",
                    JAPAN,
                    3,
                    nation=JAPAN,
                    palette_mode=mode,
                    fm_hair_colour=3,
                    fm_skin_tone=skin,
                )
                assert replace(a, source_hair_code=3) == other.appearance
                assert (s.hair_colour, s.hair_shade) == (other.hair_colour, other.hair_shade)


def test_v2_bald_and_greying_project_through_existing_prompt_and_age_rules():
    from kitshot.core.kit_values import Kit
    from kitshot.core.man_prompt import anime_prompt, photo_prompt
    from kitshot.core.traits import hair_reaches_ear

    cases = [sample_man_sheet("bald", uid, 1, palette_mode="free") for uid in range(250)]
    bald = next(s for s in cases if s.appearance.base_cut == "bald")
    assert bald.appearance.texture == "none" and bald.appearance.hair_detail == "none"
    assert bald.appearance.swatch_id is not None and bald.appearance.hair_family is None
    assert not hair_reaches_ear(bald)
    assert not drawn(bald, 90).hair_colour and not drawn(bald, 90).greying
    wear = Kit(shirt=("blue",))
    assert "shaved head" in photo_prompt(bald, 80, wear).positive
    art = anime_prompt(bald, 20, wear, "crossed").positive
    assert not any(word.anime in art for word in HAIR_COLOUR.values())
    coloured = next(s for s in cases if s.appearance.base_cut == "shoulder length")
    assert hair_reaches_ear(coloured)
    assert drawn(coloured, 16).facial_hair == "none" and not drawn(coloured, 16).greying
    assert drawn(coloured, 19).facial_hair in {"none", "stubble"}
    assert drawn(coloured, coloured.greying_from).greying
    grey = drawn(coloured, coloured.greying_from + GREY_AFTER_YEARS)
    assert grey.hair_colour == "grey" and grey.hair_shade is None


def test_eyeglasses_follow_the_same_role_and_active_club_bans():
    from kitshot.core.traits import visible_glasses

    uid, sheet = next(
        (uid, sheet)
        for uid in range(50)
        if (sheet := sample_man_sheet("glasses", uid, 1, palette_mode="free")).glasses
    )
    assert not visible_glasses(sheet)
    assert visible_glasses(sheet, media=True) and visible_glasses(sheet, staff=True)
    assert not visible_glasses(sheet, staff=True, banned_traits=("glasses",))
    banned = sample_man_sheet("glasses", uid, 1, palette_mode="free", banned_traits=("glasses",))
    assert not banned.glasses and not visible_glasses(banned, staff=True)


@pytest.mark.parametrize("mode", ("faithful", "stylized"))
def test_man_keeps_all_eight_assigned_slots_even_across_shaven_versions(mode):
    # Look for a cycle containing both shaved and visible heads.
    for uid in range(100):
        sheets = [
            sample_man_sheet("cycle", uid, v, palette_mode=mode, fm_hair_colour=11)
            for v in range(1, 10)
        ]
        if any(s.appearance.base_cut == "bald" for s in sheets[:8]):
            break
    else:
        pytest.fail("fixture contains no shaven version")
    slots = [s.appearance.swatch_id for s in sheets]
    assert None not in slots and len(set(slots[:8])) == 8 and slots[8] == slots[0]
    for sheet in sheets:
        if sheet.appearance.base_cut == "bald":
            assert sheet.appearance.hair_family is None and drawn(sheet, 40).hair_shade is None
