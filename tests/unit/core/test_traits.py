from __future__ import annotations

from collections import Counter
from dataclasses import fields, replace

import pytest
from factories import PLAIN_PERSONALITY

from kitshot.core import traits
from kitshot.core.body import BodyThresholds, build_class, height_class
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.records import Personality
from kitshot.core.traits import (
    BANNABLE,
    FIELDS,
    LEANS,
    POSE,
    CharacterSheet,
    eyes_drawn_round,
    personality_from_json,
    personality_leans,
    personality_to_json,
    pick_pose,
    picture_seed,
    sample_sheet,
    skin_words,
    weighted,
)


def test_same_inputs_give_the_same_sheet() -> None:
    a = sample_sheet("career-1", 29141735, 1, height_cm=177, strength=12)
    b = sample_sheet("career-1", 29141735, 1, height_cm=177, strength=12)
    assert a == b


@pytest.mark.parametrize(
    ("sample", "tone_field"), [(sample_sheet, "skin_tone"), (sample_man_sheet, "fm_skin_tone")]
)
def test_fm_swatches_change_only_their_own_fields_and_vary_independently(sample, tone_field):
    hair_by_skin_change = {False: set(), True: set()}
    for uid in range(128):
        base = sample("career", uid, 1)
        hair = sample("career", uid, 1, fm_hair_colour=11)
        skin = sample("career", uid, 1, fm_skin_tone=12)
        both = sample("career", uid, 1, fm_hair_colour=11, fm_skin_tone=12)
        tone = getattr(skin, tone_field)
        assert hair.hair_colour == "brown" and hair.hair_shade is not None
        assert tone in (11, 12, 13)
        assert replace(base, hair_colour=hair.hair_colour, hair_shade=hair.hair_shade) == hair
        assert replace(base, skin=skin.skin, **{tone_field: tone}) == skin
        assert replace(hair, skin=skin.skin, **{tone_field: tone}) == both
        hair_by_skin_change[tone != 12].add(hair.hair_shade)
    assert len(hair_by_skin_change[True] & hair_by_skin_change[False]) >= 2


def test_career_player_and_version_each_change_the_sheet() -> None:
    base = sample_sheet("career-1", 29141735, 1)
    others = [
        sample_sheet("career-2", 29141735, 1),
        sample_sheet("career-1", 29141736, 1),
        sample_sheet("career-1", 29141735, 2),
    ]
    for other in others:
        assert other.base_seed != base.base_seed
    # Over many players the sampled fields differ too.
    sheets = {sample_sheet("career-1", uid, 1).to_json() for uid in range(200)}
    assert len(sheets) > 150


def test_sheet_values_come_from_the_vocabulary() -> None:
    for uid in range(300):
        s = sample_sheet("k", uid, 1)
        for name, table in FIELDS.items():
            assert getattr(s, name) in table
        assert 0 <= s.base_seed < 2**32


def test_weights_shape_the_draw() -> None:
    """Accessory "none" has weight 4 of 8, so about half the players have no accessory."""
    counts = Counter(sample_sheet("k", uid, 1).accessory for uid in range(4000))
    assert 0.45 < counts["none"] / 4000 < 0.55
    assert set(counts) == set(traits.ACCESSORY)


def test_known_sheet_is_stable_across_releases() -> None:
    """Changing the hashing or the vocabulary order would re-roll every stored player."""
    s = sample_sheet("ca0a7bbf751", 29141735, 1, height_cm=177, strength=12)
    assert s == CharacterSheet(
        hair_colour="black",
        hair_style="long",
        fringe="swept",
        eye_colour="violet",
        eye_shape="gentle",
        skin="fair",
        accessory="clip",
        mark="freckles",
        expression="confident",
        height="average",
        build="average",
        base_seed=107270051,
    )
    assert pick_pose(s.base_seed, 1) == "behind"
    assert picture_seed(s.base_seed, 2, 1, 2) == 107270051 + 100 + 10 + 2


@pytest.mark.parametrize(
    ("cm", "cls"),
    [(None, "average"), (161, "short"), (173, "short"), (174, "average"), (190, "average"),
     (191, "tall"), (206, "tall")],
)  # fmt: skip
def test_height_class_marks_the_tenth_at_each_end(cm: int | None, cls: str) -> None:
    assert height_class(cm) == cls


@pytest.mark.parametrize(
    ("strength", "cls"),
    [(None, "average"), (1, "slim"), (4, "slim"), (5, "average"), (13, "average"),
     (14, "muscular"), (20, "muscular")],
)  # fmt: skip
def test_build_class_marks_the_tenth_at_each_end(strength: int | None, cls: str) -> None:
    assert build_class(strength) == cls


def test_body_thresholds_are_settings() -> None:
    t = BodyThresholds(
        short_below_cm=170, tall_from_cm=195, slim_strength_at_most=2, muscular_strength_from=18
    )
    assert [height_class(cm, t) for cm in (169, 170, 194, 195)] == [
        "short", "average", "average", "tall"
    ]  # fmt: skip
    assert [build_class(x, t) for x in (2, 3, 17, 18)] == ["slim", "average", "average", "muscular"]
    s = sample_sheet("k", 1, 1, height_cm=169, strength=18, body=t)
    assert (s.height, s.build) == ("short", "muscular")


def test_body_classes_have_words_only_at_the_ends() -> None:
    assert traits.HEIGHT["short"].words == "petite"
    assert traits.HEIGHT["tall"].words == "tall female"
    assert traits.BUILD["slim"].words == "skinny"
    assert traits.BUILD["muscular"].words == "muscular female"
    assert traits.HEIGHT["average"].words == traits.BUILD["average"].words == ""


def test_each_skin_tone_has_its_words() -> None:
    assert skin_words("fair") == "pale skin"
    assert skin_words("light") == ""
    assert skin_words("tan") == "tan"
    assert skin_words("dark") == "dark skin, dark-skinned female"


def test_picture_seeds_are_distinct_and_offset_from_the_base() -> None:
    base = 4_000_000_000
    seeds = {picture_seed(base, v, a, c) for v in (1, 2, 3) for a in range(3) for c in range(8)}
    assert len(seeds) == 3 * 3 * 8
    assert picture_seed(base, 1, 0, 0) == base
    assert picture_seed(base, 2, 0, 0) == (base + 100) % 2**32
    assert all(0 <= s < 2**32 for s in seeds)
    with pytest.raises(ValueError):
        picture_seed(base, 1, 0, 10)


def test_pose_is_from_the_library_and_varies_by_picture() -> None:
    poses = {pick_pose(12345, v) for v in range(1, 50)}
    assert poses <= set(POSE) and len(poses) > 3
    assert pick_pose(12345, 1) == pick_pose(12345, 1)


def test_bannable_traits_are_accessories_marks_and_body_words() -> None:
    assert set(BANNABLE) == {
        "hairband", "ribbon", "clip", "glasses", "freckles", "mole",
        "short", "tall", "slim", "muscular",
    }  # fmt: skip


def test_hair_and_eye_colours_have_tagger_tags() -> None:
    for table in (traits.HAIR_COLOUR, traits.EYE_COLOUR):
        for name, option in table.items():
            assert option.tags, name


def test_sheet_json_round_trip() -> None:
    s = sample_sheet("k", 7, 1, height_cm=195, strength=16)
    back = CharacterSheet.from_json(s.to_json(), s.base_seed)
    assert back == s
    assert "base_seed" not in s.to_json()


# --- personality ---------------------------------------------------------------------------


def test_a_middling_personality_or_weight_0_leaves_the_sheet_as_it_was() -> None:
    """Players without a notable attribute get exactly the sheet they would without one."""
    loud = replace(PLAIN_PERSONALITY, pressure=20, temperament=1)
    for uid in range(300):
        plain = sample_sheet("k", uid, 1)
        assert sample_sheet("k", uid, 1, personality=PLAIN_PERSONALITY) == plain
        assert sample_sheet("k", uid, 1, personality=loud, personality_weight=0) == plain


def test_leans_mark_the_ends_of_each_attribute() -> None:
    assert personality_leans(None) == ()
    assert personality_leans(PLAIN_PERSONALITY) == ()
    leans = personality_leans(replace(PLAIN_PERSONALITY, pressure=14, professionalism=9))
    assert [lean.describe() for lean in leans] == ["high pressure", "low professionalism"]
    assert [lean.expression for lean in leans] == ["confident", "cheerful"]
    assert personality_leans(replace(PLAIN_PERSONALITY, pressure=13, professionalism=10)) == ()
    # Low temperament and low sportsmanship once pointed at sharp eyes; now at nothing.
    assert personality_leans(replace(PLAIN_PERSONALITY, temperament=1, sportsmanship=1)) == ()


def test_leans_name_real_attributes_and_options() -> None:
    attributes = {f.name for f in fields(Personality)}
    for lean in LEANS:
        assert lean.attribute in attributes and 1 <= lean.cut <= 20
        assert lean.expression in traits.EXPRESSION
    ends = [(lean.attribute, lean.high) for lean in LEANS]
    assert len(ends) == len(set(ends))
    assert {lean.expression for lean in LEANS} == set(traits.EXPRESSION)


def test_each_lean_multiplies_its_option_weight() -> None:
    # Two leans toward confident (pressure, ambition), one toward shy (adaptability).
    leans = personality_leans(replace(PLAIN_PERSONALITY, pressure=16, ambition=17, adaptability=5))
    favoured = [lean.expression for lean in leans]
    table = weighted(traits.EXPRESSION, favoured, 2)
    assert {k: o.weight for k, o in table.items()} == {
        "cheerful": 1,
        "serious": 1,
        "shy": 3,
        "confident": 5,
    }
    assert table["confident"].words == traits.EXPRESSION["confident"].words
    assert weighted(traits.EXPRESSION, [], 2) is traits.EXPRESSION
    assert weighted(traits.EXPRESSION, favoured, 0) is traits.EXPRESSION


def test_personality_shifts_the_draw_without_deciding_it() -> None:
    n = 4000
    confident = replace(PLAIN_PERSONALITY, pressure=17)
    expressions = Counter(
        sample_sheet("k", uid, 1, personality=confident).expression for uid in range(n)
    )
    assert 0.45 < expressions["confident"] / n < 0.55  # 3 in 6, against 1 in 4 without
    assert set(expressions) == set(traits.EXPRESSION)


def test_personality_changes_only_the_expression() -> None:
    p = replace(PLAIN_PERSONALITY, pressure=20, temperament=1, sportsmanship=20)
    changed: set[str] = set()
    for uid in range(500):
        a = sample_sheet("k", uid, 1)
        b = sample_sheet("k", uid, 1, personality=p)
        changed |= {
            f.name for f in fields(CharacterSheet) if getattr(a, f.name) != getattr(b, f.name)
        }
    assert changed == {"expression"}


def test_personality_json_round_trip() -> None:
    assert personality_from_json(personality_to_json(PLAIN_PERSONALITY)) == PLAIN_PERSONALITY
    assert personality_to_json(None) is None
    assert personality_from_json(None) is None


# --- round eyes at my club -----------------------------------------------------------------


def test_only_sharp_eyes_are_drawn_round_and_about_the_share_of_them() -> None:
    seeds = range(5000)
    for shape in ("gentle", "round"):
        assert not any(eyes_drawn_round(shape, s, 1.0) for s in seeds)
    assert not any(eyes_drawn_round("sharp", s, 0.0) for s in seeds)
    assert all(eyes_drawn_round("sharp", s, 1.0) for s in seeds)
    share = sum(eyes_drawn_round("sharp", s, 0.2) for s in seeds) / len(seeds)
    assert 0.18 < share < 0.22


def test_raising_the_round_eye_share_only_adds_players() -> None:
    low = {s for s in range(3000) if eyes_drawn_round("sharp", s, 0.2)}
    high = {s for s in range(3000) if eyes_drawn_round("sharp", s, 0.3)}
    assert low < high


@pytest.mark.parametrize("sample", [sample_sheet, sample_man_sheet])
def test_legacy_json_is_unchanged_and_discriminator_controls_replay(sample):
    import json

    sheet = sample("baseline", 11, 4, fm_skin_tone=0, fm_hair_colour=17)
    saved = sheet.to_json()
    data = json.loads(saved)
    assert "appearance_schema" not in data and "palette_mode" not in data
    assert sheet.appearance_schema == 1 and traits.effective_palette_mode(sheet) == "faithful"
    assert not {"appearance", "companion_inputs"} & {f.name for f in fields(sheet)}
    # Future-looking metadata alone must never opt an old portrait into v2.
    loaded = type(sheet).from_json(
        json.dumps({**data, "palette_mode": "free", "source_skin_code": 19}), sheet.base_seed
    )
    assert loaded == sheet and loaded.to_json() == saved


@pytest.mark.parametrize("sample", [sample_sheet, sample_man_sheet])
@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
def test_v2_json_omits_absent_fields_and_preserves_compatible_lookup_keys(sample, mode):
    import json

    from kitshot.core.man_traits import ManSheet

    reader = CharacterSheet if sample is sample_sheet else ManSheet
    for hair, skin in ((15, 0), (None, 17), (10, None), (None, None), (0, 0), (False, True)):
        sheet = sample("career", 9, 7, fm_hair_colour=hair, fm_skin_tone=skin, palette_mode=mode)
        appearance = sheet.appearance
        assert appearance and traits.effective_palette_mode(sheet) == mode
        data = json.loads(sheet.to_json())
        for name in (
            "appearance_schema",
            "palette_mode",
            "palette_revision",
            "hair_origin",
            "skin_origin",
            "swatch_id",
            "base_cut",
            "texture",
            "fringe",
            "eye_primary",
            "eye_shape",
            "sanpaku",
            "iris_effect",
            "pupil_shape",
            "expression",
        ):
            assert data[name] == getattr(appearance, name)
        assert "appearance" not in data and "base_seed" not in data and None not in data.values()
        assert ("source_hair_code" in data) == (type(hair) is int and hair > 0)
        assert ("source_skin_code" in data) == (type(skin) is int)
        assert ("skin_step" in data) == ("source_skin_code" in data)
        assert ("eye_secondary" in data) == (data["iris_effect"] == "heterochromia")
        restored = reader.from_json(json.dumps({**data, "future": 0}), sheet.base_seed)
        assert restored == sheet and restored.to_json() == sheet.to_json()
        if sample is sample_sheet:
            assert [f.name for f in fields(sheet)[-2:]] == ["companion_inputs", "appearance"]
            assert all(getattr(sheet, name) in table for name, table in FIELDS.items())


@pytest.mark.parametrize("sample", [sample_sheet, sample_man_sheet])
def test_assigned_swatch_cycle_and_free_code_independence_on_the_actual_sheets(sample):
    from kitshot.core.fm_palette import fm_hair_family
    from kitshot.core.swatch import swatch_by_id

    for code in range(1, 19):
        for mode in ("faithful", "stylized"):
            sequence = [
                sample("cycle", 571, v, fm_hair_colour=code, palette_mode=mode).appearance
                for v in range(1, 10)
            ]
            ids = [a.swatch_id for a in sequence]
            assert len(set(ids[:8])) == 8 and ids[0] == ids[8]
            for a in sequence:
                assert a.source_hair_code == code and a.hair_origin == "fm"
                assert a.hair_family == (
                    None if a.base_cut == "bald" else swatch_by_id(a.swatch_id).family
                )
                if mode == "faithful" and a.base_cut != "bald":
                    assert a.hair_family == fm_hair_family(code)
            if mode == "stylized" and code in (5, 10, 11, 12, 15, 16, 17):
                assert any(a.hair_family not in (None, fm_hair_family(code)) for a in sequence)
    for uid in range(64):
        missing = sample("free", uid, 2, palette_mode="free", fm_skin_tone=0)
        for hair in (1, 15, 17):
            coded = sample("free", uid, 2, palette_mode="free", fm_hair_colour=hair, fm_skin_tone=0)
            assert coded.appearance == replace(missing.appearance, source_hair_code=hair)
            assert (
                coded.hair_shade == missing.hair_shade and coded.hair_colour == missing.hair_colour
            )
        dark = sample("free", uid, 2, palette_mode="free", fm_skin_tone=19)
        assert dark.appearance == replace(
            missing.appearance, source_skin_code=19, skin_step=dark.appearance.skin_step
        )
        assert dark.appearance.skin_step >= 18


@pytest.mark.parametrize("sample", [sample_sheet, sample_man_sheet])
def test_full_v2_sheets_ignore_zero_weight_personality_and_keep_picture_seeds(sample):
    p = replace(PLAIN_PERSONALITY, pressure=20, professionalism=20)
    for uid in range(60):
        legacy = sample("career", uid, 1)
        for mode in ("faithful", "stylized", "free"):
            new = sample("career", uid, 1, palette_mode=mode)
            off = sample("career", uid, 1, palette_mode=mode, personality=p, personality_weight=0)
            assert off == new and off.to_json() == new.to_json()
            assert picture_seed(new.base_seed, 7, 2, 1) == picture_seed(legacy.base_seed, 7, 2, 1)
            if new.appearance.both_eyes_visible or new.appearance.expression == "wink":
                assert new.appearance.fringe != "hair over one eye"


def test_visible_glasses_respects_equipment_role_and_club_bans():
    man = replace(sample_man_sheet("career", 1, 1), glasses=True)
    woman = replace(sample_sheet("career", 1, 1), accessory="glasses")
    assert not traits.visible_glasses(man)
    assert traits.visible_glasses(man, staff=True) and traits.visible_glasses(man, media=True)
    assert traits.visible_glasses(woman)
    for sheet in (man, woman):
        assert not traits.visible_glasses(sheet, staff=True, banned_traits={"glasses"})


@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
def test_existing_prompt_and_ranking_callers_accept_v2_for_both_genders(mode):
    from kitshot.core.kit_values import Kit
    from kitshot.core.settings_values import IMAGE_MODELS
    from kitshot.core.shoot import DEFAULT_BACKDROP
    from kitshot.core.style import portrait_prompt
    from kitshot.render.quality_checks import expectation, man_expectation

    kit = Kit(shirt=("blue",))
    for uid in range(100):
        inputs = {"palette_mode": mode, "fm_hair_colour": 1 + uid % 18, "fm_skin_tone": uid % 20}
        sheet = sample_sheet("compatibility", uid, 1, **inputs)
        man = sample_man_sheet("compatibility", uid, 1, **inputs)
        for record in (sheet, man):
            assert (record.hair_family, record.skin_step, record.swatch_id) == (
                record.appearance.hair_family,
                record.appearance.skin_step,
                record.appearance.swatch_id,
            )
        assert expectation(sheet, kit).rank and man_expectation(man, 32, kit).rank
        for model, capabilities in IMAGE_MODELS.items():
            for gender in ("man", "woman"):
                prompt = portrait_prompt(
                    model,
                    gender,
                    sheet=sheet,
                    man=man,
                    wording="W07",
                    age=32,
                    wear=kit,
                    pose="",
                    backdrop=DEFAULT_BACKDROP,
                )
                assert prompt.positive and bool(prompt.negative) == capabilities.negative


@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
@pytest.mark.parametrize("nation", [None, 135, 38, 765, 797])
def test_female_v2_look_and_eyes_share_the_assigned_skin_step(mode, nation):
    from kitshot.core.man_traits import LOOKS, REGIONS, WORLD, derive_female_look
    from kitshot.core.nations import region_of
    from kitshot.core.swatch import skin_key
    from kitshot.core.zimage_anatomy import derive_female_look as zimage_look

    assert zimage_look is derive_female_look
    pool = REGIONS.get(region_of(nation), WORLD)
    for skin in (None, 0, 5, 7, 11, 14, 17, 19):
        for uid in range(50):
            sheet = sample_sheet(
                "look parity", uid, 1, nation=nation, fm_skin_tone=skin, palette_mode=mode
            )
            look = derive_female_look(
                sheet.base_seed, nation, skin_step=sheet.skin_step, palette_mode=mode
            )
            assert look == zimage_look(
                sheet.base_seed, nation, skin_step=sheet.skin_step, palette_mode=mode
            )
            compatible = {
                name
                for name in pool
                if sheet.skin_step is not None
                and skin_key(sheet.skin_step, male=True, mode=mode) in LOOKS[name].skin
            }
            assert look in (compatible or pool.keys())
            eyes = traits.sample_eyes(sheet.base_seed, mode, eye_prior=LOOKS[look].eyes)
            assert sheet.appearance.eye_primary == eyes.eye_primary
            assert sheet.appearance.eye_secondary == eyes.eye_secondary


@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
def test_female_eye_prior_preserves_all_other_sheet_fields_and_old_json(mode, monkeypatch):
    inputs = [
        {
            "nation": nation,
            "fm_skin_tone": skin,
            "fm_hair_colour": uid % 19,
            "manager": uid % 2 == 0,
        }
        for uid, nation in enumerate((None, 135, 38, 765, 797) * 100)
        for skin in (None, uid % 20)
    ]
    original = traits.sample_eyes

    def without_prior(*args, **kwargs):
        return original(*args, **{**kwargs, "eye_prior": None})

    with monkeypatch.context() as patch:
        patch.setattr(traits, "sample_eyes", without_prior)
        old = [
            sample_sheet("field isolation", uid, 2, palette_mode=mode, **kwargs)
            for uid, kwargs in enumerate(inputs)
        ]
    changed = 0
    for uid, (before, kwargs) in enumerate(zip(old, inputs, strict=True)):
        after = sample_sheet("field isolation", uid, 2, palette_mode=mode, **kwargs)
        restored = CharacterSheet.from_json(before.to_json(), before.base_seed)
        assert restored == before and restored.to_json() == before.to_json()
        changed += before.appearance.eye_primary != after.appearance.eye_primary
        if mode == "free":
            assert after == before
        assert after == replace(
            before,
            eye_colour=after.eye_colour,
            appearance=replace(
                before.appearance,
                eye_primary=after.appearance.eye_primary,
                eye_secondary=after.appearance.eye_secondary,
            ),
        )
    if mode != "free":
        assert changed > 0


def test_legacy_female_sheet_does_not_consult_regional_look(monkeypatch):
    from kitshot.core import man_traits

    def unexpected(*args, **kwargs):
        pytest.fail("legacy v1 must not derive a regional look")

    before = sample_sheet("legacy regional", 42, 1, nation=135, fm_skin_tone=5)
    monkeypatch.setattr(man_traits, "derive_female_look", unexpected)
    after = sample_sheet("legacy regional", 42, 1, nation=135, fm_skin_tone=5, palette_mode=None)
    assert before == after
    assert CharacterSheet.from_json(before.to_json(), before.base_seed) == before
