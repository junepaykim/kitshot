"""V2 identity distributions before the per-model prompt adapters are applied."""

from collections import Counter, defaultdict
from dataclasses import replace
from fractions import Fraction
from math import sqrt

import pytest
from factories import PLAIN_PERSONALITY

from kitshot.core import traits
from kitshot.core.kit_values import Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.settings_values import IMAGE_MODELS, ImageModel
from kitshot.core.shoot import DEFAULT_BACKDROP, ResolvedShot
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import (
    EXPRESSION_V2,
    EYE_COLORS_V2,
    EYE_EFFECTS_V2,
    EYE_SHAPES_V2,
    LEANS_V2,
    lean_matches_expression,
    personality_leans,
    sample_eyes,
)

NATURAL = ("brown", "dark brown", "blue", "green", "amber", "grey")
STYLIZED_WEIGHTS = dict(
    zip(
        (*NATURAL, "aqua", "purple", "red", "pink"),
        (17, 13, 13, 12, 10, 10, 11, 9, 3, 2),
        strict=True,
    )
)
QUIET = {
    "composed",
    "closed mouth",
    "light smile",
    "gentle smile",
    "smirk",
    "stoic",
    "expressionless",
    "focused",
}
OPEN = QUIET | {"determined", "playful", "confident smile", "wry smile", "wink"}
# Photo substitutes may merge two semantic hues into the same broad visible color.
GROUNDED = {
    "brown": "brown",
    "dark brown": "brown",
    "red": "brown",
    "green": "green",
    "blue": "blue",
    "aqua": "blue",
    "grey": "grey",
    "purple": "grey",
    "pink": "amber",
    "amber": "amber",
    "golden": "amber",
}
EFFECT_RATES = {
    # gradient, heterochromia, each pupil effect, sanpaku within eligible shapes
    "faithful": (0, 0, 0, 0),
    "stylized": (0.12, 0.002, 0.005, 0.02),
    "free": (0.20, 0.008, 0.03, 0.04),  # heterochromia cut by FEAT-022
}


def assert_rate(observed, denominator, probability, *, standard_errors=3.5):
    # Use three errors for the ticket's effect targets. The larger simultaneous
    # family of hue-frequency checks uses its original 3.5-error tolerance.
    expected = probability * denominator
    tolerance = standard_errors * sqrt(denominator * probability * (1 - probability))
    assert abs(observed - expected) <= tolerance, (observed, denominator, probability)


@pytest.mark.parametrize("mode", EFFECT_RATES)
@pytest.mark.parametrize("male", [False, True], ids=["woman", "man"])
def test_unrestricted_eye_distributions_and_eligibility(mode, male):
    total = 20_000
    colors = Counter()
    irises = Counter()
    pupils = Counter()
    expressions_by_shape = defaultdict(set)
    intensity_by_color = defaultdict(set)
    sanpaku_eligible = sanpaku_count = wink_eligible = winks = 0

    for seed in range(total):
        eyes = sample_eyes(seed, mode, male=male)
        colors[eyes.eye_primary] += 1
        irises[eyes.iris_effect] += 1
        pupils[eyes.pupil_shape] += 1
        expressions_by_shape[eyes.eye_shape].add(eyes.expression)
        intensity_by_color[eyes.eye_primary].add(eyes.eye_intensity)

        eligible = eyes.eye_shape in ("tsurime", "jitome")
        sanpaku_eligible += eligible
        sanpaku_count += eyes.sanpaku
        assert eligible or not eyes.sanpaku
        quiet = eyes.eye_shape in ("half-closed", "jitome")
        if quiet:
            assert eyes.expression in QUIET
        else:
            assert eyes.expression in OPEN

        two_eyes = eyes.sanpaku or eyes.iris_effect != "plain" or eyes.pupil_shape != "plain"
        assert eyes.both_eyes_visible == two_eyes
        if not quiet and not two_eyes:
            wink_eligible += 1
        if eyes.expression == "wink":
            assert not quiet and not two_eyes
            winks += 1

        if eyes.iris_effect == "heterochromia":
            assert eyes.pupil_shape == "plain"
            assert eyes.eye_secondary in EYE_COLORS_V2
            assert GROUNDED[eyes.eye_primary] != GROUNDED[eyes.eye_secondary]
            for photo in (False, True):
                left = EYE_COLORS_V2[eyes.eye_primary]
                right = EYE_COLORS_V2[eyes.eye_secondary]
                left_words = left.photo if photo else left.illustration
                right_words = right.photo if photo else right.illustration
                assert f"left iris is {left_words}" in eyes.iris_words(photo=photo)
                assert f"right is {right_words}" in eyes.iris_words(photo=photo)
        else:
            assert eyes.eye_secondary is None

    gradient, heterochromia, each_pupil, sanpaku = EFFECT_RATES[mode]
    assert_rate(irises["gradient"], total, gradient, standard_errors=3)
    assert_rate(irises["heterochromia"], total, heterochromia, standard_errors=3)
    for choice in ("slit", "ringed"):
        assert_rate(pupils[choice], total, each_pupil, standard_errors=3)
    assert_rate(sanpaku_count, sanpaku_eligible, sanpaku, standard_errors=3)
    assert 0 < winks < 0.012 * wink_eligible
    shapes = {"round", "tareme", "tsurime", "half-closed"}
    if mode != "faithful":
        shapes.add("jitome")
    assert set(expressions_by_shape) == shapes
    for shape, expressions in expressions_by_shape.items():
        assert expressions == (QUIET if shape in ("half-closed", "jitome") else OPEN)

    if mode == "faithful":
        assert set(colors) == set(NATURAL)
    elif mode == "stylized":
        assert set(colors) == set(STYLIZED_WEIGHTS)
        for color, weight in STYLIZED_WEIGHTS.items():
            assert_rate(colors[color], total, weight / 100)
    else:
        assert set(colors) == set(GROUNDED)
        for color, count in colors.items():
            assert_rate(count, total, 1 / len(GROUNDED))
            assert len(intensity_by_color[color]) > 1
            assert None not in intensity_by_color[color]


def test_all_eye_catalog_entries_have_three_explicit_projections():
    assert set(EXPRESSION_V2) == OPEN
    for catalog in (EXPRESSION_V2, EYE_COLORS_V2, EYE_EFFECTS_V2, EYE_SHAPES_V2):
        for name, entry in catalog.items():
            assert entry.tag and entry.photo and entry.illustration, name
            assert not any(c in entry.illustration + entry.photo for c in "{}+→")
    assert EYE_EFFECTS_V2["slit"].tag == "slit pupils"
    assert "round pupils" in EYE_EFFECTS_V2["slit"].photo
    assert "limbal" in EYE_EFFECTS_V2["ringed"].photo


@pytest.mark.parametrize(
    ("mode", "gender", "uid"),
    [
        ("stylized", "woman", 51),
        ("stylized", "man", 279),
        ("free", "woman", 83),
        ("free", "man", 2),
    ],
)
def test_ringed_sheet_projects_through_each_portrait_target(mode, gender, uid):
    sheet = traits.sample_sheet("ringed", uid, 1, palette_mode=mode)
    man = sample_man_sheet("ringed", uid, 1, palette_mode=mode)
    selected = man if gender == "man" else sheet
    assert selected.appearance.pupil_shape == "ringed"
    prose_art = ImageModel("Illustrated prose", "fixture", False, True, True, dialect="sentences")
    shot = ResolvedShot("upper", gaze="away")
    for model in (*IMAGE_MODELS.values(), prose_art):
        prompt = portrait_prompt(
            model,
            gender,
            sheet=sheet,
            man=man,
            wording="W06",
            age=31,
            wear=Kit(shirt=("red",)),
            pose=shot,
            shot=shot,
            backdrop=DEFAULT_BACKDROP,
            framing="varied",
        )
        assert prompt is not None
        if model.dialect == "tags":
            art, grounded = "ringed eyes", "subtle limbal rings"
        else:
            art, grounded = "concentric iris rings", "subtle limbal rings around round pupils"
        uses_grounded = model.photo or (gender == "man" and mode == "stylized")
        assert (art in prompt.positive) == (not uses_grounded)
        if model.dialect == "tags" and not model.photo:
            # Danbooru has no subtle-rings tag; a grounded man keeps the default iris.
            assert grounded not in prompt.positive
        else:
            assert (grounded in prompt.positive) == uses_grounded


@pytest.mark.parametrize(
    "overlay",
    [
        {"iris_effect": "heterochromia", "eye_secondary": "green"},
        {"iris_effect": "gradient"},
        {"pupil_shape": "slit"},
        {"pupil_shape": "ringed"},
        {"eye_shape": "jitome", "sanpaku": True},
    ],
)
def test_each_two_eye_effect_replaces_an_otherwise_occluding_fringe(monkeypatch, overlay):
    before = traits.sample_sheet("one-eye", 26, 1, palette_mode="free").appearance
    assert before.fringe == "hair over one eye" and not before.both_eyes_visible
    original = traits.sample_eyes

    def force_overlay(*args, **kwargs):
        return replace(original(*args, **kwargs), **overlay)

    monkeypatch.setattr(traits, "sample_eyes", force_overlay)
    after = traits.sample_sheet("one-eye", 26, 1, palette_mode="free").appearance
    assert after.both_eyes_visible and after.fringe != "hair over one eye"
    assert (after.base_cut, after.texture) == (before.base_cut, before.texture)


@pytest.mark.parametrize("mode", ["stylized", "free"])
def test_pupil_probability_reserves_its_unconditional_mass_after_heterochromia(mode, monkeypatch):
    # Inspect the actual sampling weights. A conditional/unconditional mix-up can
    # be smaller than the sampling error in a 20,000-sheet draw.
    weights = {}
    original_pick = traits.pick

    def inspect(options, *key):
        if key[-1] in ("iris", "pupil"):
            weights[key[-1]] = {k: v.weight for k, v in options.items()}
            return "plain"
        return original_pick(options, *key)

    monkeypatch.setattr(traits, "pick", inspect)
    sample_eyes(19, mode)
    iris, pupil = weights["iris"], weights["pupil"]
    non_heterochromia = 1 - Fraction(iris["heterochromia"], sum(iris.values()))
    for name in ("slit", "ringed"):
        unconditional = non_heterochromia * Fraction(pupil[name], sum(pupil.values()))
        assert unconditional == Fraction(str(EFFECT_RATES[mode][2]))


def test_rounding_masks_only_tsurime_and_clears_its_overlays():
    seen = set()
    saw_sanpaku = False
    for seed in range(1800):
        before = sample_eyes(seed, "free")
        after = sample_eyes(seed, "free", round_eyes=1)
        seen.add(before.eye_shape)
        if before.eye_shape == "tsurime":
            assert after.eye_shape == "round" and not after.sanpaku
            assert after.eye_primary == before.eye_primary
            assert (
                after.iris_effect == before.iris_effect and after.pupil_shape == before.pupil_shape
            )
            assert after.expression in OPEN
            saw_sanpaku |= before.sanpaku
        else:
            assert after == before
    assert seen == set(EYE_SHAPES_V2) and saw_sanpaku


def test_male_faithful_respects_the_look_prior_including_hazel_to_amber():
    many = Counter(
        sample_eyes(
            seed, "faithful", male=True, eye_prior={"dark brown": 7, "hazel": 3}
        ).eye_primary
        for seed in range(2000)
    )
    assert set(many) == {"dark brown", "amber"}
    assert_rate(many["amber"], 2000, 0.3)


# Independently spell out the ticket's ten thresholds and both members of the
# weighted pair. High adaptability has a quiet primary and an open-only secondary.
LEAN_CONTRACT = {
    ("controversy", True, 10): ("wry smile", "smirk"),
    ("ambition", True, 15): ("determined", "focused"),
    ("pressure", True, 14): ("confident smile", "composed"),
    ("professionalism", True, 16): ("focused", "stoic"),
    ("temperament", True, 19): ("composed", "expressionless"),
    ("professionalism", False, 9): ("playful", "smirk"),
    ("adaptability", True, 19): ("light smile", "playful"),
    ("sportsmanship", True, 14): ("gentle smile", "light smile"),
    ("pressure", False, 8): ("closed mouth", "composed"),
    ("adaptability", False, 7): ("stoic", "closed mouth"),
}


@pytest.mark.parametrize("shape", ["round", "jitome", "half-closed"])
def test_expression_pairs_apply_to_every_eligible_member_after_shape_mask(shape, monkeypatch):
    actual = {
        (lean.attribute, lean.high, lean.cut): (lean.expression, lean.secondary)
        for lean in LEANS_V2
    }
    assert actual == LEAN_CONTRACT
    assert personality_leans(PLAIN_PERSONALITY, appearance_schema=2) == ()
    original_pick = traits.pick
    expression_weights = {}

    def inspect(options, *key):
        if key[-1] == "shape":
            return shape
        if key[-1] == "expression":
            expression_weights.clear()
            expression_weights.update({k: v.weight for k, v in options.items()})
        return original_pick(options, *key)

    monkeypatch.setattr(traits, "pick", inspect)
    neutral = sample_eyes(201, "stylized")
    base_weights = expression_weights.copy()
    for lean in LEANS_V2:
        personality = replace(PLAIN_PERSONALITY, **{lean.attribute: lean.cut})
        assert personality_leans(personality, appearance_schema=2) == (lean,)
        assert (
            sample_eyes(201, "stylized", personality=personality, personality_weight=0) == neutral
        )
        assert expression_weights == base_weights
        sample_eyes(201, "stylized", personality=personality, personality_weight=3)
        pair = {lean.expression, lean.secondary}
        assert set(expression_weights) & pair
        assert "wink" not in pair
        for expression in EXPRESSION_V2:
            assert lean_matches_expression(lean, expression) == (expression in pair)
        assert expression_weights == {
            name: weight * (4 if name in pair else 1) for name, weight in base_weights.items()
        }


def test_stylized_male_prior_preserves_natural_proportions_and_reserved_chromatic_mass():
    counts = Counter(
        sample_eyes(
            seed, "stylized", male=True, eye_prior={"dark brown": 7, "hazel": 3}
        ).eye_primary
        for seed in range(20_000)
    )
    expected = {
        "dark brown": 0.75 * 0.7,
        "amber": 0.75 * 0.3,
        "aqua": 0.11,
        "purple": 0.09,
        "red": 0.03,
        "pink": 0.02,
    }
    assert set(counts) == set(expected)
    for name, share in expected.items():
        assert_rate(counts[name], 20_000, share)


@pytest.mark.parametrize("nation,skin", [(135, 5), (116, 5), (38, 17)])
@pytest.mark.parametrize("mode", ["faithful", "stylized", "free"])
def test_female_regional_eye_distribution(nation, skin, mode):
    total = 6000
    counts = Counter(
        traits.sample_sheet(
            "regional eyes", uid, 1, nation=nation, fm_skin_tone=skin, palette_mode=mode
        ).appearance.eye_primary
        for uid in range(total)
    )
    expected = {"brown": 0.3, "dark brown": 0.7}
    if mode == "stylized":
        expected = {name: weight * 0.75 for name, weight in expected.items()}
        expected.update(aqua=0.11, purple=0.09, red=0.03, pink=0.02)
    elif mode == "free":
        expected = dict.fromkeys(EYE_COLORS_V2, 1 / len(EYE_COLORS_V2))
    assert set(counts) == set(expected)
    for name, share in expected.items():
        assert_rate(counts[name], total, share, standard_errors=4.5)


@pytest.mark.parametrize(
    "nation,skin,expected",
    [
        (797, 0, {"blue", "green", "grey", "amber", "brown"}),
        (765, 17, {"brown", "dark brown"}),
    ],
)
def test_female_faithful_eyes_follow_complexion_compatible_regional_look(nation, skin, expected):
    counts = Counter(
        traits.sample_sheet(
            "regional eyes", uid, 1, nation=nation, fm_skin_tone=skin, palette_mode="faithful"
        ).appearance.eye_primary
        for uid in range(6000)
    )
    assert expected <= counts.keys()
    if nation == 797:
        # The fair-skinned Nordic pool is predominantly Northern European.
        assert sum(counts[color] for color in expected) >= 0.99 * counts.total()
        assert all(counts[color] >= 0.08 * counts.total() for color in expected)
    else:
        assert set(counts) == expected
