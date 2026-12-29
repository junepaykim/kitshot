"""Z-Image-only anatomy, physique and editorial wording contracts."""

from hashlib import sha256
from itertools import product

import pytest

from kitshot.core.body import BodyThresholds
from kitshot.core.face_structure import FaceRealism
from kitshot.core.hair_catalog import BASE_CUTS
from kitshot.core.man_traits import LOOKS, REGIONS, WORLD
from kitshot.core.nations import region_of
from kitshot.core.shoot import Backdrop
from kitshot.core.swatch import expanded_hair_shade, skin_key
from kitshot.core.zimage_anatomy import (
    EDITORIAL_LIGHTING_SETUPS,
    age_maturity_skin_sentence,
    derive_female_look,
    documentary_descriptor,
    ears_visible,
    join_oxford,
    resolve_zimage_body,
    seamless_backdrop_sentence,
    select_combinatorial_anatomy,
    select_editorial_lighting,
)


@pytest.mark.parametrize(
    "tier,cap", [("standard", 3), ("ordinary", 3), ("distinctive", 4), ("characterful", 5)]
)
@pytest.mark.parametrize("male", [True, False])
def test_anatomy_seeded_axes_and_visibility(tier, cap, male):
    realism = FaceRealism(tier)
    combinations = set()
    for seed in range(100):
        kwargs = {"male": male, "age": 28, "realism": realism, "body_bias": "broad"}
        anatomy = select_combinatorial_anatomy(seed, **kwargs)
        assert anatomy == select_combinatorial_anatomy(seed, **kwargs)
        assert len(anatomy.cues) == len(anatomy.axes) <= cap
        combinations.add(anatomy.cues)
        hidden = select_combinatorial_anatomy(seed, **kwargs, ears_visible=False)
        assert "ears" not in hidden.axes
        beard = select_combinatorial_anatomy(seed, **kwargs, facial_hair="full beard")
        assert "jaw" not in beard.axes
        youth = select_combinatorial_anatomy(seed, **(kwargs | {"age": 17}))
        assert "jaw" not in youth.axes
        prose = " ".join((*youth.cues, youth.grooming_nuance))
        for word in (
            "jawline",
            "hooked nose",
            "brow ridge",
            "gaunt",
            "hollow-cheeked",
            "uneven natural hairline",
        ):
            assert word not in prose
    assert len(combinations) > 20


def test_ears_visibility_uses_catalog_families():
    exposed = {
        "bald",
        "buzz",
        "very short",
        "pixie",
        "crew",
        "textured crop",
        "undercut",
        "fade",
        "taper fade",
        "slicked back",
        "quiff",
        "pompadour",
        "side part",
        "mullet",
        "locs",
        "cornrows",
        "afro",
        "twists",
    }
    exposed.update(
        name
        for name, cut in BASE_CUTS.items()
        if cut.family in {"ponytail", "bun", "braid", "twintails"}
    )
    assert {name for name in BASE_CUTS if ears_visible(name)} == exposed
    assert not ears_visible("bob")
    assert not ears_visible("curtain cut")
    assert not ears_visible("half-up bun")


def test_body_coupling_defaults_and_custom_thresholds():
    kwargs = {"base_seed": 3, "male": True, "age": 27, "realism": FaceRealism()}
    broad = resolve_zimage_body(**kwargs, height_cm=193, strength=16)
    assert (broad.height_band, broad.strength_band, broad.anatomy_bias) == (
        "tall",
        "muscular",
        "broad",
    )
    assert broad.opener_phrase == "tall, broad-shouldered, powerfully built"
    mid = resolve_zimage_body(**kwargs, height_cm=188, strength=13)
    assert (mid.height_band, mid.strength_band) == ("tall_mid", "solid_mid")
    custom = resolve_zimage_body(
        **kwargs,
        height_cm=188,
        strength=13,
        body=BodyThresholds(tall_from_cm=185, muscular_strength_from=12),
    )
    assert (custom.height_band, custom.strength_band) == ("tall", "muscular")
    fallback = resolve_zimage_body(**kwargs, sheet_height="short", sheet_build="slim")
    assert (fallback.height_band, fallback.strength_band, fallback.anatomy_bias) == (
        "short",
        "slim",
        "slim",
    )


@pytest.mark.parametrize("male", [True, False])
@pytest.mark.parametrize("age", [17, 28])
def test_body_youth_and_banned_traits(male, age):
    kwargs = {"base_seed": 29, "male": male, "age": age, "realism": FaceRealism("characterful")}
    broad = resolve_zimage_body(
        **kwargs, height_cm=193, strength=18, banned_traits={"tall", "muscular"}
    )
    assert (broad.height_band, broad.strength_band) == ("average", "average")
    assert not any(
        word in broad.opener_phrase for word in ("tall", "muscular", "powerfully built", "stocky")
    )
    slim = resolve_zimage_body(**kwargs, height_cm=166, strength=3, banned_traits={"short", "slim"})
    assert (slim.height_band, slim.strength_band) == ("average", "average")
    for seed in range(16):
        for height in (180, 193):
            limited = resolve_zimage_body(
                **{**kwargs, "base_seed": seed},
                height_cm=height,
                strength=3,
                banned_traits={"slim"},
            )
            assert limited.anatomy_bias != "slim"
            assert not any(
                word in limited.opener_phrase
                for word in ("lean", "rangy", "narrow", "slender", "lanky")
            )
    if age < 19:
        youth = resolve_zimage_body(**kwargs, height_cm=166, strength=18)
        assert youth.opener_phrase == "compact, sturdy-framed"


@pytest.mark.parametrize("nation", [None, 765, 1651, 135, 0])
def test_female_look_prefers_compatible_complexion(nation):
    region = region_of(nation)
    pool = REGIONS[region] if region else WORLD
    for step in range(20):
        depth = skin_key(step, male=True)
        compatible = {name for name in pool if depth in LOOKS[name].skin}
        for seed in range(10):
            look = derive_female_look(seed, nation, skin_step=step)
            assert look in (compatible or pool.keys())
            assert look == derive_female_look(seed, nation, skin_step=step)


@pytest.mark.parametrize(
    "age,expected",
    [
        (17, "smooth and unlined"),
        (19, "fine visible pores"),
        (25, "expression lines"),
        (32, "faint laugh lines"),
        (40, "forehead creases"),
        (53, "forehead furrows"),
        (None, "fine pores"),
    ],
)
def test_age_maturity_bands(age, expected):
    sentence = age_maturity_skin_sentence(
        age, poss="Her", realistic=True, skin_desc="light beige", mark_phrase="freckles"
    )
    assert expected in sentence
    assert sentence.endswith(", marked by freckles.")


@pytest.mark.parametrize(
    "age,male,expected",
    [
        (18, True, "plain-featured"),
        (19, True, "rugged, plain-featured"),
        (45, False, "plain-featured"),
        (None, True, "plain-featured"),
    ],
)
def test_documentary_anchor(age, male, expected):
    assert documentary_descriptor(FaceRealism("characterful"), male=male, age=age) == expected
    assert (
        documentary_descriptor(FaceRealism("distinctive"), male=male, age=age) == "plain-featured"
    )
    assert documentary_descriptor(FaceRealism(), male=male, age=age) == ""


def test_round_two_lighting_and_backdrops():
    selected = {select_editorial_lighting(47, version, role="player") for version in range(1, 100)}
    assert selected == set(EDITORIAL_LIGHTING_SETUPS)
    for _, words in selected:
        assert "85mm portrait lens" in words
        assert not any(forbidden in words for forbidden in ("softbox", "broadcast", "catchlights"))
    for kind, colors in [
        ("plain", ("grey",)),
        ("gradient", ("pink",)),
        ("two-tone", ("red", "grey")),
    ]:
        prose = seamless_backdrop_sentence(Backdrop(kind, colors))
        assert prose.startswith("A seamless, uninterrupted ")
        assert prose.endswith("studio background filling the entire frame")
        assert all(color in prose for color in colors)


def test_expanded_shade_words_and_grammar():
    assert expanded_hair_shade("flax") == "flaxen blonde"
    assert expanded_hair_shade("espresso", photo=True) == "espresso brown"
    assert (
        expanded_hair_shade("midnight blue", photo=True) == "nearly black with a midnight-blue cast"
    )
    assert expanded_hair_shade("midnight blue", photo=True, free=True) == "midnight blue"
    assert (
        join_oxford(["a broad nose", "full brows", "a wide face"])
        == "a broad nose, full brows, and a wide face"
    )


@pytest.mark.parametrize("look", ["east asian", "southeast asian"])
@pytest.mark.parametrize("tier", ["standard", "ordinary", "distinctive", "characterful"])
@pytest.mark.parametrize(
    "male,age,facial_hair",
    [
        (True, 28, "none"),
        (True, 28, "full beard"),
        (True, 18, "none"),
        (False, 28, "none"),
        (False, 18, "none"),
        (False, None, "none"),
    ],
)
def test_regional_anatomy_options(look, tier, male, age, facial_hair):
    seen = set()
    for seed in range(1000):
        kwargs = {
            "male": male,
            "age": age,
            "realism": FaceRealism(tier),
            "facial_hair": facial_hair,
        }
        anatomy = select_combinatorial_anatomy(seed, **kwargs, look=look)
        assert anatomy == select_combinatorial_anatomy(seed, **kwargs, look=look)
        baseline = select_combinatorial_anatomy(seed, **kwargs)
        assert anatomy.axes.keys() == baseline.axes.keys()
        if tier in ("standard", "ordinary"):
            assert anatomy == baseline
        for axis in anatomy.axes.keys() - {"nose", "brows"}:
            assert anatomy.axes[axis] == baseline.axes[axis]
        text = " ".join((*anatomy.cues, anatomy.grooming_nuance))
        assert not any(
            term in text
            for term in (
                "hooked",
                "aquiline",
                "high-bridged",
                "prominent brow ridge",
                "deep-set eyes",
                "weak receding chin",
                "blotchy skin",
                "acne scars",
                "overweight",
            )
        )
        if facial_hair == "full beard" or (age is not None and age < 19):
            assert "jaw" not in anatomy.axes
        if age is not None and age < 19:
            assert not any(
                term in text for term in ("gaunt", "hollow-cheeked", "uneven natural hairline")
            )
        seen.update(anatomy.axes.values())
    if tier == "distinctive" and (age is None or age >= 19):
        assert "low_wide" in seen
    if tier == "characterful":
        if male and age is not None and age >= 19:
            assert {"thick_straight", "uneven_sparse", "wide_low", "broad_bulbous"} <= seen
        else:
            assert {"thick_uneven", "heavy_asym", "short_fleshy", "large_round"} <= seen


def _nonregional_anatomy_digest():
    digest = sha256()
    for seed, tier, male, age, bias, beard in product(
        range(100),
        ("standard", "ordinary", "distinctive", "characterful"),
        (True, False),
        (17, 28, None),
        ("neutral", "slim", "broad"),
        ("none", "full beard"),
    ):
        kwargs = {
            "male": male,
            "age": age,
            "realism": FaceRealism(tier),
            "body_bias": bias,
            "facial_hair": beard,
        }
        baseline = select_combinatorial_anatomy(seed, **kwargs)
        for look in LOOKS.keys() - {"east asian", "southeast asian"}:
            assert select_combinatorial_anatomy(seed, **kwargs, look=look) == baseline
        digest.update(repr(baseline).encode())
    return digest.hexdigest()


def test_nonregional_anatomy_freeze():
    # FEAT-044 baseline: cue text, keys, ordering, trim and grooming.
    assert (
        _nonregional_anatomy_digest()
        == "4e62007a0a68c45f30052983e6307944a50a8c27c467ce423521d0b2b24d59a8"
    )
