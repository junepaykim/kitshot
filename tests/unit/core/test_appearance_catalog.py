"""V2 hair cuts, their attach points, projections and independently seeded masks."""

from collections import Counter

import pytest

from kitshot.core.hair_catalog import (
    BASE_CUTS,
    HAIR_DETAILS,
    HAIR_FRINGES,
    HAIR_TEXTURES,
    WOMAN_TIED_FRINGES,
    HairLength,
    cut_fringe_weights,
    legacy_hair_style,
    legacy_ornament,
)
from kitshot.core.man_traits import LOOKS, sample_hair_structure
from kitshot.core.settings_values import PALETTE_MODES


def test_every_catalog_entry_has_words_in_all_three_dialects_and_declares_eligibility():
    for bank in (
        HAIR_TEXTURES,
        HAIR_FRINGES,
        HAIR_DETAILS,
        {k: c.words for k, c in BASE_CUTS.items()},
    ):
        for name, words in bank.items():
            assert name and words.modes and set(words.modes) <= set(PALETTE_MODES)
            for phrase in (words.tags, words.illustration, words.photo):
                assert phrase.strip() and "{" not in phrase and "→" not in phrase
    for cut in BASE_CUTS.values():
        assert cut.woman_style or cut.man_style
        assert cut.textures and set(cut.textures) <= HAIR_TEXTURES.keys()
        assert cut.shape.fringes and set(cut.shape.fringes) <= HAIR_FRINGES.keys()
        assert set(cut.shape.details) <= HAIR_DETAILS.keys()
        for mode in cut.words.modes:
            assert mode in HAIR_FRINGES[cut.shape.fringes[0]].modes
            assert mode in HAIR_TEXTURES[cut.textures[0]].modes
    assert set(HAIR_DETAILS["none"].modes) == set(PALETTE_MODES)


def test_geometry_excludes_incompatible_forehead_nape_and_ornaments():
    tied = {"ponytail", "bun", "half up", "braid", "twintails"}
    for name, cut in BASE_CUTS.items():
        if cut.family in tied:
            assert cut.shape.crown >= HairLength.NAPE and cut.shape.nape >= HairLength.NAPE
        if cut.family in ("swept back", "ponytail", "bun", "braid", "twintails"):
            assert set(cut.shape.fringes) <= {"forehead", "pinned back"}
        if cut.family == "bun":
            assert "ponytail" not in cut.words.tags
        if name in ("bald", "buzz", "very short", "pixie"):
            assert not cut.shape.details and not cut.shape.tuckable
            assert set(cut.shape.fringes) <= {"none", "forehead", "short", "choppy"}
        if "ribbon" in cut.shape.details:
            assert cut.shape.crown >= HairLength.NAPE
    hime = BASE_CUTS["hime"]
    assert hime.textures == ("straight",) and hime.shape.fringes == ("blunt",)
    assert BASE_CUTS["curtain cut"].shape.fringes == ("parted",)
    assert BASE_CUTS["bald"].textures == BASE_CUTS["bald"].shape.fringes == ("none",)
    assert BASE_CUTS["undercut"].shape.crown >= HairLength.EAR


@pytest.mark.parametrize("mode", PALETTE_MODES)
@pytest.mark.parametrize("male", (True, False))
def test_seeded_structure_reaches_every_eligible_base_and_respects_its_mask(mode, male):
    # No look restriction here, so every texture can be drawn.
    eligible = {
        name
        for name, cut in BASE_CUTS.items()
        if mode in cut.words.modes
        and (cut.man_style if male else cut.woman_style)
        and (cut.man_weight if male else cut.woman_weight)  # cornrows: no woman (FEAT-020)
    }
    sampled = set()
    both_eyes_fringe = set()
    for seed in range(3000):
        hair = sample_hair_structure(seed, mode, male=male)
        cut = BASE_CUTS[hair.base_cut]
        sampled.add(hair.base_cut)
        assert hair.texture in cut.textures
        assert hair.fringe in cut_fringe_weights(hair.base_cut, male=male)
        assert hair.hair_detail == "none" or hair.hair_detail in cut.shape.details
        assert (
            mode in HAIR_FRINGES[hair.fringe].modes and mode in HAIR_DETAILS[hair.hair_detail].modes
        )
        assert legacy_hair_style(hair.base_cut, male=male)
        clear = sample_hair_structure(seed, mode, male=male, both_eyes=True)
        assert (clear.base_cut, clear.texture) == (hair.base_cut, hair.texture)
        both_eyes_fringe.add(clear.fringe)
    assert sampled == eligible
    assert "hair over one eye" not in both_eyes_fringe


def test_details_are_rare_and_honor_banned_trait_aliases():
    details = Counter()
    rare_fringe = False
    for seed in range(5000):
        hair = sample_hair_structure(seed, "free")
        details[hair.hair_detail] += 1
        rare_fringe |= hair.fringe == "hair over one eye"
        banned = sample_hair_structure(seed, "free", banned_traits=("clip", "ribbon", "hairband"))
        assert (banned.base_cut, banned.texture, banned.fringe) == (
            hair.base_cut,
            hair.texture,
            hair.fringe,
        )
        assert banned.hair_detail in ("none", "ahoge")
    assert set(details) == set(HAIR_DETAILS) and rare_fringe
    assert 0.85 < details["none"] / details.total() < 1
    assert legacy_ornament("hairclip") == legacy_ornament("hairpin") == "clip"


@pytest.mark.parametrize(
    ("mode", "low", "high"),
    [("faithful", 0.70, 0.85), ("stylized", 0.52, 0.67), ("free", 0.35, 0.50)],
)
def test_mens_short_shaped_and_natural_cuts_are_weighted_by_mode(mode, low, high):
    families = {"crop", "fade", "swept back", "parted cut", "clipped", "natural styles"}
    natural_counts = {}
    for look_name in ("east asian", "west african"):
        look = LOOKS[look_name]
        cuts = (sample_hair_structure(seed, mode, male=True, look=look) for seed in range(2000))
        counts = Counter(BASE_CUTS[cut.base_cut].family for cut in cuts)
        assert low < sum(counts[f] for f in families) / counts.total() < high
        natural_counts[look_name] = counts["natural styles"]
    if mode != "free":
        # The West African look's natural-texture prior favours them; the East Asian has none.
        assert natural_counts["west african"] > 1.5 * natural_counts["east asian"]


@pytest.mark.parametrize("mode", ("faithful", "stylized"))
def test_look_applies_weights_within_each_compatible_male_cut(mode):
    # This look has 9:1 straight:wavy hair. Both textures suit the shoulder-length
    # cut, so each eligible sample retains the look's relative texture weights.
    east = LOOKS["east asian"]
    west = LOOKS["west african"]
    counts = Counter()
    curly_cuts = set()
    for seed in range(4000):
        hair = sample_hair_structure(seed, mode, male=True, look=east)
        if BASE_CUTS[hair.base_cut].textures[:3] == ("straight", "wavy", "curly"):
            counts[hair.texture] += 1
        # The look's "afro" prior is drawn as curly hair: coily is retired (FEAT-016).
        curly = sample_hair_structure(seed, mode, male=True, look=west)
        if curly.base_cut != "bald":
            assert curly.texture == "curly"
            curly_cuts.add(curly.base_cut)
    assert set(counts) == {"straight", "wavy"} and 0.87 < counts["straight"] / counts.total() < 0.93
    assert {
        "crew",
        "textured crop",
        "taper fade",
        "locs",
        "afro",
        "cornrows",
        "low ponytail",
    } <= curly_cuts
    east_free = [sample_hair_structure(s, "free", male=True, look=east) for s in range(300)]
    west_free = [sample_hair_structure(s, "free", male=True, look=west) for s in range(300)]
    assert east_free == west_free
    textures = {h.texture for h in east_free}
    assert {"straight", "wavy", "curly"} <= textures and "coily" not in textures


TIED_CUTS = {
    name
    for name, cut in BASE_CUTS.items()
    if cut.shape.fringes == ("forehead", "pinned back") and name != "locs"
}


@pytest.mark.parametrize("mode", PALETTE_MODES)
def test_a_womans_tied_cut_wears_an_ordinary_fringe(mode):
    """FEAT-020 follow-up (user, 2026-12-08): ponytails, buns, braids and twintails take
    swept, parted, curtain, wispy or blunt bangs; pinned back is a fifth as likely."""
    assert TIED_CUTS >= {"high ponytail", "short ponytail", "single bun", "twin braids"}
    fringes: Counter[str] = Counter()
    for seed in range(12_000):
        hair = sample_hair_structure(seed, mode)
        if hair.base_cut in TIED_CUTS:
            fringes[hair.fringe] += 1
        elif hair.base_cut == "locs":
            assert hair.fringe in ("forehead", "pinned back")
    assert set(fringes) == set(WOMAN_TIED_FRINGES)
    ordinary = sum(n for f, n in fringes.items() if f != "pinned back") / 6
    assert 0.12 <= fringes["pinned back"] / ordinary <= 0.3


@pytest.mark.parametrize("mode", PALETTE_MODES)
def test_men_keep_the_tied_fringes_and_women_never_get_cornrows(mode):
    for seed in range(6_000):
        man = sample_hair_structure(seed, mode, male=True)
        if man.base_cut in TIED_CUTS or man.base_cut == "locs":
            assert man.fringe in ("forehead", "pinned back")
        assert sample_hair_structure(seed, mode).base_cut != "cornrows"
    # A stored woman's sheet with cornrows still has its legacy style.
    assert legacy_hair_style("cornrows", male=False) == "braid"
