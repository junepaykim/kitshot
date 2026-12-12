"""FEAT-022: no crew cut on an anime woman, rarer heterochromia and rarer French braids."""

from __future__ import annotations

from dataclasses import replace
from math import sqrt

import pytest

from kitshot.core import man_traits, traits
from kitshot.core.hair_catalog import BASE_CUTS, CUT_WEIGHT, DEFAULT_TEXTURES
from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import anime_prompt
from kitshot.core.man_traits import sample_hair_structure, sample_man_sheet
from kitshot.core.prompt import build_prompt, drawn_appearance
from kitshot.core.settings_values import PALETTE_MODES
from kitshot.core.shoot import DEFAULT_BACKDROP, ResolvedShot
from kitshot.core.style import portrait_prompt
from kitshot.core.traits import sample_eyes, sample_sheet

HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
BRAIDS = [name for name, cut in BASE_CUTS.items() if cut.family == "braid"]


# --- crew cut ---------------------------------------------------------------------------------


def _crew_woman(uid: int):
    sheet = sample_sheet("feat22", uid, 1, palette_mode="stylized")
    identity = replace(sheet.appearance, base_cut="crew", fringe="forehead", hair_detail="none")
    return replace(sheet, appearance=identity)


@pytest.mark.parametrize("uid", range(6))
def test_an_anime_woman_is_never_drawn_with_a_crew_cut(uid: int) -> None:
    sheet = _crew_woman(uid)
    identity = sheet.appearance
    drawn = drawn_appearance(identity, photo=False, male=False)
    assert drawn.base_cut == "pixie"
    assert drawn.texture in BASE_CUTS["pixie"].textures
    assert drawn.fringe in BASE_CUTS["pixie"].shape.fringes
    assert sheet.appearance.base_cut == "crew"  # the sheet keeps its assigned cut
    tags = build_prompt(sheet, "W07", HOME, "").positive
    assert "crew cut" not in tags and "pixie cut" in tags

    # A photograph of the same sheet keeps the crew cut.
    assert drawn_appearance(identity, photo=True, male=False) == identity
    photo = portrait_prompt(
        "realvis", "woman", sheet=sheet, man=None, wording="W07", age=24, wear=HOME,
        pose="", backdrop=DEFAULT_BACKDROP, framing="varied", image_version=1,
    )  # fmt: skip
    assert photo is not None and BASE_CUTS["crew"].words.photo in photo.positive


def test_an_anime_man_keeps_his_crew_cut() -> None:
    man = sample_man_sheet("feat22", 4, 1, palette_mode="stylized", nation=5)
    crew = replace(man.appearance, base_cut="crew", fringe="forehead", hair_detail="none")
    assert drawn_appearance(crew, photo=False, male=True) == crew
    tags = anime_prompt(replace(man, appearance=crew), 25, HOME, ResolvedShot("upper")).positive
    assert "crew cut" in tags


# --- heterochromia ----------------------------------------------------------------------------


def _parts(mode: str) -> dict[str, int]:
    return {name: option.weight for name, option in traits._IRIS_OPTIONS[mode].items()}


def test_heterochromia_is_a_rare_accent_in_each_palette_mode() -> None:
    assert _parts("faithful") == {"plain": 1000}
    for mode, parts in (("stylized", 2), ("free", 8)):
        weights = _parts(mode)
        assert sum(weights.values()) == 1000
        assert weights["heterochromia"] == parts
        # The pupil table holds the rest, so slit and ringed keep their unconditional rates.
        assert sum(o.weight for o in traits._PUPIL_OPTIONS[mode].values()) == 1000 - parts


@pytest.mark.parametrize(("mode", "rate"), [("faithful", 0), ("stylized", 0.002), ("free", 0.008)])
def test_sampled_heterochromia_rate_meets_its_target(mode: str, rate: float) -> None:
    total = 30_000
    odd = sum(
        sample_eyes(seed, mode, male=male).iris_effect == "heterochromia"
        for seed in range(total // 2)
        for male in (False, True)
    )
    tolerance = 3 * sqrt(total * rate * (1 - rate))
    assert abs(odd - rate * total) <= tolerance, (odd, total, rate)


# --- French braid -----------------------------------------------------------------------------


def _braid_shares(monkeypatch, *, before: bool) -> dict[tuple[str, bool], float]:
    """The French braid's exact share of all cuts, per mode and sex, from the cut tables."""
    if before:  # every braid at the usual weight, as before FEAT-022
        for name in BRAIDS:
            monkeypatch.setitem(BASE_CUTS, name, replace(BASE_CUTS[name], woman_weight=CUT_WEIGHT))
    man_traits._cut_families.cache_clear()
    priors = tuple((t, 3 if t in ("straight", "wavy", "curly") else 1) for t in DEFAULT_TEXTURES)
    shares = {}
    for mode in PALETTE_MODES:
        for male in (False, True):
            families, cuts = man_traits._cut_families(mode, male, priors)
            family = families["braid"].weight / sum(f.weight for f in families.values())
            within = cuts["braid"]
            cut = within["french braid"].weight / sum(c.weight for c in within.values())
            shares[mode, male] = family * cut
    monkeypatch.undo()
    man_traits._cut_families.cache_clear()
    return shares


def test_french_braid_weights_give_about_a_third_of_the_old_rate(monkeypatch) -> None:
    now = _braid_shares(monkeypatch, before=False)
    before = _braid_shares(monkeypatch, before=True)
    for mode in PALETTE_MODES:
        assert 0.30 < now[mode, False] / before[mode, False] < 0.36, mode
        assert now[mode, True] == before[mode, True], mode  # men unchanged


@pytest.mark.parametrize("mode", PALETTE_MODES)
def test_sampled_french_braids_fall_to_about_a_third_for_women_only(mode, monkeypatch) -> None:
    seeds = range(24_000)

    def sample(male: bool) -> list[str]:
        return [sample_hair_structure(s, mode, male=male).base_cut for s in seeds]

    women, men = sample(False), sample(True)
    for name in BRAIDS:
        monkeypatch.setitem(BASE_CUTS, name, replace(BASE_CUTS[name], woman_weight=CUT_WEIGHT))
    man_traits._cut_families.cache_clear()
    try:
        old_women, old_men = sample(False), sample(True)
    finally:
        monkeypatch.undo()
        man_traits._cut_families.cache_clear()
    ratio = women.count("french braid") / old_women.count("french braid")
    assert 0.22 < ratio < 0.46, ratio
    assert men == old_men
    # Braids as a whole keep their share: only the cut within the family moves.
    braid_now = sum(BASE_CUTS[c].family == "braid" for c in women)
    braid_before = sum(BASE_CUTS[c].family == "braid" for c in old_women)
    assert braid_now == braid_before
