"""The CPU-only FM slot and complexion matrix for FEAT-014."""

from collections import Counter
from random import Random

import pytest

from kitshot.core.fm_palette import HAIR, SKIN
from kitshot.core.swatch import (
    _FALLBACK_SWATCHES,
    _FREE_SWATCHES,
    _HAIR_VARIANTS,
    FAITHFUL_SWATCHES,
    PALETTE_REVISION,
    STYLIZED_SWATCHES,
    sample_hair_swatch,
    skin_key,
    skin_presentation,
    skin_shade,
    skin_swatch,
    swatch_by_id,
)
from kitshot.core.traits import derive_seed


def sample(mode, code, version=1, uid=31, *, fallback_colour="black", allow_accents=True):
    return sample_hair_swatch(
        mode,
        code,
        "career",
        uid,
        version,
        fallback_colour=fallback_colour,
        allow_accents=allow_accents,
    )


def test_faithful_slots_reproduce_the_original_permutation_and_shades():
    # WP1 fixture 01, recorded before the versioned swatch bank existed.
    assert [
        sample_hair_swatch(
            "faithful", 1, "FEAT-014-WP1", 14001, version, fallback_colour="black"
        ).shade
        for version in range(1, 10)
    ] == [
        "champagne blonde",
        "pale buttery blonde",
        "pale ash blonde",
        "pale blonde",
        "pale wheat blonde",
        "light flaxen blonde",
        "light beige blonde",
        "pearl blonde",
        "champagne blonde",
    ]
    for code, (family, anchor) in HAIR.items():
        for uid in (1, 11, 1917):
            expected = [anchor, *_HAIR_VARIANTS[anchor]]
            Random(derive_seed("fm hair", "career", uid, code)).shuffle(expected)
            for version in range(1, 18):
                entry = sample("faithful", code, version, uid)
                assert (entry.family, entry.shade) == (family, expected[(version - 1) % 8])
                assert swatch_by_id(entry.swatch_id) == entry


def test_stylized_slots_resolve_each_placement_and_each_dialect():
    seen_ids = set()
    for row in STYLIZED_SWATCHES.values():
        assert len(row) == 8
        for entry in row:
            assert entry.swatch_id not in seen_ids
            seen_ids.add(entry.swatch_id)
            assert swatch_by_id(entry.swatch_id) is entry
            assert entry.tags and entry.illustration.endswith(".") and entry.photo.endswith(".")
            for words in (*entry.tags, entry.illustration, entry.photo):
                assert words and not any(mark in words for mark in ("+", "→", "{", "}", "/"))
            for other_family in (
                "brown",
                "black",
                "grey",
                "blue",
                "purple",
                "red",
                "orange",
                "green",
                "blonde",
                "pink",
            ):
                if other_family != entry.family:
                    assert f"{other_family} hair" not in entry.tags
            if entry.accent is not None:
                assert entry.placement in {"streak", "tip", "inner"}
                assert any(entry.accent in tag for tag in entry.tags[1:])
                assert entry.accent in entry.illustration and entry.accent in entry.photo
            else:
                assert entry.placement is None
    assert len(seen_ids) == 144


def test_every_free_design_and_fallback_shade_names_its_colors_in_both_sentence_dialects():
    photo_substitutes = {"fallback.pink.1": "muted rose-auburn", "fallback.blue.2": "midnight-blue"}
    rows = list(_FALLBACK_SWATCHES.values())
    for designs in _FREE_SWATCHES.values():
        rows.extend(designs.values())
    for row in rows:
        for entry in row:
            assert swatch_by_id(entry.swatch_id) == entry
            assert entry.tags[0].endswith(" hair") and entry.family in entry.tags[0]
            assert entry.shade in entry.illustration.lower()
            assert photo_substitutes.get(entry.swatch_id, entry.shade) in entry.photo.lower()
            for sentence in (entry.illustration, entry.photo):
                assert sentence.endswith(".") and len(sentence.split()) >= 5
                assert not any(token in sentence for token in ("{", "}", "→", "/"))
                if entry.accent:
                    assert entry.accent in sentence


@pytest.mark.parametrize(
    ("code", "slot", "family", "qualifier"),
    [
        (1, 1, "blonde", "flax"),
        (2, 1, "brown", "chestnut"),
        (2, 5, "red", "cinnamon"),
        (3, 1, "brown", "espresso"),
        (3, 6, "pink", "dusty rose"),
        (5, 3, "blue", "midnight"),
        (5, 4, "purple", "deep violet"),
        (5, 5, "green", "dark teal"),
        (6, 1, "grey", "cool ash"),
        (7, 3, "blonde", "wheat"),
        (10, 6, "grey", "cool ash"),
        (11, 6, "purple", "muted plum"),
        (12, 4, "blonde", "caramel blonde"),
        (12, 6, "grey", "charcoal"),
        (15, 4, "purple", "muted plum"),
        (15, 6, "grey", "charcoal"),
        (16, 3, "blue", "midnight"),
        (17, 5, "green", "dark teal"),
        (18, 6, "grey", "pewter"),
    ],
)
def test_stylized_chromatic_anchor_and_shade(code, slot, family, qualifier):
    entry = STYLIZED_SWATCHES[code][slot - 1]
    assert entry.family == family
    primary = "dark blue" if entry.shade in {"midnight blue", "deep navy"} else family
    assert entry.tags[0] == f"{primary} hair"
    assert qualifier in ", ".join(entry.tags)
    if entry.shade == "dusty rose":
        assert "rose-auburn" in entry.photo


@pytest.mark.parametrize(
    ("mode", "bank"),
    [
        ("faithful", FAITHFUL_SWATCHES),
        ("stylized", STYLIZED_SWATCHES),
    ],
)
def test_every_fm_row_cycles_without_replacement_and_all_slots_occur_at_first_allocation(
    mode, bank
):
    for code in HAIR:
        cycle = [sample(mode, code, version) for version in range(1, 10)]
        assert set(cycle[:8]) == set(bank[code])
        assert cycle[0] == cycle[8]
        histogram = Counter(sample(mode, code, uid=uid).swatch_id for uid in range(1024))
        assert len(histogram) == 8
        assert all(86 < count < 171 for count in histogram.values())


def test_free_chooses_equal_families_then_shades_with_eligible_accents_only():
    counts = Counter()
    placements = set()
    for uid in range(20_000):
        entry = sample("free", 1, uid=uid)
        counts[entry.family] += 1
        placements.add(entry.placement)
        if uid < 200:
            for changed_code in (None, True, 0, 5, 12, 18, 255):
                assert sample("free", changed_code, uid=uid, fallback_colour="pink") == entry
            solid = sample("free", 1, uid=uid, allow_accents=False)
            assert solid.family == entry.family and solid.shade == entry.shade
            assert solid.accent is None and solid.placement is None
        if entry.placement == "split":
            for sentence in (entry.illustration, entry.photo):
                assert "left" in sentence and "right" in sentence and entry.accent in sentence
            assert "natural roots" in entry.photo
        assert swatch_by_id(entry.swatch_id) is entry
    assert set(counts) == {
        "black",
        "brown",
        "blonde",
        "red",
        "grey",
        "pink",
        "blue",
        "aqua",
        "green",
        "purple",
    }
    assert all(abs(count - 2000) < 4 * (20_000 * 0.1 * 0.9) ** 0.5 for count in counts.values())
    assert placements == {None, "split", "inner", "streak", "tip"}


@pytest.mark.parametrize("mode", ["faithful", "stylized"])
def test_invalid_hair_preserves_the_requested_rendered_subject_prior(mode):
    for key, expected in {
        "light brown": "brown",
        "dark brown": "brown",
        "blond": "blonde",
        "ginger": "red",
        "silver": "grey",
        "black": "black",
        "pink": "pink",
        "blue": "blue",
    }.items():
        missing = sample(mode, None, fallback_colour=key)
        assert missing.family == expected
        assert swatch_by_id(missing.swatch_id) == missing
        if key == "light brown":
            assert missing.shade in ("light walnut", "sandy brown", "light hazel brown")
        for invalid in (False, 0, -1, 19, 255, "1", 1.0):
            assert sample(mode, invalid, fallback_colour=key) == missing


def test_unknown_revision_or_mode_cannot_allocate_a_new_identity():
    with pytest.raises(ValueError, match="revision"):
        sample_hair_swatch(
            "free", 15, "career", 5, 1, fallback_colour="brown", revision=PALETTE_REVISION + 1
        )
    with pytest.raises(ValueError, match="mode"):
        sample("unknown", 15)


@pytest.mark.parametrize("mode", ["faithful", "free", "stylized"])
def test_skin_matrix_preserves_the_legacy_offsets_and_stylized_source_bands(mode):
    for raw in range(20):
        bounds = (0, 19)
        if mode == "stylized":
            bounds = next(
                (lo, hi) for lo, hi in ((0, 1), (2, 7), (8, 9), (10, 19)) if lo <= raw <= hi
            )
        for seed, offset in enumerate((-1, 1, 0, 0, 0, 0, 0, 0)):
            expected = max(bounds[0], min(bounds[1], raw + offset))
            step = skin_swatch(raw, seed, mode=mode)
            assert step == expected
            presentation = skin_presentation(step, mode=mode)
            assert presentation.tags and presentation.photo.endswith(".")
            assert skin_shade(step, mode=mode) in presentation.photo
            if mode == "stylized":
                assert ("pale skin" in presentation.tags) == (raw in (0, 1))
                if 2 <= raw <= 7:
                    assert not any("fair" in tag or "tan" in tag for tag in presentation.tags)
                    assert skin_key(step, male=False, mode=mode) == "light"
                if raw >= 10:
                    assert skin_shade(step, mode=mode) == SKIN[step][2]
            else:
                assert (
                    skin_key(step, male=False, mode=mode),
                    skin_key(step, male=True, mode=mode),
                    skin_shade(step, mode=mode),
                ) == SKIN[step]
    for invalid in (True, False, 0.0, -1, 20, "0", None):
        assert skin_swatch(invalid, 0, mode=mode) is None
