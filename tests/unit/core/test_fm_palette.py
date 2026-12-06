from collections import Counter

from kitshot.core.fm_palette import fm_hair_family, fm_hair_shade
from kitshot.core.swatch import hair_swatch
from kitshot.core.traits import derive_seed


def test_fm_hair_palette_covers_true_game_codes_and_rejects_unknowns():
    assert all(fm_hair_family(code) and fm_hair_shade(code) for code in range(1, 19))
    for unknown in (None, -1, 0, 19, 255):
        assert fm_hair_family(unknown) is None
        assert fm_hair_shade(unknown) is None


def test_reference_portrait_colours():
    expected = {
        8: ("blonde", "dark ash blonde"),
        13: ("red", "copper auburn"),
        17: ("black", "charcoal black"),
        15: ("black", "natural black"),
        9: ("brown", "warm light brown"),
        11: ("brown", "dark brown"),
    }
    for code, colour in expected.items():
        assert (fm_hair_family(code), fm_hair_shade(code)) == colour


def test_new_faces_visit_each_nearby_shade_before_repeating():
    for code in range(1, 19):
        seed = derive_seed("fm hair", "career", 1234, code)
        choices = [hair_swatch(code, seed, version) for version in range(1, 18)]
        assert {family for family, _ in choices} == {fm_hair_family(code)}
        assert fm_hair_shade(code) in {shade for _, shade in choices[:8]}
        assert all(len(set(choices[start : start + 8])) == 8 for start in range(10))
        assert choices[5] == hair_swatch(code, seed, 6)


def test_players_with_the_same_fm_code_sample_all_shades_without_one_dominating():
    for code in range(1, 19):
        counts = Counter(
            hair_swatch(code, derive_seed("fm hair", "career", uid, code), 1)[1]
            for uid in range(512)
        )
        assert len(counts) == 8
        assert max(counts.values()) < 512 // 4


def test_raw_codebooks_use_independent_integer_ranges_and_accept_zero_only_for_skin():
    from kitshot.core.fm_palette import HAIR, SKIN, fm_skin_code

    assert set(HAIR) == set(range(1, 19))
    assert len(SKIN) == 20
    assert [fm_skin_code(step) for step in range(20)] == list(range(20))
    for unknown in (None, False, True, -1, 20, 255, "1", 1.0):
        assert fm_skin_code(unknown) is None
        assert fm_hair_family(unknown) is None
