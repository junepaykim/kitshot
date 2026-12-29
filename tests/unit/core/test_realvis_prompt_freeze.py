"""Permanent RealVisXL prompt baseline measured from 249f611 (Kitshot 1.2.0).

Keep these fixtures and digests fixed when updating other prompt recipes.
"""

import json
import os
import re
from dataclasses import replace
from datetime import date
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path

import pytest

from kitshot.core import manager_prompt
from kitshot.core.face_structure import resolve_face_realism
from kitshot.core.kit_values import COLOURS, PATTERNS, Kit
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.records import Personality, is_first_team_manager
from kitshot.core.settings_values import MAN, WOMAN, StyleSettings
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    HAIR_FAMILIES,
    ResolvedShot,
    clothes_families,
    pick_backdrop,
    shoot_for,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import pick_pose, sample_sheet
from kitshot.core.wardrobe import media_pose, outfit_for


def golden_cases():
    HOME = Kit(("red", "white"), "stripes", shorts="black", trim="white")
    KEEPER = Kit(("green",), shorts="green", gloves="black", goalkeeper=True)
    GAME_DATE = date(2027, 1, 15)
    PERSONALITY = Personality(14, 18, 6, 12, 19, 9, 4, 15)
    # role: (unique ID, age, wording, staff job, media role)
    ROLES = {
        "player": (2002064401, 17, "W02", None, None),
        "goalkeeper": (2002064402, 24, "W06", None, None),
        "manager": (2002064403, 52, "W10", "Manager", None),
        "coach": (2002064404, 44, "W09", "First Team Coach", None),
        "journalist": (2002064405, 35, "W08", None, "journalist"),
        "press officer": (2002064406, 40, "W08", None, "press officer"),
    }

    cases = []
    model = "realvis"
    for gender in (WOMAN, MAN):
        for role, (uid, age, wording, job, media) in ROLES.items():
            for version, framing in ((1, "face"), (8, "varied")):
                for fm in (False, True):
                    hair, skin = (11, 12) if fm else (None, None)
                    personality = PERSONALITY if fm else None
                    sheet = sample_sheet(
                        "golden-career",
                        uid,
                        version,
                        height_cm=183,
                        strength=13,
                        personality=personality,
                        manager=is_first_team_manager(job),
                        fm_hair_colour=hair,
                        fm_skin_tone=skin,
                    )
                    man = None
                    if gender == MAN:
                        man = sample_man_sheet(
                            "golden-career",
                            uid,
                            version,
                            nation=5 if fm else None,
                            personality=personality,
                            fm_hair_colour=hair,
                            fm_skin_tone=skin,
                        )
                    if job or media:
                        wear = outfit_for(HOME, media or job, age, sheet.base_seed, version)
                        if media or is_first_team_manager(job):
                            pose = media_pose(wear, sheet.base_seed, version)
                        else:
                            pose = pick_pose(sheet.base_seed, version)
                        backdrop = DEFAULT_BACKDROP
                        if framing == "varied":
                            avoid = clothes_families(HOME) | HAIR_FAMILIES.get(
                                sheet.hair_colour, frozenset()
                            )
                            backdrop = pick_backdrop(sheet.base_seed, version, avoid)
                    else:
                        kit = KEEPER if role == "goalkeeper" else HOME
                        shoot = shoot_for(
                            kit,
                            shoot_hair(sheet, man, age),
                            sheet.base_seed,
                            version,
                            home=HOME,
                            age=age,
                            game_date=GAME_DATE,
                        )
                        wear, pose, backdrop = shoot.wear, shoot.pose, shoot.backdrop
                    if framing == "face":
                        pose = ""
                    prompt = portrait_prompt(
                        model,
                        gender,
                        sheet=sheet,
                        man=man,
                        wording=wording,
                        age=age,
                        wear=wear,
                        pose=pose,
                        backdrop=backdrop,
                        framing=framing,
                        image_version=version,
                    )
                    cases.append(([model, gender, role, version, fm], prompt))
    return cases


def matrix_cases():
    # Freeze the 1.2.0 vocabulary independently of future Z-Image kit additions.
    colours = (
        "red",
        "claret",
        "white",
        "black",
        "blue",
        "sky",
        "navy",
        "yellow",
        "amber",
        "orange",
        "green",
        "purple",
        "grey",
        "pink",
    )
    patterns = (
        "plain",
        "stripes",
        "hoops",
        "sleeves",
        "two-tone",
        "mixed",
        "pinstripes",
        "thin-hoops",
        "checks",
        "centre-stripe",
        "sash",
        "band",
        "chevron",
        "cross",
    )
    assert set(colours) <= COLOURS.keys()
    assert set(patterns) <= PATTERNS.keys()
    seed = next(
        n
        for n in range(100)
        if resolve_face_realism(n, mode="realistic", appearance_schema=2, photo=True).active
    )
    sheet = sample_sheet("freeze", 7, 1, palette_mode="faithful", nation=765, fm_skin_tone=17)
    sheet = replace(
        sheet,
        base_seed=seed,
        eye_colour="brown",
        appearance=replace(sheet.appearance, eye_primary="brown"),
    )
    man = replace(
        sample_man_sheet("freeze", 7, 1, palette_mode="faithful", nation=765, fm_skin_tone=17),
        base_seed=seed,
        facial_hair="short beard",
    )
    for colour, pattern, gender, framing, mode, role in product(
        colours,
        patterns,
        (MAN, WOMAN),
        ("face", "varied"),
        ("standard", "realistic"),
        (
            "player",
            "goalkeeper",
            "Manager",
            "First Team Coach",
            "journalist",
            "press officer",
            "agent",
        ),
    ):
        accent = "white" if colour != "white" else "black"
        home = Kit(
            (colour,) if pattern == "plain" else (colour, accent),
            pattern,
            shorts="black",
            trim=accent,
        )
        if role == "player":
            wear = home
        elif role == "goalkeeper":
            wear = replace(home, goalkeeper=True, gloves="black")
        else:
            wear = outfit_for(home, role, 24, seed, 1)
        shot = ResolvedShot("face" if framing == "face" else "upper")
        label = (colour, pattern, gender, framing, mode, role)
        result = portrait_prompt(
            "realvis",
            gender,
            sheet=sheet,
            man=man,
            wording="W06",
            age=24,
            wear=wear,
            pose="",
            backdrop=DEFAULT_BACKDROP,
            framing=framing,
            shot=shot,
            face_realism=mode,
        )
        assert result is not None
        yield label, result

    for gender, framing, mode, path in product(
        (MAN, WOMAN), ("face", "varied"), ("standard", "realistic"), ("automatic", "custom")
    ):
        subject = man if gender == MAN else sheet
        automatic = path == "automatic"
        style = StyleSettings("realvis", framing=framing, face_realism=mode)
        appearance = (
            manager_prompt.default_appearance(
                gender,
                "freeze",
                7,
                age=46,
                nation=765,
                fm_skin_tone=17,
                fm_hair_colour=None,
                sheet=sheet,
                man=man,
            )
            if automatic
            else "green eyes"
        )
        outfit = (
            manager_prompt.auto_outfit(Kit(("navy",)), "freeze", 7, 46)
            if automatic
            else "a navy coat"
        )
        result = manager_prompt.assemble(
            style,
            gender,
            appearance,
            outfit,
            shot=ResolvedShot("face" if framing == "face" else "upper"),
            automatic_subject=subject if automatic else None,
            age=46,
        )
        yield ("studio", gender, framing, mode, path), result


def digest(rows):
    return sha256(
        json.dumps(rows, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()


def clothing_prefix(result):
    before, marker, _ = result.positive.partition("fully clothed.")
    assert marker, result.positive
    return before + marker


def measured_rows(cases, tokenizers):
    rows = []
    for label, result in cases:
        prefix = clothing_prefix(result)
        ends = tuple(len(t.encode(prefix, add_special_tokens=False)) for t in tokenizers)
        rows.append((label, prefix, ends))
    return rows


# Full prompt digests and measured clothing prefixes from HEAD. Both cached
# RealVisXL tokenizers (ac93e0dd) agreed on every token end. Keep the prefix
# digest as an offline guarantee even on machines without model files.
# The four long, standard automatic Studio fields are existing exceptions:
# their clothing follows the editable appearance. Freeze those ends too.


@pytest.mark.parametrize(
    "factory,count,positive,negative,prefixes,measured,maximum",
    [
        (
            golden_cases,
            48,
            "9b32fbb33fc92ecce3f4ab7888ea58b904859b9e895e9373de71451c149d61bc",
            "2bd5201c3d3a989b39a2cd4c14bedbd3b24b634b442d717eba1ef4f64c33e93d",
            "1aa6b8cba758bdaf8ced12598fbf95438cc0939e0738e9cf6c3ca2876ebd649e",
            "e5773be4709d9f36847dc1216d01afa31cd1b4b2e43d09632d0470820f6c598b",
            61,
        ),
        (
            matrix_cases,
            10992,
            "f0bdb69e74c59315d0d290fa5c6b4be29cf8908d0c6cbe384d0743a498a66aaf",
            "409543781e3654209909b9ac9f636f3d4686dadbdbb9ed593072f27b8c70a1b9",
            "da09cc5cce0ec79a016c1a059619dc888bebec17fa9364cea2844cd2641677bf",
            "29cc87de10dadb3f2bf325839f8166cd195c09e2136e1c7317b10335ef62572a",
            64,
        ),
    ],
)
def test_realvis_prompt_freeze(factory, count, positive, negative, prefixes, measured, maximum):
    cases = list(factory())
    assert len(cases) == count
    assert len({tuple(label) for label, _ in cases}) == count
    assert digest([(label, result.positive) for label, result in cases]) == positive
    assert digest([(label, result.negative) for label, result in cases]) == negative
    assert digest([(label, clothing_prefix(result)) for label, result in cases]) == prefixes
    for label, result in cases:
        assert_negative_priorities(label, result.negative)
    assert maximum <= 75
    tokenizers = cached_clip_tokenizers()
    if tokenizers:
        rows = measured_rows(cases, tokenizers)
        assert digest(rows) == measured
        exceptions = {
            ("studio", "man", "face", "standard", "automatic"): 107,
            ("studio", "man", "varied", "standard", "automatic"): 127,
            ("studio", "woman", "face", "standard", "automatic"): 102,
            ("studio", "woman", "varied", "standard", "automatic"): 122,
        }
        bounded = []
        for label, _, ends in rows:
            if tuple(label) in exceptions:
                assert ends == (exceptions[tuple(label)],) * 2
            else:
                assert all(1 <= end <= 75 for end in ends), (label, ends)
                bounded.extend(ends)
        assert max(bounded) == maximum
        # BUG-045 reserves Chunk 1 for the complete mandatory style, safety,
        # youth, skin and role-dependent kit guards. Club bans and anti-beauty
        # are still frozen in the full negative digest.
        for label, result in cases:
            terms = result.negative.split(", ")
            required = {
                "basketball jersey",
                "bikini",
                "cleavage",
                "soccer uniform",
                "jersey",
                "shorts",
                "sportswear",
            }
            end = max(terms.index(term) for term in required if term in terms)
            prefix = ", ".join(terms[: end + 1])
            for tokenizer in tokenizers:
                assert len(tokenizer.encode(prefix, add_special_tokens=False)) <= 75, label


def assert_negative_priorities(label, negative):
    terms = negative.split(", ")
    assert len(set(terms)) == len(terms), label
    priority = [
        "cartoon",
        "anime",
        "illustration",
        "painting",
        "drawing",
        "3d render",
        "cgi",
        "plastic skin",
        "deformed",
        "bad anatomy",
        "asymmetric eyes",
        "blurry",
        "lowres",
        "nsfw",
        "nude",
        "topless",
        "underwear",
        "sleeveless",
        "tank top",
        "basketball jersey",
    ]
    start = terms.index("cartoon")
    assert terms[start : start + len(priority)] == priority, label
    for conditional in ("adult", "mature male", "mature female", "pale skin", "fair skin"):
        if conditional in terms:
            assert terms.index(conditional) < start, label
    for conditional in ("soccer uniform", "jersey", "shorts", "sportswear", "glamour", "model"):
        if conditional in terms:
            assert (
                start + len(priority) <= terms.index(conditional) < terms.index("multiple people")
            ), label
    assert "logo" not in terms, label


class AsciiClipTokenizer:
    """CLIP BPE for the ASCII, punctuation-only/English freeze prefixes.

    Uses the original merge ranks and vocabulary directly so the light test
    environment can independently remeasure without installing Transformers.
    """

    def __init__(self, directory):
        merges = (directory / "merges.txt").read_text(encoding="utf-8").splitlines()[1:]
        self.ranks = {tuple(pair.split()): rank for rank, pair in enumerate(merges)}
        self.vocab = json.loads((directory / "vocab.json").read_text(encoding="utf-8"))
        self.pieces = {}

    def bpe(self, token):
        if token in self.pieces:
            return self.pieces[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        while len(word) > 1:
            pair = min(pairwise(word), key=lambda p: self.ranks.get(p, float("inf")))
            if pair not in self.ranks:
                break
            merged = []
            index = 0
            while index < len(word):
                if word[index : index + 2] == pair:
                    merged.append("".join(pair))
                    index += 2
                else:
                    merged.append(word[index])
                    index += 1
            word = tuple(merged)
        ids = [self.vocab[piece] for piece in word]
        self.pieces[token] = ids
        return ids

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        assert text.isascii()
        tokens = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d|[a-z]+|[0-9]|[^\s\w]+", text.lower())
        return [piece for token in tokens for piece in self.bpe(token)]


def cached_clip_tokenizers():
    cache = Path(
        os.environ.get(
            "HF_HUB_CACHE",
            Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub",
        )
    )
    snapshot = (
        cache
        / "models--SG161222--RealVisXL_V5.0"
        / "snapshots"
        / "ac93e0dda1f6d448cae19bbfab8c5e720a5e48bc"
    )
    directories = [snapshot / name for name in ("tokenizer", "tokenizer_2")]
    if all(
        (directory / name).is_file()
        for directory in directories
        for name in ("merges.txt", "vocab.json")
    ):
        return [AsciiClipTokenizer(directory) for directory in directories]
    return []
