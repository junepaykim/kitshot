"""Sparse face shape, eyebrow and nose cues derived from a person's seed (FEAT-017).

Sentence models drew the same few faces, and Z-Image-Turbo slid towards famous players.
A few subtle, non-caricatured structure words separate people. Nothing is stored: the
choice comes from the sheet's base seed alone, so a person keeps the same structure on
every redraw and stored v1/v2 sheets need no migration. Age and a full beard only hide
words when the prompt is written.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from kitshot.core.traits import Option, derive_seed, pick

ADULT_STRUCTURE_FROM_AGE = 19
"""Under this age no jaw or chin words and no adult-only options are written."""
MAX_CUES = 2
"""At most this many structure words in one prompt."""
AXES = ("face_shape", "eyebrows", "nose")
"""Sentence order: face shape and jawline, eyebrows, nose."""

_MAN: dict[str, dict[str, Option]] = {
    "face_shape": {
        "default": Option("", 30),
        "oval": Option("an oval face", 12),
        "round": Option("a softly rounded face", 12),
        "lean": Option("a lean face", 12),
        "square": Option("a square jawline", 12),
        "angular": Option("an angular jawline", 11),
        "broad": Option("a broad jawline", 11),
    },
    "eyebrows": {
        "default": Option("", 30),
        "thick": Option("thick, natural eyebrows", 14),
        "straight": Option("straight, even eyebrows", 14),
        "arched": Option("gently arched eyebrows", 14),
        "neat": Option("neat, slender eyebrows", 14),
        "full_low": Option("full, low-set eyebrows", 14),
    },
    "nose": {
        "default": Option("", 50),
        "straight": Option("a straight nose", 10),
        "slightly_broad": Option("a slightly broad nose", 10),
        "narrow": Option("a narrow nose", 10),
        "soft_round": Option("a rounded nose tip", 10),
        "prominent": Option("a strong, straight nose", 10),
    },
}
_WOMAN: dict[str, dict[str, Option]] = {
    "face_shape": {
        "default": Option("", 30),
        "oval": Option("an oval face", 12),
        "round": Option("a softly rounded face", 12),
        "lean": Option("a lean face", 12),
        "soft_jaw": Option("a softly defined jawline", 12),
        "heart": Option("a heart-shaped face", 11),
        "slender_oval": Option("a slender oval face", 11),
    },
    "eyebrows": {
        "default": Option("", 30),
        "thick": Option("thick, natural eyebrows", 18),
        "straight": Option("straight, even eyebrows", 17),
        "arched": Option("gently arched eyebrows", 18),
        "neat": Option("neat, slender eyebrows", 17),
    },
    "nose": {
        "default": Option("", 50),
        "straight": Option("a straight nose", 13),
        "slightly_broad": Option("a slightly broad nose", 12),
        "narrow": Option("a narrow nose", 13),
        "soft_round": Option("a rounded nose tip", 12),
    },
}
JAW_SHAPES = frozenset({"square", "angular", "broad", "soft_jaw"})
"""Jaw and chin words: hidden under ADULT_STRUCTURE_FROM_AGE and behind a full beard."""
ADULT_ONLY = frozenset({"full_low", "prominent"})
"""Strong adult features hidden under ADULT_STRUCTURE_FROM_AGE."""
TAG_EYEBROWS = {"thick": "thick eyebrows"}
"""The only structure an illustration (Danbooru tags) draws."""


def structure_tables(*, male: bool) -> Mapping[str, Mapping[str, Option]]:
    return _MAN if male else _WOMAN


def face_structure(base_seed: int, *, male: bool) -> dict[str, str]:
    """The assigned structure, one key per axis ("default" draws nothing). Seed only."""
    tables = structure_tables(male=male)
    return {axis: pick(tables[axis], "face structure", axis, base_seed) for axis in AXES}


def structure_cues(
    base_seed: int, *, male: bool, age: int, facial_hair: str = "none"
) -> dict[str, str]:
    """The structure keys a photo or sentence prompt writes, at most MAX_CUES, in AXES order.

    `facial_hair` is the facial hair as drawn at `age`; a full beard hides the jaw.
    """
    young = age < ADULT_STRUCTURE_FROM_AGE
    cues = {}
    for axis, key in face_structure(base_seed, male=male).items():
        if key == "default" or (young and key in ADULT_ONLY):
            continue
        if key in JAW_SHAPES and (young or facial_hair == "full beard"):
            continue
        cues[axis] = key
    if len(cues) > MAX_CUES:
        dropped = list(cues)[derive_seed("face structure cap", base_seed) % len(cues)]
        del cues[dropped]
    return cues


def structure_words(
    base_seed: int, *, male: bool, age: int, facial_hair: str = "none"
) -> dict[str, str]:
    """structure_cues in words, by axis."""
    tables = structure_tables(male=male)
    cues = structure_cues(base_seed, male=male, age=age, facial_hair=facial_hair)
    return {axis: tables[axis][key].words for axis, key in cues.items()}


def structure_sentence(base_seed: int, *, male: bool, age: int, facial_hair: str = "none") -> str:
    """ "He has an oval face and gently arched eyebrows.", or "" with no cue."""
    words = structure_words(base_seed, male=male, age=age, facial_hair=facial_hair)
    if not words:
        return ""
    return f"{'He' if male else 'She'} has {' and '.join(words.values())}."


def structure_tags(base_seed: int, *, male: bool) -> str:
    """Danbooru tags for the structure: only "thick eyebrows", never jaw, nose or face shape."""
    return TAG_EYEBROWS.get(face_structure(base_seed, male=male)["eyebrows"], "")


@dataclass(frozen=True, slots=True)
class FaceRealism:
    """The assigned photo realism tier and archetype, independent of the drawing's age."""

    tier: str = "standard"
    archetype: str | None = None

    @property
    def active(self) -> bool:
        return self.tier != "standard"


def resolve_face_realism(
    base_seed: int, *, mode: str, appearance_schema: int, photo: bool
) -> FaceRealism:
    """Assign a tier and, for unretouched portraits, a consistent face/build archetype."""
    if mode != "realistic" or appearance_schema != 2 or not photo:
        return FaceRealism()
    roll = derive_seed("face realism tier", base_seed) % 100
    if roll < 25:
        return FaceRealism()
    if roll < 75:
        tier = "ordinary"
        archetypes = ("round face", "narrow face", "natural brows")
    else:
        tier = "distinctive" if roll < 95 else "characterful"
        archetypes = ("stocky", "lanky", "heavy brow")
    archetype = archetypes[derive_seed("face realism archetype", base_seed) % len(archetypes)]
    return FaceRealism(tier, archetype)


def realism_build(realism: FaceRealism) -> str:
    """Short silhouette words for the opening sentence, including youth and bearded faces."""
    return {
        "round face": "round-faced",
        "narrow face": "narrow-faced",
        "natural brows": "average-built",
        "stocky": "stocky",
        "lanky": "lanky",
        "heavy brow": "broad-faced",
    }.get(realism.archetype, "")


def realism_structure_sentence(
    realism: FaceRealism, *, male: bool, age: int, facial_hair: str = "none"
) -> str:
    """Concrete, age-appropriate anatomy in the photo face-structure slot."""
    can_draw_jaw = age >= ADULT_STRUCTURE_FROM_AGE and facial_hair != "full beard"
    strong = realism.tier == "characterful"
    match realism.archetype:
        case "round face":
            cues = ["soft round cheeks", "a rounded nose tip"]
        case "narrow face":
            cues = ["a narrow face", "slightly protruding ears"]
        case "natural brows":
            cues = ["slightly uneven natural eyebrows", "a slightly wide nose"]
        case "stocky":
            cues = ["full cheeks", "a broad nose"]
            if can_draw_jaw:
                cues.append("a wide fleshy jaw" if strong else "a broad jawline")
            if strong:
                cues.append("a thick neck")
        case "lanky":
            cues = ["a long narrow face", "protruding ears"]
            cues.append("a prominent hooked nose" if strong else "a prominent nose")
        case "heavy brow":
            cues = ["heavy eyebrows", "a broad nose"]
            if can_draw_jaw:
                cues.append("a wide angular jaw")
            if strong:
                cues.append("deep-set eyes")
        case _:
            return ""
    return f"{'He' if male else 'She'} has {' and '.join(cues)}."
