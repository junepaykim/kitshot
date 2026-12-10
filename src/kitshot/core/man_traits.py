"""Deterministic men's sheets, age rules and the shared v2 hair catalog.

The regional look supplies fallback skin and hair colors, faithful eye priors and
the texture weights for faithful and stylized cuts. Free uses the wider texture
pool. Both sheets derive picture seeds from the same career, person and version.

Legacy sampling keeps the original regional tables and "man sheet" field hashes.
New sheets keep the extra axes and their prompt vocabulary in the v2 appearance.
Facial hair, glasses and the age at which hair goes grey retain their own hashes.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache

from kitshot.core.nations import region_of
from kitshot.core.records import Personality
from kitshot.core.settings_values import PALETTE_MODES
from kitshot.core.swatch import (
    PALETTE_REVISION,
    hair_swatch,
    skin_key,
    skin_shade,
    skin_swatch,
    swatch_by_id,
)
from kitshot.core.traits import (
    DEFAULT_PERSONALITY_WEIGHT,
    Appearance,
    CharacterSheet,
    Option,
    SheetAppearance,
    derive_seed,
    effective_palette_mode,
    personality_leans,
    pick,
    sample_appearance,
    sheet_from_json,
    weighted,
)


@dataclass(frozen=True, slots=True)
class Word:
    """One option's words: for the photo prompt's sentences, and Animagine's tags."""

    photo: str
    anime: str
    weight: int = 1
    tags: frozenset[str] = frozenset()
    """Tagger tags that show it was drawn; ranking only (the men's check needs none)."""


def _w(photo: str, anime: str, weight: int = 1, *tags: str) -> Word:
    return Word(photo, anime, weight, frozenset(tags))


SKIN: dict[str, Word] = {
    "pale": _w("pale", "pale skin"),
    "fair": _w("fair", ""),
    "light": _w("light", ""),
    "olive": _w("olive", ""),
    "light brown": _w("light brown", "tan"),
    "brown": _w("brown", "dark skin, dark-skinned male"),
    "dark brown": _w("dark brown", "dark skin, dark-skinned male"),
    "deep": _w("very dark brown", "dark skin, very dark skin, dark-skinned male"),
}


class _HairColours(dict[str, Word]):
    """An empty visible color (shaven head) emits no words in either dialect."""

    def __missing__(self, colour: str) -> Word:
        if colour == "":
            return Word("", "")
        raise KeyError(colour)


HAIR_COLOUR = _HairColours(
    {
        "black": _w("black", "black hair", 1, "black hair"),
        "dark brown": _w("dark brown", "brown hair", 1, "brown hair"),
        "brown": _w("brown", "brown hair", 1, "brown hair", "light brown hair"),
        "light brown": _w("light brown", "light brown hair", 1, "light brown hair", "brown hair"),
        "blond": _w("blond", "blonde hair", 1, "blonde hair"),
        "ginger": _w("ginger", "orange hair", 1, "orange hair", "red hair"),
        "grey": _w("grey", "grey hair", 1, "grey hair", "white hair"),
    }
)
"""An FM swatch can be grey already. Ageing can also turn the hair grey (`drawn`)."""
EYE_COLOUR: dict[str, Word] = {
    "brown": _w("brown", "brown eyes", 1, "brown eyes"),
    "dark brown": _w("dark brown", "brown eyes", 1, "brown eyes", "black eyes"),
    "hazel": _w("hazel", "brown eyes", 1, "brown eyes", "green eyes"),
    "green": _w("green", "green eyes", 1, "green eyes"),
    "blue": _w("blue", "blue eyes", 1, "blue eyes", "aqua eyes"),
    "grey": _w("grey", "grey eyes", 1, "grey eyes"),
}


@dataclass(frozen=True, slots=True)
class Style:
    """A hairstyle. `{c}` in the photo words is the hair colour."""

    photo: str
    anime: str
    coloured: bool = True
    """False for a shaved head: no colour, and no greying, to name."""


HAIR_STYLE: dict[str, Style] = {
    "side parting": Style("short {c} hair with a side parting", "short hair"),
    "crew cut": Style("a short {c} crew cut", "very short hair"),
    "swept back": Style("{c} hair swept back", "short hair, slicked back hair"),
    "textured crop": Style("a short textured {c} crop with a short fringe", "short hair, bangs"),
    "undercut": Style("{c} hair in an undercut, longer on top", "undercut, short hair"),
    "messy": Style("messy short {c} hair", "short hair, messy hair"),
    "medium": Style("medium-length straight {c} hair", "medium hair"),
    "medium wavy": Style("medium-length wavy {c} hair", "medium hair, wavy hair"),
    "buzz cut": Style("a {c} buzz cut", "buzz cut, very short hair"),
    "shaved": Style("a shaved head", "very short hair, buzz cut", coloured=False),
    "curly crop": Style("short curly {c} hair", "short hair, curly hair"),
    "curly top": Style("curly {c} hair on top, short on the sides", "short hair, curly hair"),
    "medium curly": Style("medium-length curly {c} hair", "medium hair, curly hair"),
    "high-top fade": Style("a short {c} high-top fade", "short hair, afro"),
    "close fade": Style("a close-cropped {c} fade", "very short hair"),
    "twists": Style("short {c} twists", "short hair, curly hair"),
    "dreadlocks": Style("short {c} dreadlocks tied back", "dreadlocks"),
    "cornrows": Style("{c} cornrows", "cornrows"),
    "short afro": Style("a short {c} afro", "afro, short hair"),
}
TEXTURES: dict[str, dict[str, int]] = {
    "straight": {
        "side parting": 3, "crew cut": 3, "swept back": 2, "textured crop": 3, "undercut": 2,
        "messy": 2, "medium": 1, "buzz cut": 1, "shaved": 1,
    },
    "wavy": {
        "side parting": 2, "crew cut": 2, "swept back": 3, "textured crop": 2, "undercut": 2,
        "messy": 2, "medium wavy": 2, "buzz cut": 1, "shaved": 1,
    },
    "curly": {
        "curly crop": 4, "curly top": 3, "medium curly": 2, "crew cut": 1, "buzz cut": 1,
        "shaved": 1,
    },
    "afro": {
        "high-top fade": 2, "close fade": 4, "twists": 2, "dreadlocks": 2, "cornrows": 1,
        "short afro": 2, "buzz cut": 1, "shaved": 1,
    },
}  # fmt: skip
"""Hair texture to the hairstyles it takes, with their weights."""

FACIAL_HAIR: dict[str, Word] = {
    "none": _w("no facial hair", "", 5),
    "stubble": _w("light stubble", "stubble", 4, "stubble"),
    "short beard": _w("a short trimmed beard", "beard", 3, "beard", "facial hair"),
    "full beard": _w("a full beard", "beard", 2, "beard", "facial hair"),
    "moustache": _w("a moustache", "mustache", 1, "mustache", "facial hair"),
    "goatee": _w("a goatee", "goatee", 1, "goatee", "facial hair"),
    "moustache and goatee": _w("a moustache and goatee", "mustache, goatee", 1, "goatee"),
}
SHAVEN_BELOW_AGE = 18
"""Under this age a man is drawn with no facial hair, whatever his sheet says."""
STUBBLE_BELOW_AGE = 21
"""Under this age facial hair heavier than stubble is drawn as stubble."""

EXPRESSION: dict[str, Word] = {
    "cheerful": _w("a warm smile", "smile", 1, "smile"),
    "serious": _w("a serious expression", "serious, closed mouth", 1, "serious"),
    "shy": _w("a calm, reserved expression", "light smile, closed mouth", 1, "light smile"),
    "confident": _w("a confident smile", "confident, smirk", 1, "smirk"),
}
"""The women's expression keys (traits.EXPRESSION), so personality leans the same way."""

GLASSES: dict[str, Option] = {"no": Option("", 6), "yes": Option("", 1)}
"""Drawn on staff and journalists only (man_prompt.py)."""
GREYING_FROM: dict[str, Option] = {
    str(age): Option("", 1 if age < 38 else 3 if age < 50 else 2 if age < 57 else 1)
    for age in range(33, 66)
}
"""The age a man's hair starts to grey: from 33 to 65, most often in his forties."""
GREY_AFTER_YEARS = 12
"""Years after `greying_from` the hair is grey all over."""


@dataclass(frozen=True, slots=True)
class Look:
    """A heritage a face is drawn with, and the skin, hair and eyes that go with it."""

    words: str
    """For the photo prompt ("a 24-year-old West African male football player")."""
    skin: Mapping[str, int]
    hair: Mapping[str, int]
    eyes: Mapping[str, int]
    texture: Mapping[str, int]


_DARK_EYES = {"dark brown": 7, "brown": 3}

LOOKS: dict[str, Look] = {
    "northern european": Look(
        "Northern European",
        {"pale": 2, "fair": 5, "light": 3},
        {"blond": 4, "light brown": 4, "brown": 5, "dark brown": 4, "black": 1, "ginger": 2},
        {"blue": 5, "grey": 2, "green": 3, "hazel": 3, "brown": 4},
        {"straight": 6, "wavy": 4, "curly": 1},
    ),
    "southern european": Look(
        "Southern European",
        {"fair": 2, "light": 3, "olive": 5},
        {"black": 4, "dark brown": 6, "brown": 3, "light brown": 1},
        {"brown": 6, "dark brown": 3, "hazel": 3, "green": 2, "blue": 1},
        {"straight": 4, "wavy": 5, "curly": 2},
    ),
    "eastern european": Look(
        "Eastern European",
        {"pale": 2, "fair": 5, "light": 3},
        {"blond": 3, "light brown": 4, "brown": 5, "dark brown": 4, "black": 1},
        {"blue": 4, "grey": 3, "green": 3, "hazel": 3, "brown": 4},
        {"straight": 7, "wavy": 3},
    ),
    "west african": Look(
        "West African",
        {"brown": 2, "dark brown": 5, "deep": 3},
        {"black": 1},
        _DARK_EYES,
        {"afro": 1},
    ),
    "central african": Look(
        "Central African",
        {"brown": 2, "dark brown": 5, "deep": 3},
        {"black": 1},
        _DARK_EYES,
        {"afro": 1},
    ),
    "east african": Look(
        "East African",
        {"brown": 4, "dark brown": 5, "deep": 1},
        {"black": 1},
        _DARK_EYES,
        {"afro": 8, "curly": 2},
    ),
    "southern african": Look(
        "Southern African",
        {"brown": 3, "dark brown": 5, "deep": 2},
        {"black": 1},
        _DARK_EYES,
        {"afro": 1},
    ),
    "north african": Look(
        "North African",
        {"light": 1, "olive": 4, "light brown": 5},
        {"black": 6, "dark brown": 4},
        {"brown": 6, "dark brown": 3, "hazel": 2, "green": 1},
        {"straight": 1, "wavy": 4, "curly": 5},
    ),
    "middle eastern": Look(
        "Middle Eastern",
        {"light": 1, "olive": 5, "light brown": 4},
        {"black": 7, "dark brown": 3},
        {"brown": 6, "dark brown": 4, "hazel": 1},
        {"straight": 3, "wavy": 5, "curly": 2},
    ),
    "caribbean": Look(
        "Afro-Caribbean",
        {"light brown": 1, "brown": 4, "dark brown": 4, "deep": 1},
        {"black": 1},
        _DARK_EYES,
        {"afro": 1},
    ),
    "african american": Look(
        "African-American",
        {"light brown": 1, "brown": 4, "dark brown": 4, "deep": 1},
        {"black": 1},
        _DARK_EYES,
        {"afro": 1},
    ),
    "afro-latin": Look(
        "Afro-Latin American",
        {"light brown": 2, "brown": 5, "dark brown": 3},
        {"black": 9, "dark brown": 1},
        {"dark brown": 6, "brown": 4},
        {"afro": 6, "curly": 4},
    ),
    "latin american": Look(
        "Latin American",
        {"light": 2, "olive": 3, "light brown": 5},
        {"black": 6, "dark brown": 4},
        {"brown": 6, "dark brown": 4, "hazel": 1},
        {"straight": 6, "wavy": 3, "curly": 1},
    ),
    "mixed": Look(
        "mixed-race",
        {"olive": 2, "light brown": 5, "brown": 3},
        {"black": 4, "dark brown": 4, "brown": 2},
        {"brown": 5, "hazel": 3, "green": 1, "dark brown": 2},
        {"curly": 6, "afro": 3, "wavy": 2},
    ),
    "south asian": Look(
        "South Asian",
        {"light brown": 4, "brown": 5, "dark brown": 1},
        {"black": 7, "dark brown": 3},
        {"dark brown": 6, "brown": 4},
        {"straight": 5, "wavy": 5},
    ),
    "east asian": Look(
        "East Asian",
        {"fair": 3, "light": 6},
        {"black": 8, "dark brown": 2},
        _DARK_EYES,
        {"straight": 9, "wavy": 1},
    ),
    "southeast asian": Look(
        "Southeast Asian",
        {"light": 3, "light brown": 5, "brown": 2},
        {"black": 9, "dark brown": 1},
        _DARK_EYES,
        {"straight": 6, "wavy": 4},
    ),
    "central asian": Look(
        "Central Asian",
        {"fair": 2, "light": 5, "olive": 3},
        {"black": 6, "dark brown": 4},
        {"brown": 6, "dark brown": 3, "hazel": 1},
        {"straight": 8, "wavy": 2},
    ),
    "pacific islander": Look(
        "Pacific Islander",
        {"light brown": 3, "brown": 6, "dark brown": 1},
        {"black": 8, "dark brown": 2},
        _DARK_EYES,
        {"wavy": 5, "curly": 5},
    ),
}

WORLD: dict[str, int] = {
    "northern european": 22, "southern european": 14, "eastern european": 10,
    "west african": 9, "central african": 3, "east african": 2, "southern african": 1,
    "north african": 5, "middle eastern": 4, "caribbean": 4, "african american": 2,
    "afro-latin": 4, "latin american": 9, "mixed": 5, "east asian": 3, "southeast asian": 1,
    "south asian": 1, "central asian": 1,
}  # fmt: skip
"""The mix for someone whose nation is not known: roughly the world's professional players."""

REGIONS: dict[str, dict[str, int]] = {
    "england": {
        "northern european": 62, "caribbean": 9, "west african": 9, "mixed": 10,
        "southern european": 3, "south asian": 2, "north african": 2, "east african": 2,
        "central african": 1,
    },
    "celtic": {
        "northern european": 88, "mixed": 4, "west african": 3, "caribbean": 2,
        "southern european": 2, "eastern european": 1,
    },
    "nordic": {
        "northern european": 80, "east african": 5, "west african": 4, "middle eastern": 4,
        "mixed": 4, "eastern european": 2, "southern european": 1,
    },
    "western_europe": {
        "northern european": 58, "southern european": 5, "eastern european": 5,
        "middle eastern": 7, "north african": 7, "west african": 5, "central african": 5,
        "mixed": 8,
    },
    "france": {
        "northern european": 26, "southern european": 14, "west african": 18,
        "central african": 10, "north african": 14, "caribbean": 8, "mixed": 10,
    },
    "southern_europe": {
        "southern european": 82, "northern european": 5, "west african": 4, "north african": 3,
        "latin american": 2, "mixed": 4,
    },
    "portugal": {
        "southern european": 70, "west african": 8, "central african": 6, "mixed": 10,
        "afro-latin": 3, "northern european": 3,
    },
    "eastern_europe": {
        "eastern european": 86, "northern european": 8, "southern european": 2,
        "central asian": 2, "mixed": 2,
    },
    "balkans": {"eastern european": 50, "southern european": 46, "mixed": 4},
    "turkey": {
        "southern european": 45, "middle eastern": 45, "eastern european": 6, "mixed": 4,
    },
    "caucasus": {"southern european": 40, "middle eastern": 35, "eastern european": 25},
    "israel": {
        "southern european": 40, "middle eastern": 35, "eastern european": 15,
        "northern european": 5, "east african": 5,
    },
    "north_africa": {"north african": 86, "west african": 6, "mixed": 5, "middle eastern": 3},
    "middle_east": {
        "middle eastern": 86, "north african": 5, "east african": 5, "south asian": 4,
    },
    "west_africa": {"west african": 94, "mixed": 3, "north african": 3},
    "sahel": {"west african": 40, "north african": 35, "east african": 25},
    "cape_verde": {"mixed": 50, "west african": 45, "southern european": 5},
    "central_africa": {"central african": 94, "west african": 3, "mixed": 3},
    "east_africa": {"east african": 94, "middle eastern": 3, "mixed": 3},
    "southern_africa": {"southern african": 95, "mixed": 5},
    "south_africa": {
        "southern african": 72, "northern european": 14, "mixed": 10, "south asian": 4,
    },
    "indian_ocean": {
        "mixed": 40, "east african": 25, "south asian": 20, "southeast asian": 15,
    },
    "south_asia": {"south asian": 96, "central asian": 2, "mixed": 2},
    "central_asia": {
        "central asian": 74, "eastern european": 14, "east asian": 8, "middle eastern": 4,
    },
    "east_asia": {"east asian": 96, "mixed": 2, "southeast asian": 2},
    "southeast_asia": {
        "southeast asian": 86, "east asian": 8, "south asian": 3, "mixed": 3,
    },
    "united_states": {
        "northern european": 42, "african american": 22, "latin american": 20, "mixed": 8,
        "southern european": 3, "east asian": 3, "west african": 2,
    },
    "canada": {
        "northern european": 55, "caribbean": 9, "west african": 8, "mixed": 10,
        "south asian": 5, "east asian": 5, "latin american": 4, "southern european": 4,
    },
    "central_america": {
        "latin american": 82, "afro-latin": 10, "southern european": 5, "mixed": 3,
    },
    "hispanic_caribbean": {
        "afro-latin": 40, "mixed": 35, "southern european": 20, "latin american": 5,
    },
    "caribbean": {"caribbean": 86, "mixed": 10, "south asian": 2, "southern european": 2},
    "indo_caribbean": {"caribbean": 50, "south asian": 35, "mixed": 15},
    "brazil": {
        "mixed": 34, "southern european": 32, "afro-latin": 30, "east asian": 2,
        "northern european": 2,
    },
    "rio_de_la_plata": {
        "southern european": 72, "latin american": 22, "afro-latin": 3, "mixed": 3,
    },
    "andes": {"latin american": 75, "southern european": 20, "mixed": 5},
    "northern_south_america": {
        "latin american": 62, "afro-latin": 20, "southern european": 12, "mixed": 6,
    },
    "australia": {
        "northern european": 70, "southern european": 8, "mixed": 6, "east african": 4,
        "east asian": 4, "pacific islander": 3, "middle eastern": 3, "south asian": 2,
    },
    "new_zealand": {
        "northern european": 70, "pacific islander": 18, "mixed": 8, "east asian": 4,
    },
    "pacific": {"pacific islander": 88, "mixed": 7, "southeast asian": 5},
    "fiji": {"pacific islander": 60, "south asian": 35, "mixed": 5},
}  # fmt: skip
"""Each region's mix of looks, in percent (core/nations.py names each nation's region).
Proposed 2026-11-20 for the user to adjust: the home look first, with a share for players of
other heritage where a country's football has many."""


# V2 structural IDs are independent of the short legacy vocabularies used by the
# current prompt builders. A cut owns the constraints for everything attached to it.
@dataclass(frozen=True, slots=True)
class HairWords:
    tags: str
    illustration: str
    photo: str
    modes: tuple[str, ...] = PALETTE_MODES


_ART = ("stylized", "free")
_FREE = ("free",)


def _hair_words(
    tags: str, phrase: str, photo: str | None = None, modes: tuple[str, ...] = PALETTE_MODES
) -> HairWords:
    # Most grounded cuts share their construction in both prose dialects.
    return HairWords(tags, phrase, photo or phrase, modes)


HAIR_TEXTURES = {
    "none": _hair_words("bald", "the bare scalp", "a clean-shaven scalp"),
    "straight": _hair_words("straight hair", "smooth, straight strands"),
    "wavy": _hair_words("wavy hair", "loose S-shaped waves"),
    "curly": _hair_words("curly hair", "well-defined curls"),
    "messy": _hair_words("messy hair", "lightly tousled strands"),
    "fluffy": _hair_words("fluffy hair", "soft volume through the hair"),
    "layered": _hair_words("layered hair", "graduated layers of different lengths"),
}
LEGACY_TEXTURES = {"coily": "curly"}
"""Textures no longer sampled (FEAT-016), drawn as their replacement on a stored sheet."""


def hair_texture(name: str) -> HairWords:
    """A texture's words, including a retired texture's replacement."""
    return HAIR_TEXTURES[LEGACY_TEXTURES.get(name, name)]


HAIR_FRINGES = {
    "none": _hair_words("forehead", "a clear hairline with no fringe"),
    "forehead": _hair_words("forehead", "hair swept clear of the forehead"),
    "pinned back": _hair_words("bangs pinned back", "a fringe secured away from the brow"),
    "blunt": _hair_words("blunt bangs", "an even fringe cut straight across the brow"),
    "swept": _hair_words("swept bangs", "a fringe swept diagonally to one side"),
    "parted": _hair_words("parted bangs", "a fringe parted at the center"),
    "curtain": _hair_words("curtain bangs", "long face-framing curtains opening at the center"),
    "asymmetrical": _hair_words("asymmetrical bangs", "a fringe cut shorter on one side"),
    "choppy": _hair_words("choppy bangs", "a fringe with short, uneven ends"),
    "wispy": _hair_words("wispy bangs", "fine wisps over the brow"),
    "short": _hair_words("short bangs", "a short fringe well above the eyebrows"),
    "long": _hair_words("long bangs", "a longer fringe framing the brow"),
    "hair over one eye": _hair_words(
        "hair over one eye", "a long lock falling across one eye", modes=_ART
    ),
}
HAIR_DETAILS = {
    "none": _hair_words("unadorned hair", "hair worn without an ornament"),
    "ahoge": _hair_words(
        "ahoge", "a single springy strand rising from the crown", "a small natural cowlick", _ART
    ),
    "hairpin": _hair_words("hairpin", "a slim pin securing the hair above the ear", modes=_FREE),
    "hairclip": _hair_words("hairclip", "a small clip fastened at the temple", modes=_FREE),
    "hairband": _hair_words("hairband", "a narrow band holding the hair back", modes=_FREE),
    "ribbon": _hair_words("hair ribbon", "a ribbon tied around the gathered hair", modes=_FREE),
}


# Usable lengths at the crown and nape, including the length needed before tying
# a style up. A long bun has ample hair but no loose section to tuck at the ear.
class HairLength(IntEnum):
    BARE = 0
    CLIPPED = 1
    SHORT = 2
    EAR = 3
    NAPE = 4
    SHOULDER = 5
    LONG = 6


@dataclass(frozen=True, slots=True)
class CutShape:
    length: HairLength
    crown: HairLength
    nape: HairLength
    fringes: tuple[str, ...]  # first is the neutral fallback; singleton = fixed
    details: tuple[str, ...]
    tuckable: bool = False

    @property
    def fixed_fringe(self) -> bool:
        return len(self.fringes) == 1


_BARE, _CLIPPED, _SHORT, _EAR, _NAPE, _SHOULDER, _LONG = HairLength
_SHORT_FRINGES = ("forehead", "short", "choppy")
_LOOSE_FRINGES = (
    "forehead",
    "pinned back",
    "blunt",
    "swept",
    "parted",
    "curtain",
    "asymmetrical",
    "choppy",
    "wispy",
    "short",
    "long",
    "hair over one eye",
)
_LOOSE_DETAILS = ("ahoge", "hairpin", "hairclip", "hairband")
_BALD = CutShape(_BARE, _BARE, _BARE, ("none",), ())
_BUZZ = CutShape(_CLIPPED, _CLIPPED, _CLIPPED, ("none",), ())
_PIXIE = CutShape(_SHORT, _SHORT, _CLIPPED, _SHORT_FRINGES, ())
_SHORT_TOP = CutShape(_SHORT, _SHORT, _CLIPPED, _SHORT_FRINGES, ("ahoge",))
_LONG_TOP = CutShape(_EAR, _EAR, _CLIPPED, _LOOSE_FRINGES, _LOOSE_DETAILS, True)
_SWEPT_BACK = CutShape(_SHORT, _EAR, _CLIPPED, ("forehead",), ())
_CURTAINS = CutShape(_EAR, _EAR, _SHORT, ("parted",), _LOOSE_DETAILS, True)
_BOB = CutShape(_EAR, _EAR, _SHORT, _LOOSE_FRINGES, _LOOSE_DETAILS, True)
_SHAG = CutShape(_NAPE, _EAR, _NAPE, _LOOSE_FRINGES, _LOOSE_DETAILS, True)
_MID = CutShape(_SHOULDER, _SHOULDER, _NAPE, _LOOSE_FRINGES, _LOOSE_DETAILS, True)
_LOOSE = CutShape(_LONG, _LONG, _LONG, _LOOSE_FRINGES, _LOOSE_DETAILS, True)
_HIME = CutShape(_LONG, _LONG, _LONG, ("blunt",), _LOOSE_DETAILS, True)
_TIED = CutShape(_SHOULDER, _SHOULDER, _NAPE, ("forehead", "pinned back"), ("ribbon", "hairband"))
_SHORT_TIED = CutShape(_NAPE, _NAPE, _NAPE, ("forehead", "pinned back"), ("ribbon",))
WOMAN_TIED_FRINGES = {
    "forehead": 5,
    "blunt": 5,
    "swept": 5,
    "parted": 5,
    "curtain": 5,
    "wispy": 5,
    "pinned back": 1,
}
"""A woman's tied cut (not locs) wears an ordinary fringe; pinned back is a fifth as likely
(FEAT-020 follow-up, user, 2026-12-08). Men and locs keep the shape's fringes."""
_HALF_UP = CutShape(_SHOULDER, _SHOULDER, _NAPE, _LOOSE_FRINGES, ("ribbon", "hairpin"), True)
_SCALP_BRAID = CutShape(_NAPE, _NAPE, _NAPE, ("forehead",), ())
_NATURAL = CutShape(_EAR, _EAR, _EAR, ("none",), ())

_NATURAL_TEXTURES = ("straight", "wavy", "curly")
_ALL_TEXTURES = (*_NATURAL_TEXTURES, "messy", "fluffy", "layered")
_SMOOTH = ("straight", "wavy")
CUT_WEIGHT = 2
"""A cut's usual share of its texture affinity within its family; a rarer cut has 1."""
_WOMAN_BRAID_WEIGHT = 7
"""A woman's braid-family weight on a finer scale, so French braid at CUT_WEIGHT gets about
a third of an even share (2/37 against 1/6; FEAT-022). The family's own weight still comes
from CUT_WEIGHT, so braids as a whole keep their share."""


@dataclass(frozen=True, slots=True)
class HairCut:
    family: str
    shape: CutShape
    words: HairWords
    textures: tuple[str, ...]  # first is the neutral result
    woman_style: str | None  # None means ineligible for this subject
    man_style: str | None
    woman_weight: int = CUT_WEIGHT
    man_weight: int = CUT_WEIGHT


def _cut(
    family: str,
    shape: CutShape,
    woman: str | None,
    man: str | None,
    tags: str,
    phrase: str,
    *,
    textures: tuple[str, ...] = _ALL_TEXTURES,
    modes: tuple[str, ...] = PALETTE_MODES,
    photo: str | None = None,
    woman_weight: int = CUT_WEIGHT,
    man_weight: int = CUT_WEIGHT,
) -> HairCut:
    words = _hair_words(tags, phrase, photo, modes)
    return HairCut(family, shape, words, textures, woman, man, woman_weight, man_weight)


BASE_CUTS = {
    "bald": _cut(
        "clipped", _BALD, None, "shaved", "bald", "a completely shaven head", textures=("none",)
    ),
    "buzz": _cut(
        "clipped",
        _BUZZ,
        "short",
        "buzz cut",
        "buzz cut, very short hair",
        "a uniformly clipped buzz cut",
        textures=_NATURAL_TEXTURES,
        man_weight=1,
    ),
    "very short": _cut(
        "crop",
        _PIXIE,
        "short",
        "crew cut",
        "very short hair",
        "a close cut just above the ears",
        textures=_NATURAL_TEXTURES,
    ),
    "pixie": _cut(
        "crop",
        _PIXIE,
        "short",
        None,
        "pixie cut, short hair",
        "a close pixie with a neat tapered nape",
    ),
    "crew": _cut(
        "crop",
        _SHORT_TOP,
        "short",
        "crew cut",
        "crew cut, short hair",
        "a crew cut with a little length on top",
    ),
    "textured crop": _cut(
        "crop",
        _SHORT_TOP,
        "short",
        "textured crop",
        "short hair, textured crop",
        "a short, choppy crop brushed forward",
    ),
    "bob": _cut("bob", _BOB, "bob", "medium", "bob cut", "a jaw-length bob"),
    "inverted bob": _cut(
        "bob",
        _BOB,
        "bob",
        "medium",
        "inverted bob, bob cut",
        "a graduated bob with longer front sections and a short nape",
    ),
    "undercut": _cut(
        "fade",
        _LONG_TOP,
        "short",
        "undercut",
        "undercut",
        "an undercut with the top left long and the sides clipped",
    ),
    "fade": _cut(
        "fade",
        _SHORT_TOP,
        "short",
        "close fade",
        "fade haircut, short hair",
        "a close fade graduating to a short textured top",
    ),
    "taper fade": _cut(
        "fade",
        _SHORT_TOP,
        "short",
        "close fade",
        "taper fade, short hair",
        "a taper through the temples and nape with length on top",
    ),
    "slicked back": _cut(
        "swept back",
        _SWEPT_BACK,
        "short",
        "swept back",
        "hair slicked back, short hair",
        "hair smoothed back off the forehead",
    ),
    "quiff": _cut(
        "swept back",
        _SWEPT_BACK,
        "short",
        "swept back",
        "quiff",
        "a raised front swept away from the forehead",
    ),
    "pompadour": _cut(
        "swept back",
        _SWEPT_BACK,
        "short",
        "swept back",
        "pompadour",
        "a high, rounded crest swept back from the brow",
    ),
    "side part": _cut(
        "parted cut",
        _LONG_TOP,
        "short",
        "side parting",
        "hair parted to the side",
        "shorter sides and a deep side part",
    ),
    "curtain cut": _cut(
        "parted cut",
        _CURTAINS,
        "bob",
        "medium",
        "curtained hair, parted bangs",
        "an ear-length cut divided into center-parted curtains",
        textures=_SMOOTH,
    ),
    "shag": _cut(
        "layers", _SHAG, "short", "messy", "shaggy hair", "shaggy layers ending at the nape"
    ),
    "wolf cut": _cut(
        "layers",
        _SHAG,
        "bob",
        "messy",
        "medium hair, messy hair, layered hair",
        "shaggy crown layers with a longer tapered nape",
    ),
    "mullet": _cut(
        "layers",
        _SHAG,
        "short",
        "messy",
        "mullet",
        "short sides framing a longer section at the back",
    ),
    "medium": _cut(
        "loose", _MID, "bob", "medium", "medium hair", "loose hair reaching just past the jaw"
    ),
    "shoulder length": _cut(
        "loose",
        _MID,
        "long",
        "medium",
        "shoulder-length hair",
        "loose hair resting on the shoulders",
    ),
    "long": _cut(
        "loose", _LOOSE, "long", "medium", "long hair", "loose hair falling below the shoulders"
    ),
    "hime": _cut(
        "layers",
        _HIME,
        "long",
        None,
        "hime cut, long hair",
        "long straight hair with level cheek-length sidelocks",
        textures=("straight",),
        modes=_ART,
    ),
    "very long": _cut(
        "loose",
        _LOOSE,
        "long",
        "medium",
        "very long hair",
        "long hair cascading well down the back",
        modes=_FREE,
    ),
    "drill curls": _cut(
        "loose",
        _LOOSE,
        "long",
        None,
        "drill hair",
        "long, spiraling ringlets",
        textures=("curly",),
        modes=_FREE,
        photo="long hair set in defined spiral curls",
    ),
    "high ponytail": _cut(
        "ponytail",
        _TIED,
        "ponytail",
        "swept back",
        "high ponytail",
        "one ponytail tied high at the crown",
    ),
    "low ponytail": _cut(
        "ponytail",
        _TIED,
        "ponytail",
        "swept back",
        "low ponytail",
        "one ponytail gathered low at the nape",
    ),
    "side ponytail": _cut(
        "ponytail",
        _TIED,
        "ponytail",
        None,
        "side ponytail",
        "one ponytail secured just behind one ear",
    ),
    "folded ponytail": _cut(
        "ponytail",
        _TIED,
        "ponytail",
        None,
        "folded ponytail",
        "a single tail folded back through its tie",
    ),
    "short ponytail": _cut(
        "ponytail",
        _SHORT_TIED,
        "ponytail",
        "swept back",
        "short ponytail",
        "a short ponytail tied at the back",
    ),
    "single bun": _cut(
        "bun",
        _TIED,
        "long",
        "swept back",
        "single hair bun",
        "a single compact knot at the back of the head",
    ),
    "low bun": _cut(
        "bun",
        _TIED,
        "long",
        "swept back",
        "low bun",
        "hair twisted into one low knot at the nape",
    ),
    "messy bun": _cut(
        "bun",
        _TIED,
        "long",
        "swept back",
        "messy bun",
        "hair gathered loosely into a single tousled knot",
    ),
    "double bun": _cut(
        "bun",
        _TIED,
        "long",
        None,
        "double bun",
        "two compact knots placed symmetrically on the crown",
        modes=_ART,
    ),
    "half updo": _cut(
        "half up",
        _HALF_UP,
        "long",
        "medium",
        "half updo",
        "the top half gathered at the back with the lower lengths left loose",
    ),
    "half-up bun": _cut(
        "half up",
        _HALF_UP,
        "long",
        "medium",
        "half updo, hair bun",
        "the upper half wound into a small knot over loose hair",
    ),
    "one side up": _cut(
        "half up",
        _HALF_UP,
        "long",
        None,
        "one side up",
        "a section gathered at one side above the ear",
        modes=_FREE,
    ),
    "two side up": _cut(
        "half up",
        _HALF_UP,
        "long",
        None,
        "two side up",
        "small side sections tied above each ear over loose hair",
        modes=_FREE,
    ),
    "single braid": _cut(
        "braid",
        _TIED,
        "braid",
        "swept back",
        "single braid",
        "one braid falling from the nape",
        woman_weight=_WOMAN_BRAID_WEIGHT,
    ),
    "side braid": _cut(
        "braid",
        _TIED,
        "braid",
        "swept back",
        "side braid",
        "a single braid brought forward over one shoulder",
        woman_weight=_WOMAN_BRAID_WEIGHT,
    ),
    "twin braids": _cut(
        "braid",
        _TIED,
        "braid",
        "swept back",
        "twin braids",
        "two separate braids descending behind the ears",
        woman_weight=_WOMAN_BRAID_WEIGHT,
    ),
    "french braid": _cut(
        "braid",
        _TIED,
        "braid",
        "swept back",
        "french braid",
        "one braid woven close to the scalp from crown to nape",
        woman_weight=CUT_WEIGHT,  # about a third of its old share (user, 2026-12-08)
    ),
    "crown braid": _cut(
        "braid",
        _TIED,
        "braid",
        None,
        "crown braid",
        "one braid wrapped around the hairline like a crown",
        woman_weight=_WOMAN_BRAID_WEIGHT,
    ),
    "braided ponytail": _cut(
        "braid",
        _TIED,
        "braid",
        "swept back",
        "braided ponytail",
        "one gathered tail braided from its tie to the ends",
        woman_weight=_WOMAN_BRAID_WEIGHT,
    ),
    "twintails": _cut(
        "twintails", _TIED, "twintails", None, "twintails", "two tails secured high on either side"
    ),
    "low twintails": _cut(
        "twintails", _TIED, "twintails", None, "low twintails", "two tails tied low behind the ears"
    ),
    "short twintails": _cut(
        "twintails",
        _SHORT_TIED,
        "twintails",
        None,
        "short twintails",
        "two short tails tied at either side of the nape",
    ),
    "locs": _cut(
        "natural styles",
        _TIED,
        "braid",
        "dreadlocks",
        "dreadlocks",
        "rope-like locs tied back from the face",
        textures=("curly",),
        woman_weight=1,
        man_weight=1,
    ),
    "cornrows": _cut(
        "natural styles",
        _SCALP_BRAID,
        "braid",
        "cornrows",
        "cornrows",
        "narrow rows braided tightly along the scalp",
        textures=_NATURAL_TEXTURES,
        woman_weight=0,  # never assigned to a woman (user, 2026-12-08); stored sheets keep it
    ),
    "afro": _cut(
        "natural styles",
        _NATURAL,
        "short",
        "short afro",
        "afro",
        "a rounded, full head of natural coils",
        textures=("curly",),
    ),
    "twists": _cut(
        "natural styles",
        _NATURAL,
        "short",
        "twists",
        "hair twists",
        "short sections styled into two-strand twists",
        textures=("curly",),
    ),
}
FULL_SILHOUETTE_CUTS = frozenset({"buzz", "locs", "cornrows", "afro", "twists"})
"""Cuts that already show the whole head: a bare hairline gets no "forehead" words."""
BARE_HAIRLINES = frozenset({"none", "forehead"})
ILLUSTRATION_CUTS = {"afro": "very short"}
"""Cuts an illustration model draws as another (FEAT-016); the sheet keeps its own."""
ILLUSTRATION_WOMAN_CUTS = {**ILLUSTRATION_CUTS, "buzz": "very short", "crew": "pixie"}
"""An illustrated woman also gets no buzz (FEAT-016) or crew cut (FEAT-022)."""


@dataclass(frozen=True, slots=True)
class HairStructure:
    base_cut: str
    texture: str
    fringe: str
    hair_detail: str


def legacy_hair_style(base_cut: str, *, male: bool, texture: str | None = None) -> str:
    cut = BASE_CUTS[base_cut]
    style = cut.man_style if male else cut.woman_style
    if style is None:
        raise ValueError(f"{base_cut!r} is ineligible for this subject")
    if male and style == "medium" and texture in ("wavy", "curly"):
        return f"medium {texture}"
    return style


def legacy_fringe(fringe: str) -> str:
    return {"blunt": "blunt", "swept": "swept", "asymmetrical": "swept"}.get(fringe, "parted")


def legacy_ornament(hair_detail: str) -> str:
    if hair_detail in ("hairclip", "hairpin"):
        return "clip"
    return hair_detail if hair_detail in ("ribbon", "hairband") else "none"


def hair_reaches_ear(sheet: CharacterSheet | ManSheet) -> bool:
    """Can a loose section actually be tucked at the ear in this cut?"""
    if sheet.appearance is not None:
        return BASE_CUTS[sheet.appearance.base_cut].shape.tuckable
    return sheet.hair_style in {"bob", "long", "medium", "medium wavy", "medium curly"}


# Extra family weight per compatible texture unit for grounded men's cuts.
# The clipped family keeps its baseline weight because it also contains bald heads.
_SHORT_SHAPED_FAMILIES = {"crop", "fade", "swept back", "parted cut"}
_MAN_FAMILY_BONUS = {"faithful": 4, "stylized": 1}


@lru_cache(maxsize=128)
def _cut_families(
    mode: str, male: bool, texture_priors: tuple[tuple[str, int], ...], natural: int = 0
) -> tuple[dict[str, Option], dict[str, dict[str, Option]]]:
    """Avoid inflated family mass from large banks of substyles. Within a family,
    favour cuts that can accommodate more of this subject's texture distribution.

    A family weighs as its most likely cut at the usual CUT_WEIGHT, so a rarer cut (buzz
    for a man, locs) loses share within its family only. `natural` is the look's prior for
    the natural-styles texture ("afro" in LOOKS), which favours that family for a man."""
    families: dict[str, dict[str, Option]] = {}
    usual: dict[str, int] = {}
    for name, cut in BASE_CUTS.items():
        if mode not in cut.words.modes or (cut.man_style if male else cut.woman_style) is None:
            continue
        affinity = sum(w for t, w in texture_priors if t in cut.textures or cut.shape is _BALD)
        if affinity and (cut.man_weight if male else cut.woman_weight):
            weight = affinity * (cut.man_weight if male else cut.woman_weight)
            families.setdefault(cut.family, {})[name] = Option("", weight)
            usual[cut.family] = max(usual.get(cut.family, 0), affinity * CUT_WEIGHT)

    bonus = _MAN_FAMILY_BONUS.get(mode, 0) if male else 0
    family_weights = {}
    for family in families:
        weight = usual[family]
        if family in _SHORT_SHAPED_FAMILIES:
            weight *= 1 + bonus
        elif family == "natural styles":
            weight += natural * bonus * CUT_WEIGHT
        family_weights[family] = Option("", weight)
    return family_weights, families


def woman_tied_cut(name: str, *, male: bool) -> bool:
    """A woman's ponytail, bun, braid or twintails, which take WOMAN_TIED_FRINGES."""
    return not male and name != "locs" and BASE_CUTS[name].shape in (_TIED, _SHORT_TIED)


def cut_fringe_weights(name: str, *, male: bool) -> dict[str, int]:
    """The fringes a cut can be sampled with, by weight; the first is the neutral one."""
    if woman_tied_cut(name, male=male):
        return dict(WOMAN_TIED_FRINGES)
    return dict.fromkeys(BASE_CUTS[name].shape.fringes, 1)


def sample_hair_structure(
    base_seed: int,
    mode: str,
    *,
    male: bool = False,
    look: Look | None = None,
    both_eyes: bool = False,
    banned_traits: Collection[str] = (),
) -> HairStructure:
    if mode not in PALETTE_MODES:
        raise ValueError(f"unknown palette mode {mode!r}")
    natural = 0
    if look is not None and mode != "free":
        # A look's "afro" prior is drawn as curly hair: coily textures are retired (FEAT-016).
        merged: dict[str, int] = {}
        for t, w in look.texture.items():
            name = "curly" if t == "afro" else t
            merged[name] = merged.get(name, 0) + w
        priors = tuple(merged.items())
        natural = look.texture.get("afro", 0)
    else:
        priors = tuple((t, 3 if t in _NATURAL_TEXTURES else 1) for t in _ALL_TEXTURES)
    namespace = ("hair structure", base_seed, mode, "man" if male else "woman")
    weights, families = _cut_families(mode, male, priors, natural)
    family = pick(weights, *namespace, "family")
    name = pick(families[family], *namespace, "cut")
    cut = BASE_CUTS[name]
    textures = {t: Option("", w) for t, w in priors if t in cut.textures}
    texture = pick(textures, *namespace, "texture") if textures else cut.textures[0]
    fringes = {
        f: Option("", w)
        for f, w in cut_fringe_weights(name, male=male).items()
        if mode in HAIR_FRINGES[f].modes and not (both_eyes and f == "hair over one eye")
    }
    fringe = pick(fringes, *namespace, "fringe") if fringes else cut.shape.fringes[0]

    # A separate roll sets the prevalence of details, independent of how many
    # compatible items a new cut or a future catalog revision introduces.
    detail = "none"
    if derive_seed(*namespace, "wear detail") % 100 < 12:
        details = {
            d: Option("", 1)
            for d in cut.shape.details
            if mode in HAIR_DETAILS[d].modes
            and d not in banned_traits
            and legacy_ornament(d) not in banned_traits
            and not (male and mode != "free" and d == "ahoge")
        }
        if details:
            detail = pick(details, *namespace, "detail")
    return HairStructure(name, texture, fringe, detail)


def _table(weights: Mapping[str, int]) -> dict[str, Option]:
    return {name: Option("", weight) for name, weight in weights.items()}


def _words(table: Mapping[str, Word]) -> dict[str, Option]:
    return {name: Option(word.photo, word.weight) for name, word in table.items()}


@dataclass(frozen=True, slots=True)
class ManSheet(SheetAppearance):
    look: str
    """A key of LOOKS."""
    skin: str
    hair_colour: str
    hair_style: str
    facial_hair: str
    eye_colour: str
    expression: str
    greying_from: int
    """The age his hair starts to grey (GREYING_FROM)."""
    glasses: bool
    base_seed: int
    hair_shade: str | None = None
    fm_skin_tone: int | None = None
    """The selected portrait tone after the bounded variation around FM's value."""

    @classmethod
    def from_json(cls, text: str, base_seed: int) -> ManSheet:
        return sheet_from_json(ManSheet, ManSheetV2, text, base_seed)

    def describe(self) -> str:
        skin = (
            self.skin
            if self.fm_skin_tone is None
            else skin_shade(self.fm_skin_tone, mode=effective_palette_mode(self))
        )
        return (
            f"{self.look}, {skin} skin, {self.hair_shade or self.hair_colour} {self.hair_style} hair, "
            f"facial hair {self.facial_hair}, {self.eye_colour} eyes, {self.expression}, "
            f"greying from {self.greying_from}{', glasses' if self.glasses else ''}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ManSheetV2(ManSheet):
    appearance: Appearance

    @property
    def fringe(self) -> str:
        return self.appearance.fringe

    @property
    def eye_shape(self) -> str:
        return self.appearance.eye_shape


# Old builders, age rules and QC index the v1 vocabularies. Keep their keys
# usable while the full color, cut, eyes and expression live in appearance.
_MAN_HAIR_KEYS = {
    "black": "black",
    "brown": "brown",
    "blonde": "blond",
    "red": "ginger",
    "grey": "grey",
    "blue": "black",
    "green": "black",
    "purple": "dark brown",
    "aqua": "grey",
    "pink": "ginger",
}
_MAN_EYE_KEYS = {
    "brown": "brown",
    "dark brown": "dark brown",
    "blue": "blue",
    "green": "green",
    "grey": "grey",
    "amber": "hazel",
    "aqua": "blue",
    "purple": "grey",
    "red": "hazel",
    "pink": "hazel",
    "golden": "hazel",
    "yellow": "hazel",
}


def sample_man_sheet(
    career_key: str,
    unique_id: int,
    version: int,
    *,
    nation: int | None = None,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    fm_hair_colour: int | None = None,
    fm_skin_tone: int | None = None,
    palette_mode: str | None = None,
    palette_revision: int = PALETTE_REVISION,
    round_eyes: float = 0.0,
    banned_traits: Collection[str] = (),
) -> ManSheet:
    """The men's sheet for a person. Same inputs, same sheet.

    `nation` is the game's database ID of the person's nation (core/nations.py); without one,
    or for a nation not listed, the look comes from the world's mix. Personality re-weights
    the expression only, as for the women's sheet.
    """

    def choose(table: Mapping[str, Option], name: str) -> str:
        return pick(table, "man sheet", career_key, unique_id, version, name)

    region = region_of(nation)
    look_name = choose(_table(REGIONS[region] if region else WORLD), "look")
    look = LOOKS[look_name]
    base_seed = derive_seed("seed", career_key, unique_id, version)
    shared = {
        "look": look_name,
        "base_seed": base_seed,
        "facial_hair": choose(_words(FACIAL_HAIR), "facial hair"),
        "greying_from": int(choose(GREYING_FROM, "greying from")),
        "glasses": choose(GLASSES, "glasses") == "yes"
        and (palette_mode is None or "glasses" not in banned_traits),
    }
    if palette_mode is not None:
        fallback = choose(_table(look.hair), "hair colour")
        appearance = sample_appearance(
            career_key,
            unique_id,
            version,
            palette_mode=palette_mode,
            fm_hair_colour=fm_hair_colour,
            fm_skin_tone=fm_skin_tone,
            fallback_colour=fallback,
            personality=personality,
            personality_weight=personality_weight,
            palette_revision=palette_revision,
            round_eyes=round_eyes,
            banned_traits=banned_traits,
            look=look,
        )
        tone = appearance.skin_step
        hair = fallback
        if appearance.hair_family is not None and appearance.hair_origin != "fallback":
            hair = _MAN_HAIR_KEYS[appearance.hair_family]
        shade = (
            swatch_by_id(appearance.swatch_id).shade
            if appearance.swatch_id is not None and appearance.hair_origin != "fallback"
            else None
        )
        return ManSheetV2(
            **shared,
            appearance=appearance,
            hair_colour=hair,
            hair_shade=shade,
            hair_style=legacy_hair_style(
                appearance.base_cut, male=True, texture=appearance.texture
            ),
            skin=skin_key(tone, male=True, mode=palette_mode)
            if tone is not None
            else choose(_table(look.skin), "skin"),
            fm_skin_tone=tone,
            eye_colour=_MAN_EYE_KEYS[appearance.eye_primary],
            expression=appearance.legacy_expression,
        )

    texture = choose(_table(look.texture), "texture")
    favoured = (lean.expression for lean in personality_leans(personality))
    expressions = weighted(_words(EXPRESSION), favoured, personality_weight)
    hair_seed = derive_seed("fm hair", career_key, unique_id, fm_hair_colour)
    family, shade = hair_swatch(fm_hair_colour, hair_seed, version)
    tone = skin_swatch(fm_skin_tone, derive_seed(base_seed, "fm skin"))
    # Keep the established men's keys used by the tagger, ageing and backdrop selection.
    hair = {"red": "ginger", "blonde": "blond"}.get(family, family)
    return ManSheet(
        **shared,
        skin=skin_key(tone, male=True) if tone is not None else choose(_table(look.skin), "skin"),
        hair_colour=hair or choose(_table(look.hair), "hair colour"),
        hair_style=choose(_table(TEXTURES[texture]), "hair style"),
        eye_colour=choose(_table(look.eyes), "eye colour"),
        expression=choose(expressions, "expression"),
        hair_shade=shade,
        fm_skin_tone=tone,
    )


@dataclass(frozen=True, slots=True)
class Drawn:
    """What a picture of a man shows at one age: keys of the tables above."""

    hair_colour: str
    """The sheet's colour, or "grey" once his hair has fully greyed."""
    greying: bool
    """Going grey at the temples (before it is grey all over)."""
    facial_hair: str
    hair_shade: str | None = None


def drawn(sheet: ManSheet, age: int) -> Drawn:
    """The sheet as drawn at `age` (real age in years at drawing time)."""
    facial = sheet.facial_hair
    if age < SHAVEN_BELOW_AGE:
        facial = "none"
    elif age < STUBBLE_BELOW_AGE and facial not in ("none", "stubble"):
        facial = "stubble"
    coloured = HAIR_STYLE[sheet.hair_style].coloured
    if not coloured and sheet.appearance is not None:
        return Drawn("", False, facial)
    grey = coloured and age >= sheet.greying_from + GREY_AFTER_YEARS
    greying = coloured and not grey and age >= sheet.greying_from
    return Drawn(
        "grey" if grey else sheet.hair_colour,
        greying,
        facial,
        sheet.hair_shade if coloured and not grey else None,
    )
