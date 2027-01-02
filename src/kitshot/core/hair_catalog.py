"""Shared v2 haircut vocabulary, eligibility, and legacy projections."""

from dataclasses import dataclass
from enum import IntEnum

from kitshot.core.settings_values import PALETTE_MODES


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
BALD_SHAPE = CutShape(_BARE, _BARE, _BARE, ("none",), ())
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

NATURAL_TEXTURES = ("straight", "wavy", "curly")
DEFAULT_TEXTURES = (*NATURAL_TEXTURES, "messy", "fluffy", "layered")
_SMOOTH = ("straight", "wavy")
CUT_WEIGHT = 2
"""A cut's usual share of its texture affinity within its family; a rarer cut has 1."""
_WOMAN_BRAID_WEIGHT = 7
"""A woman's braid-family weight on a finer scale, so French braid at CUT_WEIGHT gets about
a third of an even share (2/37 against 1/6; FEAT-022). The family's own weight still comes
from CUT_WEIGHT, so braids as a whole keep their share."""
_SWEPT_BACK_WEIGHT = 5
"""A finer scale for the swept-back family so pompadour at CUT_WEIGHT gets half of its old
even share (2/12 against 1/3) for both sexes without changing the family's overall share."""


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
    textures: tuple[str, ...] = DEFAULT_TEXTURES,
    modes: tuple[str, ...] = PALETTE_MODES,
    photo: str | None = None,
    woman_weight: int = CUT_WEIGHT,
    man_weight: int = CUT_WEIGHT,
) -> HairCut:
    words = _hair_words(tags, phrase, photo, modes)
    return HairCut(family, shape, words, textures, woman, man, woman_weight, man_weight)


BASE_CUTS = {
    "bald": _cut(
        "clipped",
        BALD_SHAPE,
        None,
        "shaved",
        "bald",
        "a completely shaven head",
        textures=("none",),
    ),
    "buzz": _cut(
        "clipped",
        _BUZZ,
        "short",
        "buzz cut",
        "buzz cut, very short hair",
        "a uniformly clipped buzz cut",
        textures=NATURAL_TEXTURES,
        man_weight=1,
    ),
    "very short": _cut(
        "crop",
        _PIXIE,
        "short",
        "crew cut",
        "very short hair",
        "a close cut just above the ears",
        textures=NATURAL_TEXTURES,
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
        woman_weight=_SWEPT_BACK_WEIGHT,
        man_weight=_SWEPT_BACK_WEIGHT,
    ),
    "quiff": _cut(
        "swept back",
        _SWEPT_BACK,
        "short",
        "swept back",
        "quiff",
        "a raised front swept away from the forehead",
        woman_weight=_SWEPT_BACK_WEIGHT,
        man_weight=_SWEPT_BACK_WEIGHT,
    ),
    "pompadour": _cut(
        "swept back",
        _SWEPT_BACK,
        "short",
        "swept back",
        "pompadour",
        "a high, rounded crest swept back from the brow",
        woman_weight=CUT_WEIGHT,  # half of its old share (user, 2026-12-30)
        man_weight=CUT_WEIGHT,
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
        textures=NATURAL_TEXTURES,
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
ILLUSTRATION_POMPADOUR_KEPT = 2
"""An illustrated pompadour is kept on one sheet in this many (user, 2026-12-30);
combined with its halved sampling share, new sheets draw it at a quarter of the old rate."""
ILLUSTRATION_POMPADOUR_FALLBACK = "slicked back"
"""Cut drawn on an illustration model when a sheet's pompadour is not kept."""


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


def woman_tied_cut(name: str, *, male: bool) -> bool:
    """A woman's ponytail, bun, braid or twintails, which take WOMAN_TIED_FRINGES."""
    return not male and name != "locs" and BASE_CUTS[name].shape in (_TIED, _SHORT_TIED)


def cut_fringe_weights(name: str, *, male: bool) -> dict[str, int]:
    """The fringes a cut can be sampled with, by weight; the first is the neutral one."""
    if woman_tied_cut(name, male=male):
        return dict(WOMAN_TIED_FRINGES)
    return dict.fromkeys(BASE_CUTS[name].shape.fringes, 1)
