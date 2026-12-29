"""Versioned portrait colors, their seeded selection, and prompt projections."""

from __future__ import annotations

from dataclasses import dataclass
from random import Random

from kitshot.core.fm_palette import HAIR, SKIN, fm_skin_code

# Seven neighbouring shades per FM anchor. Keep head-hair depth while varying its
# undertone and warmth. These words are used directly by the portrait models.
_HAIR_VARIANTS = {
    "pale blonde": (
        "light flaxen blonde",
        "champagne blonde",
        "pale wheat blonde",
        "pearl blonde",
        "light beige blonde",
        "pale buttery blonde",
        "pale ash blonde",
    ),
    "light brown": (
        "sandy light brown",
        "light hazelnut brown",
        "light ash brown",
        "light toffee brown",
        "light mushroom brown",
        "light caramel brown",
        "light walnut brown",
    ),
    "chestnut brown": (
        "warm chestnut brown",
        "cocoa chestnut brown",
        "mahogany brown",
        "walnut brown",
        "rich chestnut brown",
        "cinnamon brown",
        "roasted chestnut brown",
    ),
    "natural ginger": (
        "honey ginger",
        "copper ginger",
        "soft strawberry ginger",
        "burnished ginger",
        "golden ginger",
        "cinnamon ginger",
        "light copper ginger",
    ),
    "soft black": (
        "soft espresso black",
        "soft charcoal black",
        "cool soft black",
        "warm brown-black",
        "muted ink black",
        "soft raven black",
        "smoky black",
    ),
    "ash grey": (
        "pewter grey",
        "smoky silver grey",
        "cool ash grey",
        "warm ash grey",
        "soft pearl grey",
        "muted steel grey",
        "dove grey",
    ),
    "golden blonde": (
        "honey blonde",
        "amber blonde",
        "soft golden blonde",
        "wheat blonde",
        "caramel blonde",
        "warm beige blonde",
        "butterscotch blonde",
    ),
    "dark ash blonde": (
        "sandy dark blonde",
        "dark wheat blonde",
        "cool dark blonde",
        "smoky dark blonde",
        "dark mushroom blonde",
        "dark beige blonde",
        "dark honey blonde",
    ),
    "warm light brown": (
        "golden light brown",
        "light honey brown",
        "light cinnamon brown",
        "sandy golden brown",
        "light caramel brown",
        "warm fawn brown",
        "light amber brown",
    ),
    "medium brown": (
        "walnut brown",
        "milk chocolate brown",
        "warm hazelnut brown",
        "chestnut brown",
        "medium ash brown",
        "medium mocha brown",
        "toffee brown",
    ),
    "dark brown": (
        "dark walnut brown",
        "dark chocolate brown",
        "dark chestnut brown",
        "dark mocha brown",
        "dark ash brown",
        "dark mahogany brown",
        "dark coffee brown",
    ),
    "deep brown": (
        "deep espresso brown",
        "deep cocoa brown",
        "deep walnut brown",
        "bittersweet chocolate brown",
        "deep chestnut brown",
        "deep umber brown",
        "deep coffee brown",
    ),
    "copper auburn": (
        "cinnamon auburn",
        "warm chestnut auburn",
        "burnished copper auburn",
        "russet auburn",
        "soft copper auburn",
        "amber copper auburn",
        "muted terracotta auburn",
    ),
    "auburn": (
        "chestnut auburn",
        "deep auburn",
        "mahogany auburn",
        "cinnamon auburn",
        "dark copper auburn",
        "mulled wine auburn",
        "rich russet auburn",
    ),
    "natural black": (
        "espresso black",
        "warm soft black",
        "cool charcoal black",
        "sable black",
        "inky black",
        "brown-black",
        "soft blue-black",
    ),
    "jet black": (
        "raven black",
        "ink black",
        "blue-black",
        "onyx black",
        "midnight black",
        "deep espresso black",
        "coal black",
    ),
    "charcoal black": (
        "smoky charcoal black",
        "graphite black",
        "cool charcoal black",
        "dark gunmetal black",
        "soft charcoal black",
        "slate black",
        "deep charcoal black",
    ),
    "dark slate grey": (
        "graphite grey",
        "dark steel grey",
        "dark pewter grey",
        "smoky slate grey",
        "deep ash grey",
        "dark blue-grey",
        "dark graphite grey",
    ),
}


def _cycle(slots: tuple[HairSwatch, ...], seed: int, version: int) -> HairSwatch:
    choices = list(slots)
    Random(seed).shuffle(choices)
    return choices[(version - 1) % len(choices)]


def hair_swatch(code: int | None, seed: int, version: int) -> tuple[str | None, str | None]:
    """Legacy faithful projection, sharing the exact permutation with v2."""
    if type(code) is not int or code not in FAITHFUL_SWATCHES:
        return None, None
    entry = _cycle(FAITHFUL_SWATCHES[code], seed, version)
    return entry.family, entry.shade


def anime_hair_words(shade: str, family_words: str = "") -> str:
    if shade == "brown-black" and not family_words:
        # The women's tag prompt otherwise turns this near-black swatch brown.
        return "black hair with warm brown undertones"
    # The model draws copper auburn bright red without the brown family tag.
    if "copper auburn" in shade or shade in _HAIR_VARIANTS["copper auburn"]:
        family_words = "brown hair"
    elif shade == "dark ash blonde" or shade in _HAIR_VARIANTS["dark ash blonde"]:
        # On its own, "ash" often renders silver. Retain the individual shade
        # alongside a blonde anchor that the model and hair check both recognise.
        family_words = "dark golden blonde hair"
    return ", ".join(filter(None, (family_words, f"{shade} hair")))


def hair_tags(family_tags: frozenset[str], shade: str | None) -> frozenset[str]:
    """The tagger categorises auburn as brown/red/orange and dark blond as light brown."""
    if shade is None:
        return family_tags
    if "auburn" in shade:
        return family_tags | {"brown hair", "red hair", "orange hair"}
    if "ginger" in shade:
        return family_tags | {"red hair", "orange hair"}
    if (
        "ash blonde" in shade
        or "dark blonde" in shade
        or shade in _HAIR_VARIANTS["dark ash blonde"]
    ):
        return family_tags | {"light brown hair"}
    return family_tags


PALETTE_REVISION = 1
"""Persisted with a v2 identity. Swatch IDs refer to slots within this revision."""

_SKIN_BANDS = ((0, 1), (2, 7), (8, 9), (10, 19))
# Paired illustration and complexion words for the stylized mid-light steps.
# No strong pale/fair tag here, including at the lower edge of the band.
_MID_LIGHT = (
    ("neutral beige skin", "fair neutral beige"),
    ("soft peach skin", "soft peach"),
    ("peach beige skin", "light peach beige"),
    ("light beige skin", "light neutral beige"),
    ("warm beige skin", "warm light beige"),
    ("light olive skin", "light olive"),
)


def skin_swatch(tone: int | None, seed: int, *, mode: str = "faithful") -> int | None:
    tone = fm_skin_code(tone)
    if tone is None:
        return None
    low, high = 0, len(SKIN) - 1
    if mode == "stylized":
        low, high = next((lo, hi) for lo, hi in _SKIN_BANDS if lo <= tone <= hi)
    offset = (-1, 1, 0, 0, 0, 0, 0, 0)[seed % 8]
    return max(low, min(high, tone + offset))


def skin_key(tone: int, *, male: bool, mode: str = "faithful") -> str:
    if mode == "stylized" and 2 <= tone <= 7:
        return "olive" if male and tone == 7 else "light"
    return SKIN[tone][1 if male else 0]


def skin_shade(tone: int, *, mode: str = "faithful") -> str:
    if mode == "stylized" and 2 <= tone <= 7:
        return _MID_LIGHT[tone - 2][1]
    return SKIN[tone][2]


@dataclass(frozen=True, slots=True)
class SkinPresentation:
    tags: tuple[str, ...]
    illustration: str
    photo: str


def skin_presentation(tone: int, *, mode: str = "faithful") -> SkinPresentation:
    """Project a previously selected FM step, without drawing a second offset."""
    shade = skin_shade(tone, mode=mode)
    tags = (f"{shade} skin",)
    if mode == "stylized" and 2 <= tone <= 7:
        tags = (_MID_LIGHT[tone - 2][0],)
    elif mode == "stylized" and tone <= 1:
        tags = ("pale skin", *tags)
    elif mode == "stylized" and 10 <= tone <= 11:
        tags = ("tan", *tags)
    elif skin_key(tone, male=False) == "dark":
        tags = ("dark skin", *tags)
    elif tone in ((8, 9) if mode == "stylized" else (7, 8)):
        tags = ("lightly tanned skin", *tags)
    return SkinPresentation(
        tags, f"The complexion is {shade}.", f"The skin appears {shade} in neutral light."
    )


@dataclass(frozen=True, slots=True)
class HairSwatch:
    swatch_id: str
    family: str
    """The painted primary family, independently of the source FM family."""
    shade: str
    accent: str | None
    placement: str | None
    tags: tuple[str, ...]
    illustration: str
    photo: str


# Each FM row is in its original, unshuffled slot order. Colors on the right
# of a multi-color slot name an accent only; they never become primary tags.
_STYLIZED_ROWS = {
    1: (("blonde", "pale flax"), ("blonde", "champagne"), ("blonde", "pearl blonde"),
        ("blonde", "platinum"), ("blonde", "light honey"), ("blonde", "beige blonde"),
        ("blonde", "flax", "pearl", "streak"), ("blonde", "flax", "cool blonde", "tip")),
    2: (("brown", "chestnut"), ("brown", "light walnut"), ("brown", "sandy brown"),
        ("blonde", "honey blonde"), ("red", "cinnamon red"), ("blonde", "champagne blonde"),
        ("brown", "light brown", "blonde", "streak"), ("brown", "brown", "honey", "tip")),
    3: (("brown", "espresso"), ("brown", "chestnut"), ("brown", "light hazel brown"),
        ("blonde", "golden honey blonde"), ("red", "red auburn"), ("pink", "dusty rose"),
        ("brown", "chestnut", "copper", "streak"), ("brown", "chestnut", "honey", "tip")),
    4: (("red", "natural ginger"), ("red", "copper"), ("blonde", "strawberry blonde"),
        ("red", "deep ginger"), ("red", "cinnamon red"), ("red", "golden ginger"),
        ("red", "ginger", "flax", "streak"), ("red", "ginger", "light copper", "tip")),
    5: (("black", "soft black"), ("black", "neutral black"), ("blue", "midnight blue"),
        ("purple", "deep violet"), ("green", "deep teal"), ("grey", "charcoal"),
        ("black", "black", "violet", "inner"), ("black", "black", "cool blue", "streak")),
    6: (("grey", "ash grey"), ("grey", "silver"), ("grey", "pewter"),
        ("grey", "pearl grey"), ("grey", "steel grey"), ("grey", "dove grey"),
        ("grey", "ash", "silver", "streak"), ("grey", "ash", "silver", "tip")),
    7: (("blonde", "gold blonde"), ("blonde", "honey blonde"), ("blonde", "wheat"),
        ("blonde", "champagne"), ("blonde", "strawberry blonde"), ("blonde", "beige blonde"),
        ("blonde", "gold", "flax", "streak"), ("blonde", "honey", "pale gold", "tip")),
    8: (("blonde", "dark ash blonde"), ("blonde", "sandy blonde"), ("blonde", "dirty blonde"),
        ("blonde", "wheat"), ("blonde", "honey blonde"), ("blonde", "beige blonde"),
        ("blonde", "ash blonde", "flax", "streak"), ("blonde", "dark blonde", "wheat", "tip")),
    9: (("brown", "dark chestnut"), ("brown", "caramel brown"), ("brown", "light hazel brown"),
        ("blonde", "honey blonde"), ("red", "copper red"), ("blonde", "strawberry blonde"),
        ("brown", "caramel", "flax", "streak"), ("brown", "brown", "copper", "tip")),
    10: (("brown", "espresso"), ("brown", "chestnut"), ("brown", "light brown"),
         ("blonde", "wheat blonde"), ("red", "copper auburn"), ("grey", "cool ash grey"),
         ("brown", "brown", "honey", "streak"), ("brown", "brown", "caramel", "tip")),
    11: (("brown", "dark espresso"), ("brown", "deep chestnut"), ("brown", "walnut brown"),
         ("blonde", "warm honey blonde"), ("red", "deep crimson auburn"), ("purple", "muted plum"),
         ("brown", "espresso", "copper", "inner"), ("brown", "dark brown", "caramel", "tip")),
    12: (("brown", "deep espresso"), ("brown", "bittersweet chestnut"), ("brown", "light walnut"),
         ("blonde", "golden caramel blonde"), ("red", "mahogany red"), ("grey", "smoky charcoal grey"),
         ("brown", "deep brown", "honey", "streak"), ("brown", "espresso", "cinnamon", "tip")),
    13: (("red", "copper auburn"), ("red", "burnished copper"), ("red", "ginger"),
         ("red", "cinnamon red"), ("red", "deep russet"), ("red", "strawberry copper"),
         ("red", "copper", "gold", "streak"), ("red", "auburn", "copper", "tip")),
    14: (("red", "red auburn"), ("red", "mahogany red"), ("red", "copper red"),
         ("red", "russet"), ("red", "muted burgundy"), ("red", "dark cinnamon"),
         ("red", "auburn", "copper", "streak"), ("red", "deep red", "ginger", "tip")),
    15: (("black", "natural black"), ("black", "ink black"), ("blue", "midnight blue"),
         ("purple", "dark plum"), ("green", "dark teal"), ("grey", "graphite"),
         ("black", "black", "blue", "inner"), ("black", "black", "wine", "streak")),
    16: (("black", "jet black"), ("black", "raven black"), ("blue", "deep navy"),
         ("purple", "dark violet"), ("green", "deep green"), ("grey", "gunmetal"),
         ("black", "black", "purple", "inner"), ("black", "black", "cobalt", "streak")),
    17: (("black", "smoky black"), ("black", "ink black"), ("blue", "slate blue"),
         ("purple", "smoky violet"), ("green", "blackened teal"), ("grey", "charcoal"),
         ("black", "black", "indigo", "inner"), ("black", "black", "silver", "streak")),
    18: (("grey", "slate grey"), ("grey", "graphite"), ("grey", "dark steel"),
         ("grey", "smoky silver"), ("grey", "deep ash grey"), ("grey", "dark pewter"),
         ("grey", "slate", "silver", "streak"), ("grey", "graphite", "steel grey", "tip")),
}  # fmt: skip

# Expand abbreviated slot names into unambiguous color words. These are model
# conditioning words; detector vocabulary and optional evidence belong to QC.
_SHADE_WORDS = {
    "pale flax": "pale flaxen blonde", "flax": "flaxen blonde", "wheat": "wheat blonde",
    "light honey": "light honey blonde", "honey": "honey blonde", "gold": "golden blonde",
    "champagne": "champagne blonde", "platinum": "platinum blonde", "ash": "cool ash grey",
    "ash grey": "cool ash grey", "silver": "silver grey", "pewter": "pewter grey",
    "graphite": "graphite charcoal grey", "charcoal": "deep charcoal grey",
    "gunmetal": "gunmetal grey", "slate": "slate grey", "dark steel": "dark steel grey",
    "smoky silver": "smoky silver grey", "dark pewter": "dark pewter grey",
    "espresso": "espresso brown", "dark espresso": "dark espresso brown",
    "deep espresso": "deep espresso brown", "chestnut": "chestnut brown",
    "dark chestnut": "dark chestnut brown", "deep chestnut": "deep chestnut brown",
    "bittersweet chestnut": "bittersweet chestnut brown", "light walnut": "light walnut brown",
    "caramel": "caramel brown", "dark cinnamon": "dark cinnamon red",
    "deep navy": "deep midnight blue", "dark plum": "dark muted plum",
    "deep teal": "deep dark teal", "blackened teal": "dark teal",
}  # fmt: skip

_PHOTO_SHADE = {
    "dusty rose": "muted rose-auburn",
    "dark plum": "deep brown with a muted plum cast",
    "muted plum": "dark chestnut with a muted plum cast",
    "dark violet": "dark brown with a deep violet cast",
    "deep violet": "near-black with deep violet undertones",
    "smoky violet": "dark with smoky violet undertones",
    "midnight blue": "nearly black with a midnight-blue cast",
    "deep navy": "nearly black with a deep navy-blue cast",
    "slate blue": "slate grey with a blue cast",
    "deep teal": "dark with a deep teal cast",
    "dark teal": "dark with a restrained teal cast",
    "blackened teal": "nearly black with a dark teal cast",
    "deep green": "dark with a deep green cast",
}

_ACCENT_TAG = {
    "inner": "colored inner hair",
    "streak": "streaked hair",
    "tip": "gradient hair",
    "split": "split-color hair",
}

# Each accent template names the primary color and the placement on the head.
_ACCENT_WORDS = {
    "inner": ("{accent} inner hair", "An underlayer of {accent} shows beneath the {base} hair.",
              "The {base} outer strands part to reveal a fine {accent} underlayer."),
    "streak": ("{accent} highlights", "Narrow streaks of {accent} run through the {base} hair.",
               "Fine {accent} highlights follow the direction of the {base} strands."),
    "tip": ("{accent} tips", "The {base} roots gradually turn {accent} at the tips.",
            "The {base} roots blend into {accent} ends."),
    "split": ("{accent} on one side", "The hair is {base} on the left and {accent} on the right.",
              "Beneath natural roots the hair is dyed {base} on the left and {accent} on the right."),
}  # fmt: skip


def expanded_hair_shade(shade: str, *, photo: bool = False, free: bool = False) -> str:
    """Expand a stored primary or accent shade for cohesive Z-Image prose.

    Photographic grounding follows the existing swatch projection, including
    the free palette's literal dye colours. Stored swatches remain unchanged.
    """
    words = _SHADE_WORDS.get(shade, shade)
    return _PHOTO_SHADE.get(shade, words) if photo and not free else words


def _hair_entry(
    swatch_id: str,
    family: str,
    shade: str,
    accent: str | None = None,
    placement: str | None = None,
    *,
    free: bool = False,
) -> HairSwatch:
    primary = "dark blue" if shade in ("midnight blue", "deep navy") else family
    words = _SHADE_WORDS.get(shade, shade)
    photo_words = words if free else _PHOTO_SHADE.get(shade, words)
    tags = [f"{primary} hair"]
    if words != primary:
        tags.append(f"{words} hair")
    if placement is None:
        illustration = f"The hair is {words} from roots to ends."
        if free and family in ("pink", "blue", "purple", "aqua", "green"):
            photo = f"Natural roots show where the strands have been dyed {words}."
        else:
            photo = f"The hair appears {photo_words} in the studio light."
    else:
        tag, art_template, photo_template = _ACCENT_WORDS[placement]
        tags.extend((_ACCENT_TAG[placement], tag.format(accent=accent)))
        illustration = art_template.format(base=words, accent=accent)
        photo = photo_template.format(base=photo_words, accent=accent)
        if free and placement != "split":
            photo += " The natural root color shows beneath the dye."
    return HairSwatch(swatch_id, family, shade, accent, placement, tuple(tags), illustration, photo)


FAITHFUL_SWATCHES = {
    code: tuple(
        _hair_entry(f"faithful.{code}.{slot}", family, shade)
        for slot, shade in enumerate((anchor, *_HAIR_VARIANTS[anchor]), 1)
    )
    for code, (family, anchor) in HAIR.items()
}
STYLIZED_SWATCHES = {
    code: tuple(_hair_entry(f"stylized.{code}.{slot}", *entry) for slot, entry in enumerate(row, 1))
    for code, row in _STYLIZED_ROWS.items()
}

# Per-family subshades and a complementary dye for optional two-tone designs.
# Choose the family first so editing its subshades cannot change its frequency.
_FREE_BANK = {
    "black": (("soft black", "ink black", "jet black"), "silver"),
    "brown": (("chestnut", "dark espresso", "walnut brown"), "honey blonde"),
    "blonde": (("pale flax", "champagne", "honey blonde", "platinum"), "dusty rose"),
    "red": (("copper", "deep crimson auburn", "ginger"), "pale gold"),
    "grey": (("ash grey", "pearl white", "silver"), "lilac"),
    "pink": (("dusty rose", "rose pink", "pastel pink"), "pearl blonde"),
    "blue": (("cobalt blue", "midnight blue", "sky blue"), "silver"),
    "aqua": (("turquoise", "clear aqua", "bright teal"), "violet"),
    "green": (("mint green", "jade green", "forest green"), "mint silver"),
    "purple": (("lavender", "deep violet", "orchid purple"), "rose pink"),
}

_FREE_SWATCHES = {
    family: {
        placement: tuple(
            _hair_entry(
                f"free.{family}.{index}.{placement or 'solid'}",
                family,
                shade,
                accent if placement else None,
                placement,
                free=True,
            )
            for index, shade in enumerate(shades, 1)
        )
        for placement in (None, "split", "inner", "streak", "tip")
    }
    for family, (shades, accent) in _FREE_BANK.items()
}

# Unknown FM hair uses the rendered subject's independently selected prior. In
# particular a men's dark/light brown remains that depth, even though both have
# the same painted family for contrast and QC.
_FALLBACK_ALIASES = {"blond": "blonde", "silver": "grey"}
_FALLBACK_SHADES = {
    "dark brown": ("brown", ("dark espresso", "deep chestnut", "dark walnut brown")),
    "light brown": ("brown", ("light walnut", "sandy brown", "light hazel brown")),
    "ginger": ("red", ("natural ginger", "copper ginger", "light copper ginger")),
}
_FALLBACK_SWATCHES = {
    key: tuple(
        _hair_entry(f"fallback.{key.replace(' ', '-')}.{i}", family, shade)
        for i, shade in enumerate(shades, 1)
    )
    for key, (family, shades) in (
        {family: (family, shades) for family, (shades, _) in _FREE_BANK.items()} | _FALLBACK_SHADES
    ).items()
}

_SWATCH_BY_ID = {
    entry.swatch_id: entry
    for bank in (
        *FAITHFUL_SWATCHES.values(),
        *STYLIZED_SWATCHES.values(),
        *_FALLBACK_SWATCHES.values(),
        *(row for designs in _FREE_SWATCHES.values() for row in designs.values()),
    )
    for entry in bank
}


def _require_revision(revision: int) -> None:
    if revision != PALETTE_REVISION:
        raise ValueError(f"Unknown hair palette revision {revision}")


def swatch_by_id(swatch_id: str, *, revision: int = PALETTE_REVISION) -> HairSwatch:
    """Resolve an assigned slot in its persisted revision without rerunning selection."""
    _require_revision(revision)
    return _SWATCH_BY_ID[swatch_id]


def sample_hair_swatch(
    mode: str,
    code: int | None,
    career_key: str,
    unique_id: int,
    version: int,
    *,
    fallback_colour: str,
    allow_accents: bool = True,
    revision: int = PALETTE_REVISION,
) -> HairSwatch:
    """Select an FM cycle slot, a grounded fallback, or an FM-independent free color."""
    # The legacy seed algorithm is owned by traits, which also uses this sampler.
    from kitshot.core.traits import derive_seed

    _require_revision(revision)
    if mode == "free":
        key = ("free hair", revision, career_key, unique_id, version)
        families = tuple(_FREE_SWATCHES)
        family = families[derive_seed(*key, "family") % len(families)]
        placement = None
        if allow_accents and derive_seed(*key, "accent") % 4 == 0:
            placements = ("split", "inner", "streak", "tip")
            placement = placements[derive_seed(*key, "placement") % len(placements)]
        shades = _FREE_SWATCHES[family][placement]
        return shades[derive_seed(*key, "shade") % len(shades)]
    if mode not in ("faithful", "stylized"):
        raise ValueError(f"Unknown hair palette mode {mode!r}")
    if type(code) is not int or code not in HAIR:
        key = _FALLBACK_ALIASES.get(fallback_colour, fallback_colour)
        shades = _FALLBACK_SWATCHES[key]
        seed = derive_seed("fallback hair", revision, mode, career_key, unique_id, version)
        return shades[seed % len(shades)]
    if mode == "faithful":
        seed = derive_seed("fm hair", career_key, unique_id, code)
        slots = FAITHFUL_SWATCHES[code]
    else:
        seed = derive_seed("stylized hair", revision, career_key, unique_id, code)
        slots = STYLIZED_SWATCHES[code]
    return _cycle(slots, seed, version)
