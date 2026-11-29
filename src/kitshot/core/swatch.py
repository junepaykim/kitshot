"""Keep the drawn colours near an FM swatch, with repeatable variation per character sheet."""

from __future__ import annotations

from random import Random

from kitshot.core.fm_palette import fm_hair_family, fm_hair_shade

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

# The game orders skin from light to dark. Use distinct prompt words even at the
# light end, where the legacy anime sheet sometimes intentionally has no skin tag.
# Each row supplies compatible women's/men's legacy keys, plus the portrait words.
_SKIN = (
    ("fair", "pale", "very fair ivory"),
    ("fair", "fair", "fair beige"),
    ("fair", "fair", "fair neutral beige"),
    ("fair", "fair", "fair peach"),
    ("light", "light", "light peach beige"),
    ("light", "light", "light beige"),
    ("light", "light", "warm beige"),
    ("tan", "olive", "warm light tan"),
    ("tan", "olive", "light golden tan"),
    ("tan", "olive", "warm tan"),
    ("tan", "light brown", "golden tan"),
    ("tan", "light brown", "light warm brown"),
    ("dark", "brown", "medium warm brown"),
    ("dark", "brown", "warm brown"),
    ("dark", "brown", "rich warm brown"),
    ("dark", "dark brown", "medium-dark brown"),
    ("dark", "dark brown", "dark brown"),
    ("dark", "dark brown", "deep brown"),
    ("dark", "deep", "deep dark brown"),
    ("dark", "deep", "very deep brown"),
)


def hair_swatch(code: int | None, seed: int, version: int) -> tuple[str | None, str | None]:
    """Use a player's own order of nearby shades across successive new faces."""
    family = fm_hair_family(code)
    shade = fm_hair_shade(code)
    if shade is None:
        return None, None
    choices = [shade, *_HAIR_VARIANTS[shade]]
    Random(seed).shuffle(choices)
    return family, choices[(version - 1) % len(choices)]


def skin_swatch(tone: int | None, seed: int) -> int | None:
    if type(tone) is not int or not 0 <= tone < len(_SKIN):
        return None
    # Three quarters stay on the original tone; others move one step either way.
    offset = (-1, 1, 0, 0, 0, 0, 0, 0)[seed % 8]
    return max(0, min(len(_SKIN) - 1, tone + offset))


def skin_key(tone: int, *, male: bool) -> str:
    return _SKIN[tone][1 if male else 0]


def skin_shade(tone: int) -> str:
    return _SKIN[tone][2]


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
