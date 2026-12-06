"""Raw FM27 head-hair (1–18) and complexion (0–19) codebooks.

The game lists 18 named swatches in simatchshared/configs/hair_colours.jsb.
The shade words describe their appearance under portrait lighting. In the supplied
newgen reference, Grey 2 (17) renders charcoal, very close to Black 2 (15).
"""

# Each game index has a rendered family and a finer shade.
HAIR = {
    1: ("blonde", "pale blonde"),  # Blonde 1
    2: ("brown", "light brown"),  # Light Brown 1
    3: ("brown", "chestnut brown"),  # Dark Brown 1
    4: ("red", "natural ginger"),  # Red 1
    5: ("black", "soft black"),  # Black 1
    6: ("grey", "ash grey"),  # Grey 1
    7: ("blonde", "golden blonde"),  # Blonde 2
    8: ("blonde", "dark ash blonde"),  # Blonde 3
    9: ("brown", "warm light brown"),  # Light Brown 2
    10: ("brown", "medium brown"),  # Light Brown 3
    11: ("brown", "dark brown"),  # Dark Brown 2
    12: ("brown", "deep brown"),  # Dark Brown 3
    13: ("red", "copper auburn"),  # Red 2
    14: ("red", "auburn"),  # Red 3
    15: ("black", "natural black"),  # Black 2
    16: ("black", "jet black"),  # Black 3
    17: ("black", "charcoal black"),  # Grey 2 in the observed 3D portrait
    18: ("grey", "dark slate grey"),  # Grey 3
}

# The game orders skin from light to dark. Use distinct prompt words even at the
# light end, where the legacy anime sheet sometimes intentionally has no skin tag.
# Each row supplies compatible women's/men's legacy keys, plus the portrait words.
SKIN = (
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


def _hair(code: int | None) -> tuple[str, str] | None:
    return HAIR.get(code) if type(code) is int else None


def fm_hair_family(code: int | None) -> str | None:
    """Return the broad rendered colour family when FM supplies a known code."""
    hair = _hair(code)
    return hair[0] if hair else None


def fm_hair_shade(code: int | None) -> str | None:
    """Return an English shade that can precede the word 'hair'."""
    hair = _hair(code)
    return hair[1] if hair else None


def fm_skin_code(code: int | None) -> int | None:
    """Accept only exact integer skin steps. Zero is FM's lightest valid tone."""
    return code if type(code) is int and 0 <= code < len(SKIN) else None
