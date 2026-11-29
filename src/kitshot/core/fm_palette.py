"""Translate FM27's one-based head-hair codes to portrait colours.

The game lists 18 named swatches in simatchshared/configs/hair_colours.jsb.
The shade words describe their appearance under portrait lighting. In the supplied
newgen reference, Grey 2 (17) renders charcoal, very close to Black 2 (15).
"""

# Index zero is the game's unknown colour. The first value is the colour family
# used by the sheet and tagger; the second is the finer shade used by the prompt.
_HAIR = (
    None,
    ("blonde", "pale blonde"),  # Blonde 1
    ("brown", "light brown"),  # Light Brown 1
    ("brown", "chestnut brown"),  # Dark Brown 1
    ("red", "natural ginger"),  # Red 1
    ("black", "soft black"),  # Black 1
    ("grey", "ash grey"),  # Grey 1
    ("blonde", "golden blonde"),  # Blonde 2
    ("blonde", "dark ash blonde"),  # Blonde 3
    ("brown", "warm light brown"),  # Light Brown 2
    ("brown", "medium brown"),  # Light Brown 3
    ("brown", "dark brown"),  # Dark Brown 2
    ("brown", "deep brown"),  # Dark Brown 3
    ("red", "copper auburn"),  # Red 2
    ("red", "auburn"),  # Red 3
    ("black", "natural black"),  # Black 2
    ("black", "jet black"),  # Black 3
    ("black", "charcoal black"),  # Grey 2 in the observed 3D portrait
    ("grey", "dark slate grey"),  # Grey 3
)


def _hair(code: int | None) -> tuple[str, str] | None:
    if type(code) is int and 1 <= code < len(_HAIR):
        return _HAIR[code]
    return None


def fm_hair_family(code: int | None) -> str | None:
    """Return the broad rendered colour family when FM supplies a known code."""
    hair = _hair(code)
    return hair[0] if hair else None


def fm_hair_shade(code: int | None) -> str | None:
    """Return an English shade that can precede the word 'hair'."""
    hair = _hair(code)
    return hair[1] if hair else None
