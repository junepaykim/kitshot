"""Pure, seeded Classic Gunzo match-photo composition for Z-Image-Turbo."""

from dataclasses import replace

from kitshot.core.kit_values import Kit
from kitshot.core.shoot import LOOKS, KitLook
from kitshot.core.traits import derive_seed

MATCH_MOMENTS = (
    "sprinting across the pitch",
    "chasing the play",
    "turning to follow the play",
    "watching play intently",
    "shouting instructions during play",
    "catching breath during a pause in play",
    "smiling naturally during the match",
)

STADIUM_LIGHTING_SCENES = (
    "night stadium floodlights with softly blurred distant stands",
    "natural daylight with a distant crowd blurred into indistinct colours",
    "warm evening light with softly blurred stadium seating",
    "natural outdoor light with a softly blurred green pitch backdrop",
)

MATCH_FRAMING = (
    "centered head and upper shoulders, face clearly visible, arms and hands below the face"
)
MATCH_OPTICS = (
    "a 200–300mm telephoto lens, shallow depth of field, sharp focus on the eyes, "
    "and an out-of-focus background"
)
WHITE_STUDIO_BACKDROP = "A clean, seamless pure-white studio backdrop filling the entire frame"


def select_match_moment(base_seed: int, image_version: int) -> str:
    """Choose a candid action independently of the stadium scene."""
    return MATCH_MOMENTS[
        derive_seed("zimage match moment", base_seed, image_version) % len(MATCH_MOMENTS)
    ]


def select_stadium_lighting(base_seed: int, image_version: int) -> str:
    """Choose a blurred stadium scene independently of the match action."""
    return STADIUM_LIGHTING_SCENES[
        derive_seed("zimage stadium lighting", base_seed, image_version)
        % len(STADIUM_LIGHTING_SCENES)
    ]


def match_kit_look(wear: Kit | KitLook) -> Kit | KitLook:
    """Keep match shirts and convert warm-up jackets to long-sleeved match shirts."""
    if isinstance(wear, KitLook) and LOOKS[wear.look].jacket:
        return replace(wear, look="long sleeves")
    return wear
