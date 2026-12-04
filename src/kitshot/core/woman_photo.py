"""Photo prompts for a woman, in sentences (RealVisXL, Z-Image-Turbo; user, 2026-12-01).

The men's photo template (man_prompt.photo_prompt) with her character sheet: a studio
photograph of "a 22-year-old woman, a female football player", her look in a sentence, her
clothes "fully clothed", the backdrop and "She is the only person in the picture". Her real
age in years replaces the anime age wordings, which looked too young on the photo models;
the wording still marks her age band, so she is re-drawn when it changes, as a man is. Under
18 she is "a 16-year-old girl" and, on RealVisXL, the negative adds prompt.YOUNG_NEGATIVE.

RealVisXL's negative keeps every term of the women's content negative with the men's photo
negative, the staff wardrobe's kit terms, my club's banned traits and the dark-skin terms.
Z-Image-Turbo reads no negative (core/style.py drops it): the positive states the clothing,
and the check is the gate. My club's banned traits and round eyes apply as on the anime
prompt. Height and build are left out, as in the men's photo prompt.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from kitshot.core.kit_values import Kit
from kitshot.core.man_prompt import (
    ADULT_FROM_AGE,
    FULLY_CLOTHED,
    KEEPER_WORDS,
    LIGHTING,
    PHOTO_COMPOSITION_NEGATIVE,
    PHOTO_CONTENT_NEGATIVE,
    PHOTO_STYLE_NEGATIVE,
    PLAYER_WORDS,
    ROLE_WORDS,
    age_phrase,
    backdrop_sentence,
    extra_sentence,
    kit_sentence,
    outfit_sentence,
    prop_sentence,
)
from kitshot.core.man_traits import EXPRESSION as PHOTO_EXPRESSION
from kitshot.core.prompt import (
    CONTENT_NEGATIVE,
    YOUNG_NEGATIVE,
    Prompt,
    Wear,
    content_terms,
    drawn_eye_shape,
    framing_words,
    pose_words,
)
from kitshot.core.shoot import DEFAULT_BACKDROP, Backdrop, Pose
from kitshot.core.swatch import skin_key, skin_shade
from kitshot.core.traits import BANNABLE, HAIR_COLOUR, CharacterSheet
from kitshot.core.wardrobe import HELD_PROPS, Outfit

if TYPE_CHECKING:
    from kitshot.core.settings_values import MyClubSettings

HAIR_STYLE = {
    "long": "long straight {c} hair",
    "ponytail": "{c} hair tied back in a ponytail",
    "twintails": "{c} hair in two pigtails",
    "bob": "{c} hair in a bob cut",
    "short": "short {c} hair",
    "braid": "{c} hair in a single braid",
}
"""traits.HAIR_STYLE in words; `{c}` is the hair colour."""
FRINGE = {"blunt": "blunt bangs", "parted": "parted bangs", "swept": "side-swept bangs"}
EYE_SHAPE = {"gentle": "droopy", "sharp": "upturned", "round": ""}
"""traits.EYE_SHAPE in plain words: the photo models print "tareme" as lettering."""
SKIN = {"fair": "fair", "light": "light", "tan": "tanned", "dark": "dark"}
"""traits.SKIN for a sheet without FM27's skin tone."""
ACCESSORY = {
    "none": "",
    "hairband": "She wears a hairband.",
    "ribbon": "She wears a hair ribbon.",
    "clip": "She wears a hair clip.",
    "glasses": "She wears glasses.",
}
MARK = {"none": "", "freckles": "light freckles", "mole": "a small mole under one eye"}
ONLY_PERSON = "She is the only person in the picture."
DARK_SKIN_NEGATIVE = "pale skin, fair skin"


def _terms(*groups: str) -> str:
    """The groups' comma-separated terms, each once, in order."""
    seen: list[str] = []
    for group in groups:
        for term in group.split(", "):
            if term and term not in seen:
                seen.append(term)
    return ", ".join(seen)


PHOTO_WOMAN_CONTENT_NEGATIVE = _terms(PHOTO_CONTENT_NEGATIVE, CONTENT_NEGATIVE)
"""The men's photo content negative with every term of the women's (prompt.py)."""


def _role(wear: Wear) -> str:
    """ "female football player", "female football goalkeeper", "female club doctor"..."""
    if isinstance(wear, Outfit):
        words = ROLE_WORDS[wear.role]
    else:
        kit = wear if isinstance(wear, Kit) else wear.kit
        words = KEEPER_WORDS if kit.goalkeeper else PLAYER_WORDS
    return "female " + words.removeprefix("male ")


def photo_prompt(
    sheet: CharacterSheet,
    age: int,
    wear: Wear,
    *,
    my_club: MyClubSettings | None = None,
    backdrop: Backdrop = DEFAULT_BACKDROP,
    framing: str = "face",
    pose: str | Pose = "",
    image_version: int = 1,
    extra: str = "",
) -> Prompt:
    """The photo prompt for a picture of a woman at `age` (real age in years). Pass `my_club`
    only for someone at my club. The negative is RealVisXL's."""
    banned = frozenset(my_club.banned_traits) & BANNABLE.keys() if my_club else frozenset()
    young = age < ADULT_FROM_AGE
    person = "girl" if young else "woman"
    skin_negative = ""
    if sheet.skin_tone is not None:
        skin = skin_shade(sheet.skin_tone)
        dark = skin_key(sheet.skin_tone, male=False) == "dark"
    else:
        skin = SKIN[sheet.skin]
        dark = sheet.skin == "dark"
    if dark:
        person = f"dark-skinned {person}"
        skin_negative = DARK_SKIN_NEGATIVE
    colour = sheet.hair_shade or HAIR_COLOUR[sheet.hair_colour].words.removesuffix(" hair")
    hair = HAIR_STYLE[sheet.hair_style].format(c=colour)
    shape = EYE_SHAPE[drawn_eye_shape(sheet, my_club)]
    eyes = " ".join(w for w in (shape, sheet.eye_colour, "eyes") if w)
    mark = "" if sheet.mark in banned else MARK[sheet.mark]
    features = ", ".join(w for w in (eyes, mark) if w)
    face = (
        f"She has {skin} skin, {hair} with {FRINGE[sheet.fringe]}, {features} and "
        f"{PHOTO_EXPRESSION[sheet.expression].photo}."
    )
    who = f"{age_phrase(age)} {person}, a {_role(wear)}"
    if framing == "face":
        subject = (
            f"Professional studio headshot photograph of {who}, head and shoulders, centred, "
            "facing the camera and looking into the lens."
        )
    else:
        shot = framing_words(framing, sheet.base_seed, image_version)
        subject = f"Professional studio photograph of {who}, {shot}."
        posture = pose_words(pose)
        if posture:
            subject += f" Pose: {posture}."
    if isinstance(wear, Outfit):
        clothes = outfit_sentence(wear, headshot=framing == "face", woman=True)
        held = prop_sentence(wear.prop, woman=True) if wear.prop in HELD_PROPS else ""
    else:
        clothes, held = kit_sentence(wear), ""
    positive = " ".join(
        p
        for p in (
            subject,
            face,
            "" if sheet.accessory in banned else ACCESSORY[sheet.accessory],
            f"She wears {clothes}, {FULLY_CLOTHED}.",
            held if framing == "varied" else "",
            extra_sentence(extra),
            f"{backdrop_sentence(backdrop)}, {LIGHTING}.",
            ONLY_PERSON,
        )
        if p
    )
    negative = _terms(
        PHOTO_WOMAN_CONTENT_NEGATIVE,
        YOUNG_NEGATIVE if young else "",
        ", ".join(BANNABLE[t].words for t in sorted(banned)),
        content_terms(wear)[1],
        skin_negative,
        PHOTO_COMPOSITION_NEGATIVE,
        PHOTO_STYLE_NEGATIVE,
    )
    return Prompt(positive, negative)
