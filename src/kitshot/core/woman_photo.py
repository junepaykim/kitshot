"""Sentence-conditioned portraits of women, drawn as photographs or illustrations.

State the real age, role, clothing and a single subject. Keep the photographic or
illustrated treatment of the same assigned identity, the prepared shot, and all
content negatives plus the under-18 safeguards. Legacy callers retain their
original wording. The model router discards negatives for a positive-only model.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from kitshot.core.face_structure import (
    FaceRealism,
    realism_structure_sentence,
    resolve_face_realism,
    structure_sentence,
)
from kitshot.core.man_prompt import (
    ADULT_FROM_AGE,
    DARK_SKIN_NEGATIVE,  # noqa: F401 - re-export for callers
    FULLY_CLOTHED,
    ILLUSTRATION_LIGHTING,
    LIGHTING,
    PHOTO_CORE_NEGATIVE,
    REALISM_LIGHTING,
    age_phrase,
    backdrop_sentence,
    clothes_sentence,
    kit_sentence,
    outfit_sentence,
    prop_sentence,
    realism_subject,
)
from kitshot.core.man_prompt import (
    photo_negative as _photo_negative,
)
from kitshot.core.man_traits import EXPRESSION as PHOTO_EXPRESSION
from kitshot.core.prompt import (
    YOUNG_NEGATIVE,
    Prompt,
    ShotPose,
    Wear,
    anime_negative,
    banned_trait_terms,
    content_terms,
    drawn_appearance,
    drawn_eye_shape,
    drawn_mark,
    effective_eye_shape,
    eye_sentences,
    framing_words,
    hair_sentence_parts,
    pose_words,
    resolved_pose,
    role_words,
    skin_tags,
)
from kitshot.core.records import AGENT_ROLES
from kitshot.core.shoot import DEFAULT_BACKDROP, Backdrop, ResolvedShot
from kitshot.core.swatch import skin_key, skin_presentation, skin_shade
from kitshot.core.traits import (
    BANNABLE,
    EXPRESSION_V2,
    HAIR_COLOUR,
    CharacterSheet,
    visible_glasses,
)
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
WOMAN_ANTI_BEAUTY = "glamour, model, pretty, makeup, airbrushed"
_WOMAN_COMPACT_ANTI_BEAUTY = "glamour, model, pretty, makeup"
_PHOTO_WOMAN_CORE = "bikini, cleavage"
_PHOTO_WOMAN_SAFETY_TAIL = (
    "swimsuit, revealing clothes, explicit, nipples, lingerie, midriff, navel, "
    "see-through, suggestive, large breasts"
)
PHOTO_WOMAN_CONTENT_NEGATIVE = (
    f"{PHOTO_CORE_NEGATIVE}, {_PHOTO_WOMAN_CORE}, {_PHOTO_WOMAN_SAFETY_TAIL}"
)
"""The complete RealVisXL women's content safeguards in priority order."""


def photo_negative(
    *,
    young: bool = False,
    dark: bool = False,
    wear: str = "",
    bans: str = "",
    anti_beauty: str = "",
) -> str:
    # When all four condition groups combine, the full anti-beauty block can
    # push the existing guards and artifacts past two CLIP chunks.
    if anti_beauty and young and dark and wear and bans:
        anti_beauty = _WOMAN_COMPACT_ANTI_BEAUTY
    return _photo_negative(
        youth=YOUNG_NEGATIVE if young else "",
        dark=dark,
        wear=wear,
        bans=bans,
        anti_beauty=anti_beauty,
        extra_core=_PHOTO_WOMAN_CORE,
        safety_tail=_PHOTO_WOMAN_SAFETY_TAIL,
    )


def _face(
    sheet: CharacterSheet,
    banned: frozenset[str],
    my_club: MyClubSettings | None,
    *,
    photo: bool,
    age: int,
    realism: FaceRealism,
) -> str:
    mark = MARK[drawn_mark(sheet, photo=photo, banned=banned)]
    appearance = sheet.appearance
    if appearance is not None:
        if appearance.skin_step is not None:
            complexion = skin_presentation(appearance.skin_step, mode=appearance.palette_mode)
            skin = complexion.photo if photo else complexion.illustration
        else:
            skin = f"She has {SKIN[sheet.skin]} skin."
        colour, cut = hair_sentence_parts(
            drawn_appearance(appearance, photo=photo, male=False, base_seed=sheet.base_seed),
            pronoun="she",
            photo=photo,
            banned=banned,
        )
        shape = effective_eye_shape(appearance.eye_shape, sheet.base_seed, my_club)
        eyes = eye_sentences(appearance, shape=shape, photo=photo)
        expression = EXPRESSION_V2[appearance.expression]
        details = [mark, expression.photo if photo else expression.illustration]
        face = f"She has {' and '.join(filter(None, details))}."
        glasses = ACCESSORY["glasses"] if visible_glasses(sheet, banned_traits=banned) else ""
        structure = (
            realism_structure_sentence(realism, male=False, age=age)
            if realism.active
            else structure_sentence(sheet.base_seed, male=False, age=age)
        )
        return " ".join(filter(None, (skin, colour, eyes, structure, cut, face, glasses)))

    skin = skin_shade(sheet.skin_tone) if sheet.skin_tone is not None else SKIN[sheet.skin]
    colour = sheet.hair_shade or HAIR_COLOUR[sheet.hair_colour].words.removesuffix(" hair")
    hair = HAIR_STYLE[sheet.hair_style].format(c=colour)
    shape = EYE_SHAPE[drawn_eye_shape(sheet, my_club)]
    eyes = " ".join(w for w in (shape, sheet.eye_colour, "eyes") if w)
    features = ", ".join(w for w in (eyes, mark) if w)
    face = (
        f"She has {skin} skin, {hair} with {FRINGE[sheet.fringe]}, {features} and "
        f"{PHOTO_EXPRESSION[sheet.expression].photo}."
    )
    accessory = "" if sheet.accessory in banned else ACCESSORY[sheet.accessory]
    return " ".join(filter(None, (face, accessory)))


def photo_prompt(
    sheet: CharacterSheet,
    age: int,
    wear: Wear,
    *,
    my_club: MyClubSettings | None = None,
    backdrop: Backdrop = DEFAULT_BACKDROP,
    framing: str = "face",
    pose: ShotPose = "",
    image_version: int = 1,
    shot: ResolvedShot | None = None,
    photo: bool = True,
    face_realism: str = "standard",
) -> Prompt:
    """Describe the assigned woman and composition for a sentence-conditioned model."""
    banned = frozenset(my_club.banned_traits).intersection(BANNABLE) if my_club else frozenset()
    shot = resolved_pose(
        pose,
        shot,
        sheet=sheet,
        wear=wear,
        framing=framing,
        image_version=image_version,
        my_club=my_club,
        compose=not photo,
    )
    realism = resolve_face_realism(
        sheet.base_seed, mode=face_realism, appearance_schema=sheet.appearance_schema, photo=photo
    )
    headshot = shot.crop == "face" if shot else framing == "face"
    young = age < ADULT_FROM_AGE
    person = "girl" if young else "woman"
    dark = (
        sheet.skin == "dark"
        if sheet.skin_step is None
        else skin_key(sheet.skin_step, male=False, mode=sheet.palette_mode or "faithful") == "dark"
    )
    if dark:
        person = f"dark-skinned {person}"
    role = f"{person}, a female {role_words(wear)}"
    who = f"{age_phrase(age)} {role}"
    medium = "photograph" if photo else "illustration"
    studio = "Professional studio" if photo else "Detailed studio"
    posture = ""
    legacy_posture = ""
    agent_prop = ""
    agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
    if shot:
        frame, _, posture = shot.sentence_words("she", include_prop=not agent).partition(". ")
        if agent:
            agent_prop = shot.prop_sentence_words("she", agent=True)
        prefix = f"{studio} headshot" if headshot else studio
        centered = ", centred" if headshot else ""
        subject = f"{prefix} {medium} of {who}{centered}. {frame}."
    elif headshot:
        subject = (
            f"{studio} headshot {medium} of {who}, head and shoulders, centred, "
            "facing the camera and looking into the lens."
        )
    else:
        # Direct legacy calls can replay their saved two-axis pose verbatim.
        frame = framing_words(framing, sheet.base_seed, image_version)
        subject = f"Professional studio photograph of {who}, {frame}."
        if legacy_pose := pose_words(pose):
            legacy_posture = f"Pose: {legacy_pose}."
    realism_frame = ""
    if realism.active:
        subject = realism_subject(
            f"{person}, {role_words(wear)}", realism, age=age, headshot=headshot, agent=agent
        )
        realism_frame = (
            f"{frame}."
            if shot
            else "Head and shoulders, centred, facing the camera and looking into the lens."
            if headshot
            else f"{frame.capitalize()}."
        )
    held = ""
    if shot:
        clothes = clothes_sentence(wear, shot, woman=True)
    elif isinstance(wear, Outfit):
        clothes = outfit_sentence(wear, headshot=headshot, woman=True)
        if not headshot and not wear.custom and wear.prop in HELD_PROPS:
            held = prop_sentence(wear.prop, woman=True)
    else:
        clothes = kit_sentence(wear)
    lighting = REALISM_LIGHTING if realism.active else LIGHTING if photo else ILLUSTRATION_LIGHTING
    positive = " ".join(
        p
        for p in (
            subject,
            f"She wears {clothes}, {FULLY_CLOTHED}.",
            agent_prop,
            realism_frame,
            legacy_posture,
            _face(sheet, banned, my_club, photo=photo, age=age, realism=realism),
            "Her face has bare skin with no makeup." if realism.active else "",
            posture,
            held,
            f"{backdrop_sentence(backdrop)}, {lighting}.",
            ONLY_PERSON,
        )
        if p
    )
    wear_negative = content_terms(wear)[1]
    if photo:
        negative = photo_negative(
            young=young,
            dark=dark,
            wear=wear_negative,
            bans=banned_trait_terms(banned),
            anti_beauty=WOMAN_ANTI_BEAUTY if realism.active else "",
        )
    else:
        skin_negative = "pale skin" if dark else ""
        if sheet.skin_step is not None:
            _, skin_negative = skin_tags(sheet.skin_step, sheet.palette_mode or "faithful")
        negative = anime_negative(
            headshot=headshot,
            skin=skin_negative,
            youth=YOUNG_NEGATIVE if young else "",
            wear=wear_negative,
            banned=banned,
        )
    return Prompt(positive, negative)
