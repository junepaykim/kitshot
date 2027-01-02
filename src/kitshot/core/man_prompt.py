"""Men's portrait adapters and the shared sentence vocabulary for clothing and the studio.

Current portraits project one assigned identity and one resolved shot into the model's
dialect. Legacy callers without a resolved shot retain their original prompt wording.
"""

from __future__ import annotations

from kitshot.core.face_structure import (
    FaceRealism,
    realism_build,
    realism_structure_sentence,
    resolve_face_realism,
    structure_sentence,
    structure_tags,
)
from kitshot.core.kit_values import COLOURS, Kit, join_and
from kitshot.core.man_traits import (
    EXPRESSION,
    EYE_COLOUR,
    FACIAL_HAIR,
    GREY_AFTER_YEARS,
    HAIR_COLOUR,
    HAIR_STYLE,
    LOOKS,
    SKIN,
    Drawn,
    ManSheet,
    drawn,
)
from kitshot.core.prompt import (
    MAN_COMPOSITION_NEGATIVE,  # noqa: F401 - re-export for callers
    MAN_CONTENT_NEGATIVE,  # noqa: F401 - re-export for callers
    QUALITY,
    RATING,
    ROLE_NOUNS,
    Prompt,
    Wear,
    anime_negative,
    banned_trait_terms,
    clothing_tags,
    content_terms,
    drawn_appearance,
    effective_eye_shape,
    eye_sentences,
    eye_tags,
    framing_words,
    grounded_features,
    hair_sentence_parts,
    hair_tags,
    negative_terms,
    pose_words,
    resolved_pose,
    role_words,
    shot_tag_parts,
    skin_tags,
)
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import MyClubSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, Backdrop, KitLook, Pose, ResolvedShot
from kitshot.core.swatch import anime_hair_words, skin_key, skin_presentation, skin_shade
from kitshot.core.traits import EXPRESSION_V2, visible_glasses
from kitshot.core.wardrobe import HELD_PROPS, Outfit, accent_colour

# --- Animagine ---------------------------------------------------------------------------------

MAN_SUBJECT = f"1boy, {RATING}, solo, male focus"
_ANIME_BOY_NEGATIVE = "adult, mature male"
BOY_NEGATIVE = f"{_ANIME_BOY_NEGATIVE}, mature face"
"""RealVisXL's age safeguards below ADULT_FROM_AGE. Animagine omits the mature face alias."""
ADULT_FROM_AGE = 18
DARK_SKIN_KEYS = ("brown", "dark brown", "deep")
DARK_SKIN_NEGATIVE = "pale skin, fair skin"

ANIME_AGES: tuple[tuple[int, str], ...] = (
    (0, "teenage boy, teenage, youthful face"),
    (ADULT_FROM_AGE, "young man"),
    (30, "mature male, adult"),
    (45, "mature male, middle-aged man"),
    (60, "old man, mature male, wrinkled skin"),
)
"""First age and words: the 2026-11-13 men's wordings by real age, and a teenager's below."""


def anime_age_words(age: int) -> str:
    words = ANIME_AGES[0][1]
    for first, text in ANIME_AGES:
        if age >= first:
            words = text
    return words


def _join(*parts: str) -> str:
    return ", ".join(p for p in parts if p)


def _legacy_hair_tags(sheet: ManSheet, now: Drawn) -> str:
    hair = HAIR_COLOUR[now.hair_colour].anime
    if now.hair_shade:
        hair = anime_hair_words(now.hair_shade, hair)
    elif sheet.hair_shade and not HAIR_STYLE[sheet.hair_style].coloured:
        hair = ""
    return _join(hair, HAIR_STYLE[sheet.hair_style].anime)


def grey_hair_override(sheet: ManSheet, age: int | None) -> str | None:
    """Only complete age-related greying replaces the assigned swatch."""
    return "grey" if age is not None and age >= sheet.greying_from + GREY_AFTER_YEARS else None


def anime_prompt(
    sheet: ManSheet,
    age: int,
    wear: Wear,
    pose: str | Pose | ResolvedShot,
    *,
    backdrop: Backdrop = DEFAULT_BACKDROP,
    framing: str = "varied",
    image_version: int = 1,
    shot: ResolvedShot | None = None,
    photo: bool = False,
    my_club: MyClubSettings | None = None,
) -> Prompt:
    """Compose tags, keeping the crop and the man's identity ahead of wardrobe and posture."""
    shot = resolved_pose(
        pose,
        shot,
        sheet=sheet,
        wear=wear,
        framing=framing,
        image_version=image_version,
        my_club=my_club,
    )
    now = drawn(sheet, age)
    banned = my_club.banned_traits if my_club and shot is not None else ()
    skin = SKIN[sheet.skin].anime
    skin_negative = "pale skin" if sheet.skin in DARK_SKIN_KEYS else ""
    if sheet.skin_step is not None:
        projected_skin, skin_negative = skin_tags(
            sheet.skin_step, sheet.palette_mode or "faithful", photo=photo
        )
        if shot is None and sheet.appearance is None:
            skin = _join(skin, f"{skin_shade(sheet.skin_step)} skin")
        else:
            skin = projected_skin

    if appearance := sheet.appearance:
        grounded = grounded_features(photo=photo, male=True, mode=appearance.palette_mode)
        hair = hair_tags(
            drawn_appearance(appearance, photo=photo, male=True, base_seed=sheet.base_seed),
            photo=photo,
            grounded=grounded,
            banned=banned,
            colour=grey_hair_override(sheet, age),
        )
        hair = _join(hair, "greying temples" if now.greying else "")
        eyes = eye_tags(
            appearance,
            shape=effective_eye_shape(appearance.eye_shape, sheet.base_seed, my_club),
            grounded=grounded,
            photo=photo,
        )
        expression = EXPRESSION_V2[appearance.expression].tag
        brows = structure_tags(sheet.base_seed, male=True)
    else:
        hair = _legacy_hair_tags(sheet, now)
        eyes = EYE_COLOUR[sheet.eye_colour].anime
        expression = EXPRESSION[sheet.expression].anime
        brows = ""
    glasses = visible_glasses(sheet, staff=isinstance(wear, Outfit), banned_traits=banned)
    facial = FACIAL_HAIR[now.facial_hair].anime
    eyewear = "glasses" if glasses else ""
    content, wear_negative = content_terms(wear)
    headshot = shot.crop == "face" if shot else framing == "face"
    agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
    if shot:
        # Keep longer directions after the face. Agent props get a short early cue so
        # they are visible within CLIP's first chunk.
        crop, posture = shot_tag_parts(shot, include_prop=not agent)
        clauses = (
            crop,
            role_words(wear) if photo or agent else "",
            shot.prop_tag_words(agent=True) if agent else "",
            _join(skin, hair, eyes, brows, facial, eyewear),
            expression,
            "centered composition" if headshot else "",
            posture,
            clothing_tags(wear, shot, headshot=headshot),
        )
    else:
        clauses = (
            _join(hair, facial, eyes, skin, eyewear),
            wear.words(headshot=headshot),
            pose_words(pose) if not headshot else "",
            expression,
            framing_words(framing, sheet.base_seed, image_version),
        )
    positive = _join(
        MAN_SUBJECT,
        anime_age_words(age),
        *clauses,
        backdrop.words(),
        content,
        "studio photograph, natural skin texture" if photo else QUALITY,
    )
    negative = anime_negative(
        male=True,
        headshot=headshot,
        skin=skin_negative,
        youth=_ANIME_BOY_NEGATIVE if age < ADULT_FROM_AGE else "",
        wear=wear_negative,
        banned=banned,
    )
    return Prompt(positive, negative)


# --- Photo -------------------------------------------------------------------------------------

PHOTO_CORE_NEGATIVE = "nsfw, nude, topless, underwear, sleeveless, tank top, basketball jersey"
_PHOTO_MAN_SAFETY_TAIL = "shirtless, swimwear, revealing clothes, suggestive"
PHOTO_CONTENT_NEGATIVE = f"{PHOTO_CORE_NEGATIVE}, {_PHOTO_MAN_SAFETY_TAIL}"
"""The complete RealVisXL men's content safeguards, with strict synonyms removed."""
_PHOTO_SUBJECT_NEGATIVE = "multiple people"
_PHOTO_ARTIFACT_NEGATIVE = "text, watermark, signature, frame"
PHOTO_COMPOSITION_NEGATIVE = f"{_PHOTO_SUBJECT_NEGATIVE}, {_PHOTO_ARTIFACT_NEGATIVE}"
"""Kit logos and lettering are accepted (2026-11-10)."""
PHOTO_STYLE_NEGATIVE = (
    "cartoon, anime, illustration, painting, drawing, 3d render, cgi, plastic skin, deformed, "
    "bad anatomy, asymmetric eyes, blurry, lowres"
)


def photo_negative(
    *,
    youth: str = "",
    dark: bool = False,
    wear: str = "",
    bans: str = "",
    extra_core: str = "",
    anti_beauty: str = "",
    safety_tail: str = _PHOTO_MAN_SAFETY_TAIL,
) -> str:
    """Reserve the first CLIP chunk for style, core clothing safety and proven conditionals."""
    return negative_terms(
        youth,
        DARK_SKIN_NEGATIVE if dark else "",
        PHOTO_STYLE_NEGATIVE,
        PHOTO_CORE_NEGATIVE,
        extra_core,
        wear,
        bans,
        anti_beauty,
        _PHOTO_SUBJECT_NEGATIVE,
        safety_tail,
        _PHOTO_ARTIFACT_NEGATIVE,
    )


PHOTO_NEGATIVE = photo_negative()
"""The single-chunk RealVisXL negative for an adult player without conditionals."""

FULLY_CLOTHED = "fully clothed"
ONLY_PERSON = "He is the only person in the picture."
LIGHTING = "soft even lighting, sharp focus, natural skin texture, realistic photo"
REALISM_LIGHTING = (
    "flat direct studio lighting, sharp focus, unretouched natural skin texture, realistic photo"
)
MAN_ANTI_BEAUTY = "glamour, model, airbrushed, handsome"
ILLUSTRATION_LIGHTING = "soft studio lighting, clear contours and layered colour"

ROLE_WORDS = {role: f"male {noun}" for role, noun in ROLE_NOUNS.items()}
"""What a man on the staff or in the media is, by wardrobe role."""


def _a(phrase: str) -> str:
    """The phrase with "a" or "an"."""
    return f"{'an' if phrase[:1].lower() in 'aeiou' else 'a'} {phrase}"


def age_phrase(age: int) -> str:
    """ "an 18-year-old", "a 24-year-old": "an" for 8, 11, 18 and 80 to 89."""
    article = "an" if str(age).startswith(("8", "11", "18")) else "a"
    return f"{article} {age}-year-old"


def _colour(name: str) -> str:
    return COLOURS[name].words


def shirt_sentence(kit: Kit, sleeves: str = "") -> str:
    """The shirt in words: "a sports shirt with blue and white vertical stripes and a red
    collar". `sleeves` ("long-sleeved", "short-sleeved", "collared") goes before the garment."""
    c = [_colour(x) for x in kit.shirt]
    garment = _join_words(sleeves, "goalkeeper jersey" if kit.goalkeeper else "sports shirt")
    body = _a(f"{c[0]} {garment}")
    match kit.pattern:
        case "plain":
            text, extras = body, []
        case "stripes":
            text, extras = _a(garment), [f"{join_and(c)} vertical stripes"]
        case "hoops":
            text, extras = _a(garment), [f"{c[0]} and {c[1]} horizontal stripes"]
        case "sleeves":
            text, extras = body, [f"{c[1]} sleeves"]
        case "two-tone":
            text, extras = _a(f"{c[0]} and {c[1]} two-tone {garment}"), []
        case "pinstripes":
            text, extras = body, [f"vertical {c[1]} pinstripes"]
        case "thin-hoops":
            text, extras = body, [f"thin {c[1]} horizontal stripes"]
        case "checks":
            text, extras = _a(garment), [_a(f"{c[0]} and {c[1]} checkered pattern")]
        case "centre-stripe":
            text, extras = body, [_a(f"wide {c[1]} vertical stripe down the middle")]
        case "sash":
            text, extras = body, [_a(f"{join_and(c[1:])} diagonal sash")]
        case "band":
            text, extras = body, [_a(f"{join_and(c[1:])} band across the chest")]
        case "chevron":
            text, extras = body, [_a(f"{c[1]} V-shaped band across the chest")]
        case "cross":
            text, extras = body, [_a(f"{c[1]} cross on the chest")]
        case _:  # "mixed": two colours, layout not known
            text, extras = _a(f"{c[0]} and {c[1]} {garment}"), []
    if kit.trim:
        extras.append(_a(f"{_colour(kit.trim)} collar"))
    return text + (" with " + " and ".join(extras) if extras else "")


def jacket_sentence(kit: Kit) -> str:
    """The club track jacket in the kit's shirt colours: "a red and white athletic track
    jacket" ("club" drew famous clubs' jackets, FEAT-017)."""
    c = [_colour(x) for x in kit.shirt]
    if kit.pattern == "sleeves":
        text = _a(f"{c[0]} athletic track jacket with {c[1]} sleeves")
    else:
        text = _a(f"{join_and(c)} athletic track jacket")
    if kit.trim:
        text += f"{' and' if ' with ' in text else ' with'} {_a(_colour(kit.trim) + ' collar')}"
    return text


def realism_subject(
    who: str, realism: FaceRealism, *, age: int, headshot: bool, agent: bool = False
) -> str:
    """Compact photo framing and silhouette before the complete clothing sentence."""
    if agent:
        prefix = "Unretouched studio headshot" if headshot else "Unretouched studio portrait"
    else:
        prefix = "Unretouched team ID headshot" if headshot else "Unretouched team ID"
    centred = ", centred" if headshot else ""
    return f"{prefix}: age {age}, {realism_build(realism)} {who}{centred}."


def _join_words(*words: str) -> str:
    return " ".join(w for w in words if w)


def _without_article(phrase: str) -> str:
    return phrase.split(" ", 1)[1]


def kit_sentence(wear: Kit | KitLook) -> str:
    """A player's clothes in words, in the shoot's look (shoot.LOOKS) or as a match kit."""
    if isinstance(wear, Kit):
        return shirt_sentence(wear, "long-sleeved" if wear.goalkeeper else "short-sleeved")
    kit = wear.kit
    match wear.look:
        case "short sleeves":
            return shirt_sentence(kit, "short-sleeved")
        case "long sleeves":
            return shirt_sentence(kit, "long-sleeved")
        case "layered sleeves":
            return f"{shirt_sentence(kit)} over a long-sleeved base layer"
        case "collared shirt":
            return shirt_sentence(kit, "collared")
        case "track jacket":
            return f"{jacket_sentence(kit)}, zipped up"
        case "open jacket":
            return f"an open {_without_article(jacket_sentence(kit))} over {shirt_sentence(kit)}"
        case "high collar":
            return f"{jacket_sentence(kit)}, zipped up to its high collar"
    raise ValueError(f"no words for the look {wear.look!r}")


OUTFIT_SENTENCES: dict[str, str] = {
    "track jacket": "{jacket}, zipped up",
    "half-zip": "a long-sleeved {club} half-zip training top with a high collar",
    "hoodie and vest": "a {tone} padded gilet over a {club} hoodie with the hood down",
    "polo shirt": "a long-sleeved {club} polo shirt",
    "polo and jacket": "an open {tone} track jacket over a {club} polo shirt",
    "training vest": "a {tone} padded gilet over a long-sleeved {club} training top",
    "bench coat": "a long {tone} padded coat over a {club} track jacket",
    "suit and tie": "a {tone} suit, a white collared shirt and a {accent} tie",
    "three-piece suit": "a {tone} three-piece suit, a white collared shirt and a {accent} tie",
    "open-collar blazer": "a {tone} blazer over a white dress shirt with an open collar",
    "turtleneck and blazer": "a {tone} blazer over a black turtleneck sweater",
    "overcoat and suit": "a {tone} overcoat over a suit, a white collared shirt and a {accent} scarf",
    "shirt and knit": "a {tone} sweater over a white collared shirt",
    "cardigan": "a {tone} cardigan over a white collared shirt and a {accent} tie",
    "blazer and shirt": "an open {tone} blazer over a {club} collared shirt",
    "trench coat": "a beige trench coat over a turtleneck sweater and a {accent} scarf",
    "field jacket": "a {tone} field jacket with a high collar over a plaid shirt",
    "lab coat and tie": "a white lab coat over a white collared shirt and a {accent} tie",
    "lab coat and knit": "a white lab coat over a {tone} sweater and a collared shirt",
    "press trench coat": "a beige trench coat over a {tone} turtleneck sweater",
    "press cardigan": "a {tone} cardigan over a white collared shirt",
    "double-breasted suit": (
        "a long-sleeved {tone} double-breasted suit over a white shirt with an open collar and no tie"
    ),
    "pinstripe suit": (
        "a long-sleeved {tone} pinstripe suit over a black shirt with an open collar and no tie"
    ),
    "monochrome suit": "a long-sleeved {tone} suit over a black collared shirt",
    "monochrome turtleneck suit": "a long-sleeved {tone} suit over a black turtleneck sweater",
    "wool coat": "a long {tone} wool coat over a dark turtleneck sweater",
    "luxury suede jacket": "a long-sleeved {tone} suede jacket over a cashmere turtleneck sweater",
    "leather jacket and knit": "a long-sleeved {tone} leather jacket over a dark crewneck sweater",
    "suede bomber": "a long-sleeved {tone} suede bomber jacket over a dark crewneck sweater",
    "corduroy jacket": "a long-sleeved {tone} corduroy jacket over a collared shirt",
    "knitted polo": "a long-sleeved {tone} knitted polo shirt over an undershirt",
    "zip cardigan": "a long-sleeved {tone} zip-up knit cardigan over a collared shirt",
    "casual checked blazer": "a long-sleeved {tone} checked blazer over a crewneck sweater",
}
"""Each wardrobe look (wardrobe.LOOKS) in words: long-sleeved and layered, as the anime words."""
PROP_SENTENCES: dict[str, str] = {
    "none": "",
    "whistle": "a whistle on a cord around his neck",
    "lanyard": "a lanyard with an ID card",
    "stethoscope": "a stethoscope around his neck",
    "wristwatch": "a wristwatch",
    "notebook": "He is holding a notebook and a pen.",
    "microphone": "He is holding a microphone.",
    "clipboard": "He is holding a clipboard.",
    "smartphone": "He is holding a smartphone.",
    "portfolio": "He is holding a leather portfolio.",
    "earpiece": "a small earpiece in one ear",
    "messenger bag": "a messenger bag on a strap across his body",
    "shoulder bag": "a shoulder bag on one shoulder",
    "satchel": "a leather satchel on a shoulder strap",
}
"""Worn props join the clothes; held props (wardrobe.HELD_PROPS) are a sentence of their own."""


def prop_sentence(prop: str, *, woman: bool = False) -> str:
    """A prop in words (PROP_SENTENCES), said of a woman with "she" and "her"."""
    text = PROP_SENTENCES[prop]
    return text.replace("He ", "She ").replace("his ", "her ") if woman else text


def outfit_sentence(
    outfit: Outfit,
    *,
    headshot: bool = False,
    woman: bool = False,
    crop: str | None = None,
    include_prop: bool = True,
) -> str:
    """A staff or media outfit's clothes in words, with a visible worn prop; `woman` words
    the prop for a woman (woman_photo.py)."""
    if outfit.custom:
        return outfit.custom.removesuffix(".")
    home = outfit.home
    if home is None and outfit.role not in AGENT_ROLES:
        raise ValueError("the outfit does not say which kit's colours dress it")
    colours = (
        {
            "club": _colour(home.shirt[0]),
            "accent": _colour(accent_colour(home)),
            "jacket": jacket_sentence(home),
        }
        if home is not None
        else {}
    )
    text = OUTFIT_SENTENCES[outfit.look].format(tone=outfit.tone or "", **colours)
    worn = [prop_sentence("lanyard", woman=woman)] if outfit.press_pass else []
    if (
        include_prop
        and outfit.prop not in HELD_PROPS
        and outfit.prop_visible(crop or ("face" if headshot else "waist"))
    ):
        worn.append(prop_sentence(outfit.prop, woman=woman))
    worn = [w for w in worn if w]
    return f"{text}, with {join_and(worn)}" if worn else text


def backdrop_sentence(backdrop: Backdrop) -> str:
    """ "A plain grey studio background", "A blue gradient ...", "A two-tone blue and red ..."."""
    colours = " and ".join(backdrop.colours)
    match backdrop.kind:
        case "plain":
            return f"A plain {colours} studio background"
        case "gradient":
            return f"A {colours} gradient studio background"
    return f"A two-tone {colours} studio background"


def clothes_sentence(wear: Wear, shot: ResolvedShot, *, woman: bool = False) -> str:
    """Describe the garments and worn accessories that fit in this exact shot.

    Held props come from the shot's action sentence. Use the kit's own visibility
    decisions while wording the shirt and its pattern in natural language.
    """
    if isinstance(wear, Outfit):
        return outfit_sentence(
            wear, crop=shot.crop, woman=woman, include_prop=wear.role not in AGENT_ROLES
        )
    words = wear.words(crop=shot.crop, gesture=shot.gesture).split(", ")
    kit = wear if isinstance(wear, Kit) else wear.kit
    pieces = [kit_sentence(wear)]
    for garment in (kit.shorts_words(), kit.gloves_words()):
        if garment and garment in words:
            pieces.append(garment)
    if isinstance(wear, KitLook) and wear.extra in words:
        pieces.append(_a(wear.extra))
    return join_and(pieces)


def _legacy_face_sentence(sheet: ManSheet, now: Drawn) -> str:
    style = HAIR_STYLE[sheet.hair_style]
    hair = style.photo.format(c=now.hair_shade or HAIR_COLOUR[now.hair_colour].photo)
    if now.greying:
        hair += ", going grey at the temples"
    skin = SKIN[sheet.skin].photo if sheet.fm_skin_tone is None else skin_shade(sheet.fm_skin_tone)
    return (
        f"He has {skin} skin, {hair}, {FACIAL_HAIR[now.facial_hair].photo}, "
        f"{EYE_COLOUR[sheet.eye_colour].photo} eyes and {EXPRESSION[sheet.expression].photo}."
    )


def photo_prompt(
    sheet: ManSheet,
    age: int,
    wear: Wear,
    *,
    backdrop: Backdrop = DEFAULT_BACKDROP,
    framing: str = "face",
    pose: str | Pose | ResolvedShot = "",
    image_version: int = 1,
    shot: ResolvedShot | None = None,
    photo: bool = True,
    my_club: MyClubSettings | None = None,
    face_realism: str = "standard",
) -> Prompt:
    """Describe the same portrait in expanded illustration or photographic language."""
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
    now = drawn(sheet, age)
    realism = resolve_face_realism(
        sheet.base_seed, mode=face_realism, appearance_schema=sheet.appearance_schema, photo=photo
    )
    banned = my_club.banned_traits if my_club and shot is not None else ()
    if appearance := sheet.appearance:
        grounded = grounded_features(photo=photo, male=True, mode=appearance.palette_mode)
        skin = f"He has {SKIN[sheet.skin].photo} skin."
        if appearance.skin_step is not None:
            presentation = skin_presentation(appearance.skin_step, mode=appearance.palette_mode)
            skin = presentation.photo if photo else presentation.illustration
        hair_colour, hair_structure = hair_sentence_parts(
            drawn_appearance(appearance, photo=photo, male=True, base_seed=sheet.base_seed),
            pronoun="he",
            photo=photo,
            grounded=grounded,
            banned=banned,
            colour=grey_hair_override(sheet, age),
        )
        eyes = eye_sentences(
            appearance,
            shape=effective_eye_shape(appearance.eye_shape, sheet.base_seed, my_club),
            photo=photo,
            grounded=grounded,
        )
        expression = EXPRESSION_V2[appearance.expression]
        expression_words = expression.photo if photo else expression.illustration
        structure = (
            realism_structure_sentence(realism, male=True, age=age, facial_hair=now.facial_hair)
            if realism.active
            else structure_sentence(
                sheet.base_seed, male=True, age=age, facial_hair=now.facial_hair
            )
        )
        face = " ".join(
            words
            for words in (
                skin,
                hair_colour,
                eyes,
                structure,
                hair_structure,
                "His hair is going grey at the temples." if now.greying else "",
                f"He has {FACIAL_HAIR[now.facial_hair].photo} and {expression_words}.",
            )
            if words
        )
    else:
        face = _legacy_face_sentence(sheet, now)
    subject_look = LOOKS[sheet.look].words
    realism_heritage = f"His appearance is {subject_look}." if realism.active else ""
    if realism.active:
        # Leave room for long patterned kit and glove descriptions. The regional
        # cue still precedes the detailed face, and the dark-skin cue stays up front.
        subject_look = ""
    depth = (
        sheet.skin
        if sheet.skin_step is None
        else skin_key(sheet.skin_step, male=True, mode=sheet.palette_mode or "faithful")
    )
    dark = depth in DARK_SKIN_KEYS
    if dark and sheet.skin_step is not None:
        colour = "brown-skinned" if depth == "brown" else "dark-skinned"
        subject_look = _join_words(colour, subject_look)
    who = _join_words(subject_look, "male", role_words(wear))
    subject = f"{age_phrase(age)} {who}"
    held = ""
    realism_frame = ""
    posture = ""
    legacy_posture = ""
    agent_prop = ""
    agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
    if shot is not None:
        clothes = clothes_sentence(wear, shot)
        crop, _, posture = shot.sentence_words("he", include_prop=not agent).partition(". ")
        if agent:
            agent_prop = shot.prop_sentence_words("he", agent=True)
        medium = "photograph" if photo else "illustration"
        if shot.crop == "face":
            subject = f"Professional studio headshot {medium} of {subject}, centred."
        else:
            subject = f"Professional studio {medium} of {subject}."
        if realism.active:
            subject = realism_subject(
                who, realism, age=age, headshot=shot.crop == "face", agent=agent
            )
            realism_frame = f"{crop}."
        else:
            subject += f" {crop}."
    else:
        if isinstance(wear, Outfit):
            clothes = outfit_sentence(wear, headshot=framing == "face")
            if framing == "varied" and not wear.custom and wear.prop in HELD_PROPS:
                held = PROP_SENTENCES[wear.prop]
        else:
            clothes = kit_sentence(wear)
        if framing == "face":
            subject = (
                f"Professional studio headshot photograph of {subject}, head and shoulders, "
                "centred, facing the camera and looking into the lens."
            )
        else:
            frame = framing_words(framing, sheet.base_seed, image_version)
            subject = f"Professional studio photograph of {subject}, {frame}."
            if legacy_pose := pose_words(pose):
                legacy_posture = f"Pose: {legacy_pose}."
    if realism.active and shot is None:
        subject = realism_subject(who, realism, age=age, headshot=framing == "face", agent=agent)
        realism_frame = (
            "Head and shoulders, centred, facing the camera and looking into the lens."
            if framing == "face"
            else f"{frame.capitalize()}."
        )
    glasses = visible_glasses(sheet, staff=isinstance(wear, Outfit), banned_traits=banned)
    lighting = REALISM_LIGHTING if realism.active else LIGHTING if photo else ILLUSTRATION_LIGHTING
    positive = " ".join(
        p
        for p in (
            subject,
            f"He wears {clothes}, {FULLY_CLOTHED}.",
            agent_prop,
            realism_frame,
            legacy_posture,
            realism_heritage,
            face,
            "He wears glasses." if glasses else "",
            posture,
            held,
            f"{backdrop_sentence(backdrop)}, {lighting}.",
            ONLY_PERSON,
        )
        if p
    )
    wear_negative = content_terms(wear)[1]
    young = age < ADULT_FROM_AGE
    if photo:
        negative = photo_negative(
            youth=BOY_NEGATIVE if young else "",
            dark=dark,
            wear=wear_negative,
            bans=banned_trait_terms(banned, male=True),
            anti_beauty=MAN_ANTI_BEAUTY if realism.active else "",
        )
    else:
        skin_negative = "pale skin" if dark else ""
        if sheet.skin_step is not None:
            _, skin_negative = skin_tags(sheet.skin_step, sheet.palette_mode or "faithful")
        negative = anime_negative(
            male=True,
            headshot=shot.crop == "face" if shot else framing == "face",
            skin=skin_negative,
            youth=_ANIME_BOY_NEGATIVE if young else "",
            wear=wear_negative,
            banned=banned,
        )
    return Prompt(positive, negative)
