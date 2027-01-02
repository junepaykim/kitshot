"""Women's tag adapter and shared projections for portrait prompts.

Both dialects read the assigned appearance and the prepared composition. A direct
legacy call can still reproduce the original sheet and pose vocabulary. Club rules
apply to the projected eyes, accessories and build. Content and clothing safeguards
are fixed for every portrait.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from kitshot.core.age import WORDINGS
from kitshot.core.face_structure import structure_tags
from kitshot.core.hair_catalog import (
    BARE_HAIRLINES,
    BASE_CUTS,
    FULL_SILHOUETTE_CUTS,
    HAIR_DETAILS,
    HAIR_FRINGES,
    ILLUSTRATION_CUTS,
    ILLUSTRATION_POMPADOUR_FALLBACK,
    ILLUSTRATION_POMPADOUR_KEPT,
    ILLUSTRATION_WOMAN_CUTS,
    LEGACY_TEXTURES,
    HairWords,
    hair_texture,
    legacy_ornament,
)
from kitshot.core.kit_values import HELD_PROPS, Kit, join_and
from kitshot.core.records import AGENT_ROLES, PLAYER_LIAISON_OFFICER, SUPPORTER_SPOKESPERSON
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    LOOKS,
    Backdrop,
    KitLook,
    Pose,
    ResolvedShot,
    resolve_shot,
)
from kitshot.core.swatch import (
    anime_hair_words,
    skin_key,
    skin_presentation,
    skin_shade,
    swatch_by_id,
)
from kitshot.core.traits import (
    ACCESSORY,
    BANNABLE,
    BUILD,
    EXPRESSION,
    EXPRESSION_V2,
    EYE_COLORS_V2,
    EYE_COLOUR,
    EYE_EFFECTS_V2,
    EYE_SHAPE,
    EYE_SHAPES_V2,
    FRINGE,
    HAIR_COLOUR,
    HAIR_STYLE,
    HEIGHT,
    MARK,
    POSE,
    Appearance,
    CharacterSheet,
    Option,
    derive_seed,
    eyes_drawn_round,
    hair_reaches_ear,
    pick,
    skin_words,
    visible_glasses,
)
from kitshot.core.wardrobe import PROPS, Outfit, shot_role, staff_shot_for

if TYPE_CHECKING:
    from kitshot.core.man_traits import ManSheet
    from kitshot.core.settings_values import MyClubSettings

RATING = "safe"
# Animagine XL 4.0 places the rating right after the subject count.
SUBJECT = f"1girl, {RATING}, solo"
HEADSHOT = "upper body, portrait, head and shoulders, centered composition, facing viewer, looking at viewer"
VARIED_FRAMING = {
    "upper body": Option("upper body", 2),
    "chest up": Option("chest-up portrait"),
    "waist up": Option("waist-up portrait"),
}
CONTENT_POSITIVE = "sportswear, soccer uniform, soccer"
STAFF_POSITIVE = "long sleeves"
STAFF_SPORTSWEAR = "sportswear"
QUALITY = "masterpiece, high score, great score, absurdres"

_ANIME_CONTENT_CORE = "nsfw, explicit, sensitive, nude"
_ANIME_WOMAN_SAFETY = "nipples, underwear, swimsuit, bikini, cleavage, revealing clothes"
CONTENT_NEGATIVE = (
    f"{_ANIME_CONTENT_CORE}, {_ANIME_WOMAN_SAFETY}, lingerie, midriff, navel, see-through, "
    "sexually suggestive, large breasts"
)
"""The complete shared Animagine content safeguards, with aliases removed."""
MAN_CONTENT_NEGATIVE = "topless male, pectorals, abs, bara"
"""The additional Animagine content safeguards for men."""
YOUNG_NEGATIVE = "mature female, adult, breasts"
"""Age safeguards for a woman with a youth wording or a RealVisXL subject under 18."""
STAFF_NEGATIVE = "soccer uniform, jersey, shorts"
STAFF_SMART_NEGATIVE = "sportswear"
_ANIME_WOMAN_SUBJECT_NEGATIVE = "multiple girls, 2girls, multiple views"
_ANIME_MAN_SUBJECT_NEGATIVE = "1girl, multiple boys, 2boys, multiple views"
_ANIME_ARTIFACT_NEGATIVE = "text, watermark, signature"
_ANIME_ATTRIBUTION_NEGATIVE = "username, artist name"
_ANIME_COMPOSITION_TAIL = f"{_ANIME_ARTIFACT_NEGATIVE}, {_ANIME_ATTRIBUTION_NEGATIVE}"
COMPOSITION_NEGATIVE = f"{_ANIME_WOMAN_SUBJECT_NEGATIVE}, {_ANIME_COMPOSITION_TAIL}"
MAN_COMPOSITION_NEGATIVE = (
    f"{_ANIME_MAN_SUBJECT_NEGATIVE}, multiple girls, {_ANIME_COMPOSITION_TAIL}"
)
# Without "cropped" (FEAT-016): every portrait is a crop, and Animagine read it against the
# chest-up and waist-up framings it was asked for. Photo models use their own negatives.
QUALITY_NEGATIVE = (
    "worst quality, low quality, low score, bad score, average score, lowres, "
    "bad anatomy, bad hands, error, missing finger, extra digits, fewer digits, blurry"
)
"""Core Animagine v4.0 quality, score and anatomy negatives."""
_ANIME_HEADSHOT_NEGATIVE = "close-up, head out of frame, full body, wide shot"
HEADSHOT_QUALITY_NEGATIVE = f"{QUALITY_NEGATIVE}, {_ANIME_HEADSHOT_NEGATIVE}"
"""Animagine quality and the complete headshot vocabulary before the token budget."""
# CLIP splits these words in the fixed Animagine negative vocabulary. Separators and
# all other words in these lists take one token each. Both cached CLIP tokenizers are
# checked in the prompt tests. This budget never counts user-written prompt text.
_ANIME_CLIP_SUBWORDS = {
    "hairband": 2,
    "hairclip": 2,
    "lowres": 2,
    "midriff": 3,
    "navel": 2,
    "pectorals": 3,
    "suggestive": 2,
    "tanlines": 2,
    "watermark": 2,
}
_ANIME_NEGATIVE_TOKEN_LIMIT = 150


@dataclass(frozen=True, slots=True)
class Prompt:
    positive: str
    negative: str


def _join(*parts: str) -> str:
    return ", ".join(p for p in parts if p)


def negative_terms(*groups: str) -> str:
    """Join fixed comma-separated negative terms once, in priority order."""
    return ", ".join(dict.fromkeys(term for group in groups for term in group.split(", ") if term))


def banned_trait_terms(banned: Collection[str], *, male: bool = False) -> str:
    traits = BANNABLE.keys() & banned
    if male:
        # These keys project to "petite", "tall female" and "muscular female".
        traits -= {"short", "tall", "muscular"}
        # Give the visually verified bans first use of the remaining photo budget.
        ordered = sorted(traits, key=lambda t: (t not in {"freckles", "glasses"}, t))
    else:
        ordered = sorted(traits)
    return _join(*(BANNABLE[t].words for t in ordered))


def _anime_clip_tokens(text: str) -> int:
    return sum(_ANIME_CLIP_SUBWORDS.get(word, 1) for word in re.findall(r"[a-z]+|[^a-z\s]", text))


def anime_negative(
    *,
    male: bool = False,
    headshot: bool = False,
    skin: str = "",
    youth: str = "",
    wear: str = "",
    banned: Collection[str] = (),
    studio: bool = False,
) -> str:
    """Keep SDXL's pooled first chunk focused on quality, skin, subject and core safety."""
    required = negative_terms(
        QUALITY_NEGATIVE,
        skin,
        _ANIME_MAN_SUBJECT_NEGATIVE if male else _ANIME_WOMAN_SUBJECT_NEGATIVE,
        _ANIME_CONTENT_CORE,
        MAN_CONTENT_NEGATIVE if male else _ANIME_WOMAN_SAFETY,
        STAFF_NEGATIVE if studio else "",
        CONTENT_NEGATIVE,
        wear,
        youth,
        banned_trait_terms(banned, male=male),
    )
    # A headshot with every club ban can exhaust two chunks. Spend the space left
    # after content, age, wear and club restrictions on secondary framing and marks.
    remaining = _ANIME_NEGATIVE_TOKEN_LIMIT - _anime_clip_tokens(
        _join(required, _ANIME_ATTRIBUTION_NEGATIVE)
    )
    secondary = _join(
        _ANIME_HEADSHOT_NEGATIVE if headshot else "",
        "multiple girls" if male else "",
        _ANIME_ARTIFACT_NEGATIVE,
    )
    kept = []
    for term in secondary.split(", "):
        cost = _anime_clip_tokens(term) + 1
        if cost <= remaining:
            kept.append(term)
            remaining -= cost
    return _join(required, *kept, _ANIME_ATTRIBUTION_NEGATIVE)


def drawn_eye_shape(sheet: CharacterSheet, my_club: MyClubSettings | None = None) -> str:
    """The sheet's eye shape, or "round" where my club's `round_eyes` share picks it."""
    return effective_eye_shape(sheet.eye_shape, sheet.base_seed, my_club)


def effective_eye_shape(shape: str, base_seed: int, my_club: MyClubSettings | None) -> str:
    if my_club and eyes_drawn_round(shape, base_seed, my_club.round_eyes):
        return "round"
    return shape


type Wear = Kit | KitLook | Outfit
"""A player's kit (as a plain match kit, or in a shoot's look), or a staff outfit."""


type ShotPose = str | Pose | ResolvedShot


def resolved_pose(
    pose: ShotPose,
    shot: ResolvedShot | None,
    *,
    sheet: CharacterSheet | ManSheet,
    wear: Wear,
    framing: str,
    image_version: int,
    my_club: MyClubSettings | None = None,
    compose: bool = False,
) -> ResolvedShot | None:
    """Prefer the prepared shot; direct v2 calls compose from the clothes supplied."""
    if shot is not None:
        return shot
    if isinstance(pose, ResolvedShot):
        return pose
    if isinstance(pose, Pose) and pose.shot is not None:
        return pose.shot
    agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
    if sheet.appearance is None and not compose and not agent:
        return None  # Replay a caller supplying a legacy pose and sheet.
    mode = sheet.palette_mode or "faithful"
    tuck = hair_reaches_ear(sheet)
    glasses = visible_glasses(
        sheet,
        staff=isinstance(wear, Outfit),
        banned_traits=my_club.banned_traits if my_club else (),
    )
    if isinstance(wear, Outfit):
        return staff_shot_for(
            wear,
            sheet.base_seed,
            image_version,
            framing=framing,
            mode=mode,
            role=shot_role(wear.role, manager=wear.role == "manager"),
            wearing_glasses=glasses,
            hair_tuckable=tuck,
        )
    kit = wear.kit if isinstance(wear, KitLook) else wear
    garment = LOOKS[wear.look] if isinstance(wear, KitLook) else None
    return resolve_shot(
        sheet.base_seed,
        image_version,
        framing=framing,
        mode=mode,
        role="keeper" if kit.goalkeeper else "player",
        has_gloves=kit.goalkeeper,
        has_pockets=bool(garment and garment.has_pockets),
        has_collar=garment.has_collar if garment else bool(kit.trim),
        training_attire=bool(garment and garment.training_attire),
        wearing_glasses=glasses,
        hair_tuckable=tuck,
    )


def clothing_tags(wear: Wear, shot: ResolvedShot | None, *, headshot: bool = False) -> str:
    if shot is None:
        return wear.words(headshot=headshot)
    if isinstance(wear, Outfit):
        clothes = wear.words(crop=shot.crop)
        if not wear.custom and (
            wear.prop in HELD_PROPS or wear.role in AGENT_ROLES and wear.prop == "wristwatch"
        ):
            # The shot owns the hand action and the agent's visible wristwatch.
            clothes = clothes.removesuffix(", " + PROPS[wear.prop].words)
        return clothes
    return wear.words(crop=shot.crop, gesture=shot.gesture)


def skin_tags(tone: int, mode: str, *, photo: bool = False) -> tuple[str, str]:
    presentation = skin_presentation(tone, mode=mode)
    dark = skin_key(tone, male=False, mode=mode) == "dark"
    tags = _join(*presentation.tags)
    if photo and not (mode == "stylized" and 2 <= tone <= 7):
        tags = f"{skin_shade(tone, mode=mode)} skin"
    # Danbooru's tan co-occurs with bikini and one-piece tan lines (user, 2026-12-07).
    tanned = bool({"tan", "tanned"}.intersection(tags.replace(",", " ").split()))
    return tags, _join("pale skin" if dark else "", "tanlines" if tanned else "")


def fallback_skin_tags(sheet: CharacterSheet) -> str:
    if sheet.skin == "fair" and sheet.palette_mode == "stylized":
        return "light beige skin"
    return skin_words(sheet.skin)


def legacy_family_tag(sheet: CharacterSheet) -> str:
    """The Danbooru family tag that anchors a v1 woman's FM shade, as men's prompts already do.

    The near-black brown-black shade keeps its tuned wording (swatch.anime_hair_words).
    """
    if sheet.hair_shade == "brown-black":
        return ""
    return "grey hair" if sheet.hair_colour == "silver" else HAIR_COLOUR[sheet.hair_colour].words


def grounded_features(*, photo: bool, male: bool, mode: str) -> bool:
    """Only a free-mode illustration can show fantasy accents on a man."""
    return photo or (male and mode != "free")


def effective_hair_detail(appearance: Appearance, banned: Collection[str] = ()) -> str:
    detail = appearance.hair_detail
    if appearance.base_cut == "bald" or legacy_ornament(detail) in banned or detail in banned:
        return "none"
    return detail


def hair_colour_words(
    appearance: Appearance,
    *,
    tags: bool,
    photo: bool,
    colour: str | None = None,
) -> str:
    """Colour projection alone, after a bald head or completed greying masks the swatch."""
    if appearance.base_cut == "bald":
        return ""
    if colour:
        return f"{colour} hair" if tags else f"The hair is {colour}."
    swatch = swatch_by_id(appearance.swatch_id, revision=appearance.palette_revision)
    if not tags:
        return swatch.photo if photo else swatch.illustration
    if not photo:
        return _join(*swatch.tags)
    # A photographic tag dialect needs practical dye and cast terms, just as the
    # swatch's photograph sentence keeps the natural root or muted undertone.
    if appearance.palette_mode == "free":
        if swatch.placement or swatch.family in {"pink", "blue", "purple", "aqua", "green"}:
            accent = swatch.tags[-2:] if swatch.placement else ()
            return _join(f"{swatch.shade} dyed hair", "natural roots", *accent)
    elif swatch.family == "pink":
        return "muted rose-auburn hair"
    elif swatch.family in {"blue", "purple", "green", "aqua"} and swatch.placement is None:
        return f"dark hair with a {swatch.shade} cast"
    return _join(*swatch.tags)


def drawn_appearance(
    appearance: Appearance,
    *,
    photo: bool,
    male: bool,
    base_seed: int | None = None,
) -> Appearance:
    """The identity as the model draws it; the sheet keeps the one it was assigned.

    An illustration draws an afro, and a woman's buzz cut, as very short hair (FEAT-016),
    a woman's crew cut as a pixie (FEAT-022), and half of pompadours slicked back
    when `base_seed` is provided, keeping a texture and fringe the drawn cut allows.
    A retired texture is drawn as its replacement (hair_catalog.LEGACY_TEXTURES).
    """
    cut = appearance.base_cut
    if not photo:
        cut = (ILLUSTRATION_CUTS if male else ILLUSTRATION_WOMAN_CUTS).get(cut, cut)
        if (
            cut == "pompadour"
            and base_seed is not None
            and derive_seed("illustration pompadour", base_seed) % ILLUSTRATION_POMPADOUR_KEPT
        ):
            cut = ILLUSTRATION_POMPADOUR_FALLBACK
    texture = LEGACY_TEXTURES.get(appearance.texture, appearance.texture)
    if cut == appearance.base_cut and texture == appearance.texture:
        return appearance
    drawn_cut = BASE_CUTS[cut]
    if texture not in drawn_cut.textures:
        texture = drawn_cut.textures[0]
    fringes = drawn_cut.shape.fringes
    fringe = appearance.fringe if appearance.fringe in fringes else fringes[0]
    details = drawn_cut.shape.details
    detail = appearance.hair_detail if appearance.hair_detail in details else "none"
    return replace(appearance, base_cut=cut, texture=texture, fringe=fringe, hair_detail=detail)


def hair_structure_words(
    appearance: Appearance,
    *,
    tags: bool,
    photo: bool,
    grounded: bool = False,
    banned: Collection[str] = (),
) -> tuple[str, str, str, str]:
    """Project base, texture, fringe and the optional visible detail in that order.

    A bare hairline on a cut that shows the whole head adds no fringe words."""
    grounded = grounded or photo
    cut = BASE_CUTS[appearance.base_cut].words
    base = cut.tags if tags else cut.photo if grounded else cut.illustration
    if appearance.base_cut == "bald":
        return ("a shaved head" if photo and not tags else base), "", "", ""
    detail = effective_hair_detail(appearance, banned)
    texture = hair_texture(appearance.texture)
    fringe: HairWords | None = HAIR_FRINGES[appearance.fringe]
    if appearance.base_cut in FULL_SILHOUETTE_CUTS and appearance.fringe in BARE_HAIRLINES:
        fringe = None
    ornament = HAIR_DETAILS[detail] if detail != "none" else None
    if tags:
        if grounded:
            base = {
                "drill curls": "long hair, curly hair",
                "hime": "long hair, face-framing layers",
            }.get(appearance.base_cut, base)
        detail_words = ornament.tags if ornament else ""
        if grounded and detail == "ahoge":
            detail_words = "cowlick"
        return base, texture.tags, fringe.tags if fringe else "", detail_words
    if grounded:
        return (
            base,
            texture.photo,
            fringe.photo if fringe else "",
            ornament.photo if ornament else "",
        )
    return (
        base,
        texture.illustration,
        fringe.illustration if fringe else "",
        ornament.illustration if ornament else "",
    )


def hair_tags(
    appearance: Appearance,
    *,
    grounded: bool = False,
    banned: Collection[str] = (),
    colour: str | None = None,
    photo: bool = False,
) -> str:
    shade = hair_colour_words(appearance, tags=True, photo=photo, colour=colour)
    axes = hair_structure_words(
        appearance, tags=True, grounded=grounded, photo=photo, banned=banned
    )
    return _join(*dict.fromkeys(_join(shade, *axes).split(", ")))


def hair_sentence_parts(
    appearance: Appearance,
    *,
    pronoun: str,
    photo: bool,
    grounded: bool = False,
    banned: Collection[str] = (),
    colour: str | None = None,
) -> tuple[str, str]:
    shade = hair_colour_words(appearance, tags=False, photo=photo, colour=colour)
    cut, *axes = hair_structure_words(
        appearance, tags=False, photo=photo, grounded=grounded, banned=banned
    )
    construction = f"{pronoun.capitalize()} has {cut}"
    if features := list(filter(None, axes)):
        construction += ", with " + join_and(features)
    return shade, construction + "."


# Grounded tag conditioning expresses the same natural substitutes as FaceWords.photo.
_GROUNDED_EYE_TAGS = {
    "aqua": "blue-green eyes",
    "purple": "grey eyes",
    "red": "brown eyes",
    "pink": "hazel eyes",
    "golden": "honey-gold eyes",
}
_GROUNDED_EFFECT_TAGS = {
    "slit": "round pupils",
    "ringed": "subtle limbal rings",
    "gradient": "subtle iris gradient",
    "sanpaku": "sliver of white below the irises",
}
# On Animagine a grounded man's long effect phrases become the Danbooru tag, or nothing
# where the default suffices. His short natural eye colours keep _GROUNDED_EYE_TAGS.
_ANIME_GROUNDED_EFFECT_TAGS = {
    "slit": "",
    "ringed": "",
    "gradient": "",
    "sanpaku": "sanpaku",
}


def eye_feature_words(
    appearance: Appearance,
    *,
    shape: str,
    tags: bool,
    photo: bool,
    grounded: bool = False,
) -> dict[str, str]:
    """Render only the visible axes; the keys identify which substitutes were applied."""
    grounded = grounded or photo
    effect_substitutes = _GROUNDED_EFFECT_TAGS if photo else _ANIME_GROUNDED_EFFECT_TAGS
    words = {}
    for axis in ("eye_primary", "eye_secondary"):
        if name := getattr(appearance, axis):
            colour = EYE_COLORS_V2[name]
            if tags:
                words[axis] = _GROUNDED_EYE_TAGS.get(name, colour.tag) if grounded else colour.tag
            else:
                words[axis] = colour.photo if grounded else colour.illustration
    outline = EYE_SHAPES_V2[shape]
    if tags and not photo:
        words["eye_shape"] = outline.tag
    else:
        words["eye_shape"] = (
            outline.photo if grounded else outline.tag if tags else outline.illustration
        )
    sanpaku = appearance.sanpaku and shape in ("jitome", "tsurime")
    for axis, name in (
        ("sanpaku", "sanpaku" if sanpaku else "plain"),
        ("iris_effect", appearance.iris_effect),
        ("pupil_shape", appearance.pupil_shape),
    ):
        if name == "plain":
            continue
        effect = EYE_EFFECTS_V2[name]
        if tags:
            words[axis] = effect_substitutes.get(name, effect.tag) if grounded else effect.tag
        else:
            words[axis] = effect.photo if grounded else effect.illustration
    return words


def eye_tags(
    appearance: Appearance, *, shape: str, grounded: bool = False, photo: bool = False
) -> str:
    return _join(
        *eye_feature_words(
            appearance, shape=shape, tags=True, photo=photo, grounded=grounded
        ).values()
    )


def eye_sentences(
    appearance: Appearance, *, shape: str, photo: bool, grounded: bool = False
) -> str:
    words = eye_feature_words(appearance, shape=shape, tags=False, photo=photo, grounded=grounded)
    features = [words["eye_shape"]]
    for axis in ("sanpaku", "iris_effect", "pupil_shape"):
        if axis == "iris_effect" and appearance.iris_effect == "heterochromia":
            continue  # iris_words names both colours and their sides.
        if axis in words:
            features.append(words[axis])
    return f"{appearance.iris_words(photo=photo or grounded)} The face has {join_and(features)}."


# Staff and media: "soccer", not "football", which drew American football or rugby
# (FEAT-016). Players and keepers are athletes (ATHLETE_NOUN).
ROLE_NOUNS = {
    "manager": "soccer manager",
    "coach": "soccer coach",
    "analyst": "soccer analyst",
    "director": "soccer club director",
    "scout": "soccer scout",
    "doctor": "club doctor",
    "medical": "sports physiotherapist",
    "journalist": "sports journalist",
    **dict.fromkeys(AGENT_ROLES, "sports talent agent"),
    "press officer": "soccer club press officer",
    "personal assistant": "personal assistant to a soccer club manager",
    PLAYER_LIAISON_OFFICER: "player liaison officer at a soccer club",
    SUPPORTER_SPOKESPERSON: "supporter spokesperson for a soccer club",
    "staff": "soccer club staff member",
}


ATHLETE_NOUN = "athlete"
"""A player's or keeper's role noun (FEAT-017): "soccer player" and "soccer goalkeeper"
drew famous players' faces on Z-Image-Turbo. The clothes sentence says goalkeeper."""


def role_words(wear: Wear) -> str:
    if isinstance(wear, Outfit):
        return ROLE_NOUNS[wear.role]
    return ATHLETE_NOUN


def shot_tag_parts(shot: ResolvedShot, *, include_prop: bool = True) -> tuple[str, str]:
    """Place the crop ahead of identity and longer posture/gesture clauses after it."""
    crop_terms = 2 if shot.crop in ("face", "bust") else 1
    parts = shot.tag_words(include_prop=include_prop).split(", ", crop_terms)
    return _join(*parts[:-1]), parts[-1]


def content_terms(wear: Wear) -> tuple[str, str]:
    """The fixed clothing terms for a kit or a staff outfit: (positive, negative)."""
    if isinstance(wear, Kit | KitLook):
        return CONTENT_POSITIVE, ""
    if wear.sporty:
        return _join(STAFF_POSITIVE, STAFF_SPORTSWEAR), STAFF_NEGATIVE
    return STAFF_POSITIVE, _join(STAFF_NEGATIVE, STAFF_SMART_NEGATIVE)


def framing_words(framing: str, seed: int, image_version: int) -> str:
    """Use one repeatable camera distance per picture, for either gender."""
    if framing == "face":
        return HEADSHOT
    if framing == "varied":
        shot = pick(VARIED_FRAMING, "portrait framing", seed, image_version)
        return _join(VARIED_FRAMING[shot].words, "looking at viewer, standing")
    raise ValueError(f"unknown portrait framing {framing!r}")


def build_prompt(
    sheet: CharacterSheet,
    wording: str,
    wear: Wear,
    pose: ShotPose,
    my_club: MyClubSettings | None = None,
    *,
    backdrop: Backdrop = DEFAULT_BACKDROP,
    framing: str = "varied",
    image_version: int = 1,
    shot: ResolvedShot | None = None,
    photo: bool = False,
) -> Prompt:
    """The prompt for one picture.

    `wording` is the age wording key (W01 to W12, age.py). `wear` is the player's kit, or a
    staff outfit (wardrobe.py). `pose` is a key of traits.POSE or a shoot's arms and angle.
    Pass `my_club` only for someone at my club when the picture is drawn; it applies that
    club's adjustments.
    """
    shot = resolved_pose(
        pose,
        shot,
        sheet=sheet,
        wear=wear,
        framing=framing,
        image_version=image_version,
        my_club=my_club,
    )
    headshot = shot.crop == "face" if shot else framing == "face"
    agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
    if shot:
        frame_words, posture = shot_tag_parts(shot, include_prop=not agent)
        if headshot:
            frame_words = _join(frame_words, "centered composition")
    else:
        frame_words = framing_words(framing, sheet.base_seed, image_version)
        posture = "" if headshot else pose_words(pose)
    age = WORDINGS[wording]
    banned = frozenset(my_club.banned_traits).intersection(BANNABLE) if my_club else frozenset()
    appearance = sheet.appearance
    if appearance is not None:
        shape = effective_eye_shape(appearance.eye_shape, sheet.base_seed, my_club)
        hair = hair_tags(
            drawn_appearance(appearance, photo=photo, male=False, base_seed=sheet.base_seed),
            grounded=photo,
            banned=banned,
            photo=photo,
        )
        eyes = eye_tags(appearance, shape=shape, grounded=photo, photo=photo)
        expression = EXPRESSION_V2[appearance.expression].tag
        accessory = "glasses" if visible_glasses(sheet, banned_traits=banned) else ""
        eyes = _join(eyes, structure_tags(sheet.base_seed, male=False))
    else:
        colour = (
            anime_hair_words(sheet.hair_shade, legacy_family_tag(sheet))
            if sheet.hair_shade
            else HAIR_COLOUR[sheet.hair_colour].words
        )
        hair = _join(colour, HAIR_STYLE[sheet.hair_style].words, FRINGE[sheet.fringe].words)
        eyes = _join(
            EYE_COLOUR[sheet.eye_colour].words, EYE_SHAPE[drawn_eye_shape(sheet, my_club)].words
        )
        expression = EXPRESSION[sheet.expression].words
        accessory = "" if sheet.accessory in banned else ACCESSORY[sheet.accessory].words
    skin, skin_negative = fallback_skin_tags(sheet), ""
    if sheet.skin_step is not None:
        skin, skin_negative = skin_tags(
            sheet.skin_step, sheet.palette_mode or "faithful", photo=photo
        )
    elif sheet.skin == "dark":
        skin_negative = "pale skin"

    look = _join(
        hair,
        eyes,
        skin,
        "" if headshot or sheet.height in banned else HEIGHT[sheet.height].words,
        "" if headshot or sheet.build in banned else BUILD[sheet.build].words,
        accessory,
        MARK[drawn_mark(sheet, photo=photo, banned=banned)].words,
    )
    content, wear_negative = content_terms(wear)
    positive = _join(
        SUBJECT,
        age.text,
        frame_words,
        # Football/staff role nouns can be misread by Danbooru; agents use a neutral noun.
        role_words(wear) if shot and (photo or agent) else "",
        shot.prop_tag_words(agent=True) if shot and agent else "",
        look,
        clothing_tags(wear, shot, headshot=headshot),
        posture,
        expression,
        backdrop.words(),
        content,
        "studio photograph, natural skin texture" if photo else QUALITY,
    )
    negative = anime_negative(
        headshot=headshot,
        skin=skin_negative,
        youth=YOUNG_NEGATIVE if age.young else "",
        wear=wear_negative,
        banned=banned,
    )
    return Prompt(positive, negative)


def pose_words(pose: ShotPose) -> str:
    """A shoot's arms and angle, a key of traits.POSE, or "" for no pose (a held prop)."""
    if isinstance(pose, ResolvedShot):
        return pose.tag_words()
    if isinstance(pose, Pose):
        return pose.words()
    return POSE[pose].words if pose else ""


ILLUSTRATION_FRECKLES_KEPT = 3
"""An illustrated woman's freckles are drawn on one sheet in this many (FEAT-016)."""


def drawn_mark(sheet: CharacterSheet, *, photo: bool, banned: Collection[str] = ()) -> str:
    """The woman's mark as drawn: banned marks go, and most freckles in an illustration."""
    mark = sheet.mark
    if mark in banned:
        return "none"
    if (
        mark == "freckles"
        and not photo
        and derive_seed("illustration freckles", sheet.base_seed) % ILLUSTRATION_FRECKLES_KEPT
    ):
        return "none"
    return mark


def drawn_traits(
    sheet: CharacterSheet, my_club: MyClubSettings | None = None, *, photo: bool = False
) -> dict[str, str]:
    """The sheet fields the prompt actually asks for, after my-club rules, by TRAIT_TABLES
    name. Used by qc.py."""
    banned = frozenset(my_club.banned_traits) if my_club else frozenset()
    drawn = {
        "hair_colour": sheet.hair_colour,
        "hair_style": sheet.hair_style,
        "fringe": sheet.fringe,
        "eye_colour": sheet.eye_colour,
        "eye_shape": drawn_eye_shape(sheet, my_club),
        "expression": sheet.expression,
    }
    for name in ("height", "build"):
        value = getattr(sheet, name)
        if value != "average" and value not in banned:
            drawn[name] = value
    if sheet.accessory != "none" and sheet.accessory not in banned:
        drawn["accessory"] = sheet.accessory
    if (mark := drawn_mark(sheet, photo=photo, banned=banned)) != "none":
        drawn["mark"] = mark
    return drawn
