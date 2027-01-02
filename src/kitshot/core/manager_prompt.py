"""Editable human-manager prompt fields and the exact model input shared with the studio."""

from collections.abc import Collection, Iterable
from typing import TypedDict

from kitshot.core import hair_catalog, man_prompt, man_traits, prompt, woman_photo, zimage_prompt
from kitshot.core.face_structure import (
    FaceRealism,
    realism_build,
    realism_structure_sentence,
    resolve_face_realism,
)
from kitshot.core.fm_palette import fm_hair_shade, fm_skin_code
from kitshot.core.kit_values import COLOURS, Kit
from kitshot.core.manager_studio import (
    GENDERS,
    PROMPT_LIMIT,
    StudioSettings,
    fill_colours,
    normalize_prompt,
)
from kitshot.core.records import HUMAN_MANAGER_JOB, Personality
from kitshot.core.settings_values import IMAGE_MODELS, ImageModel, MyClubSettings, StyleSettings
from kitshot.core.shoot import ResolvedShot
from kitshot.core.style import kit_for_model
from kitshot.core.swatch import skin_key, skin_shade, swatch_by_id
from kitshot.core.traits import (
    CharacterSheet,
    CharacterSheetV2,
    derive_seed,
    eyes_drawn_round,
    sample_sheet,
    visible_glasses,
)
from kitshot.core.wardrobe import Outfit, outfit_for
from kitshot.core.zimage_kit import outfit_clothes_and_prop


class _CompanionOverrides(TypedDict, total=False):
    palette_revision: int
    personality: Personality | None
    personality_weight: int
    round_eyes: float
    banned_traits: Collection[str]


def default_appearance(
    gender: str,
    career_key: str,
    uid: int,
    *,
    age: int | None,
    nation: int | None,
    fm_skin_tone: int | None,
    fm_hair_colour: int | None,
    version: int = 1,
    sheet: CharacterSheet | None = None,
    man: man_traits.ManSheet | None = None,
    palette_mode: str | None = None,
    photo: bool = True,
    banned_traits: Collection[str] = (),
    round_eyes: float = 0.0,
) -> str:
    """Suggest an editable description of the selected face, or sample a new one in the chosen mode."""
    if gender == "man":
        companion_inputs: _CompanionOverrides = {"banned_traits": banned_traits}
        if man is None and isinstance(sheet, CharacterSheetV2):
            # A male companion created later must replay this version's original allocation.
            nation = sheet.companion_inputs.nation
            fm_skin_tone = sheet.appearance.source_skin_code
            fm_hair_colour = sheet.appearance.source_hair_code
            companion_inputs = {
                "palette_revision": sheet.appearance.palette_revision,
                "personality": sheet.companion_inputs.personality,
                "personality_weight": sheet.companion_inputs.personality_weight,
                "round_eyes": sheet.companion_inputs.round_eyes,
                "banned_traits": sheet.companion_inputs.banned_traits,
            }
        selected = man or man_traits.sample_man_sheet(
            career_key,
            uid,
            version,
            nation=nation,
            palette_mode=sheet.palette_mode if sheet is not None else palette_mode,
            fm_skin_tone=fm_skin_tone,
            fm_hair_colour=fm_hair_colour,
            **companion_inputs,
        )
    elif gender == "woman":
        selected = sheet or sample_sheet(
            career_key,
            uid,
            version,
            manager=True,
            nation=nation,
            palette_mode=palette_mode,
            fm_skin_tone=fm_skin_tone,
            fm_hair_colour=fm_hair_colour,
            banned_traits=banned_traits,
        )
    else:
        raise ValueError(f"unknown manager gender {gender!r}")
    if selected.appearance is not None:
        return _v2_appearance(
            selected, age, photo=photo, banned_traits=banned_traits, round_eyes=round_eyes
        )

    # The original Studio form supplies neither a sheet nor a palette setting.
    # Its first suggestion shows the known FM colours before the author edits them.
    legacy_form = sheet is None and man is None and palette_mode is None
    raw_skin = fm_skin_code(fm_skin_tone) if legacy_form else None
    hair = fm_hair_shade(fm_hair_colour) if legacy_form else None
    age_words = f"{age} years old" if age is not None else ""
    if isinstance(selected, man_traits.ManSheet):
        man = selected
        now = man_traits.drawn(man, age) if age is not None else None
        colour = hair or (
            now.hair_shade or now.hair_colour if now else man.hair_shade or man.hair_colour
        )
        haircut = man_traits.HAIR_STYLE[man.hair_style]
        hair_words = haircut.photo.format(c=colour)
        if hair and not haircut.coloured:
            hair_words = f"closely shaved {hair} hair"
        elif now and now.greying and not hair:
            hair_words += " going grey at the temples"
        skin = (
            skin_shade(man.fm_skin_tone)
            if man.fm_skin_tone is not None
            else man_traits.SKIN[man.skin].photo
        )
        facial = now.facial_hair if now else man.facial_hair
        features = (
            man_traits.LOOKS[man.look].words,
            f"{skin_shade(raw_skin) if raw_skin is not None else skin} skin",
            hair_words,
            man_traits.FACIAL_HAIR[facial].photo,
            f"{man.eye_colour} eyes",
            "glasses" if visible_glasses(man, staff=True, banned_traits=banned_traits) else "",
        )
    else:
        sheet = selected
        skin = (
            skin_shade(sheet.skin_tone)
            if sheet.skin_tone is not None
            else woman_photo.SKIN[sheet.skin]
        )
        features = (
            f"{skin_shade(raw_skin) if raw_skin is not None else skin} skin",
            woman_photo.HAIR_STYLE[sheet.hair_style].format(
                c=hair or sheet.hair_shade or sheet.hair_colour
            ),
            woman_photo.FRINGE[sheet.fringe],
            f"{sheet.eye_colour} eyes",
        )
    return ", ".join(s for s in (age_words, *features) if s)


def _fit_phrases(phrases: Iterable[str], separator: str, limit: int) -> str:
    result = ""
    for phrase in filter(None, phrases):
        candidate = result + separator + phrase if result else phrase
        if len(candidate) <= limit:
            result = candidate
    return result


def _v2_appearance(
    sheet: CharacterSheet | man_traits.ManSheet,
    age: int | None,
    *,
    photo: bool,
    banned_traits: Collection[str] = (),
    round_eyes: float = 0.0,
) -> str:
    """Keep complete descriptive phrases within the Studio field's character limit."""
    identity = sheet.appearance
    assert identity is not None
    male = isinstance(sheet, man_traits.ManSheet)
    grounded = prompt.grounded_features(photo=photo, male=male, mode=identity.palette_mode)
    skin = man_traits.SKIN[sheet.skin].photo if male else woman_photo.SKIN[sheet.skin]
    if identity.skin_step is not None:
        skin = skin_shade(identity.skin_step, mode=identity.palette_mode)
    now = man_traits.drawn(sheet, age) if male and age is not None else None
    subject = [
        f"{age} years old" if age is not None else "",
        f"{skin} skin",
        man_traits.FACIAL_HAIR[now.facial_hair if now else sheet.facial_hair].photo if male else "",
        "glasses" if visible_glasses(sheet, staff=True, banned_traits=banned_traits) else "",
    ]
    colour = ""
    if identity.base_cut != "bald":
        swatch = swatch_by_id(identity.swatch_id, revision=identity.palette_revision)
        colour = swatch.photo if photo else swatch.illustration
        if male and man_prompt.grey_hair_override(sheet, age):
            colour = "The hair is grey."
        elif now and now.greying:
            colour += " The temples are greying."
    eyes = identity.iris_words(photo=grounded).replace("The irises are ", "The eyes are ", 1)
    eyes_and_colour = _fit_phrases((eyes, colour), " ", PROMPT_LIMIT)
    reserved = len(eyes_and_colour) + len(". ") if eyes_and_colour else 0
    core = _fit_phrases(subject, ", ", PROMPT_LIMIT - reserved)
    introduction = ". ".join(filter(None, (core, eyes_and_colour)))
    shape = (
        "round"
        if eyes_drawn_round(identity.eye_shape, sheet.base_seed, round_eyes)
        else identity.eye_shape
    )
    eye_words = prompt.eye_feature_words(
        identity, shape=shape, tags=False, photo=photo, grounded=grounded
    )
    # The reserved iris sentence already describes both colours of a heterochromatic pair.
    features = []
    if identity.iris_effect == "gradient":
        features.append(eye_words["iris_effect"])
    features.extend(eye_words[axis] for axis in ("pupil_shape", "sanpaku") if axis in eye_words)
    hair = prompt.drawn_appearance(identity, photo=photo, male=male, base_seed=sheet.base_seed)
    details = [hair_catalog.BASE_CUTS[hair.base_cut].words]
    if hair.base_cut != "bald":
        ornament = prompt.effective_hair_detail(hair, banned_traits)
        if ornament != "none":
            details.append(hair_catalog.HAIR_DETAILS[ornament])
        details.append(hair_catalog.hair_texture(hair.texture))
        bare = hair.fringe in hair_catalog.BARE_HAIRLINES
        if not (bare and hair.base_cut in hair_catalog.FULL_SILHOUETTE_CUTS):
            details.append(hair_catalog.HAIR_FRINGES[hair.fringe])
    features.extend(detail.photo if grounded else detail.illustration for detail in details)
    features.append(eye_words["eye_shape"])
    lead = "He has " if male else "She has "
    description = _fit_phrases(features, ", ", PROMPT_LIMIT - len(introduction) - len(lead) - 2)
    return f"{introduction} {lead}{description}." if description else introduction


NEUTRAL_KIT = Kit(shirt=("navy",))


def resolve_outfit(text: str, home: Kit, *, model_key: str = "realvis") -> str:
    home = kit_for_model(home, model_key)
    primary = COLOURS[home.shirt[0]].words
    accent = home.trim or next((c for c in home.shirt if c != home.shirt[0]), home.shirt[0])
    return normalize_prompt(fill_colours(text, primary, COLOURS[accent].words))


def automatic_outfit(
    home: Kit, career_key: str, uid: int, age: int | None, *, model_key: str, female: bool
) -> tuple[str, Outfit]:
    """Resolve the first wardrobe look and its editable text for the effective Staff model."""
    seed = derive_seed("seed", career_key, uid, 1)
    outfit = outfit_for(kit_for_model(home, model_key), HUMAN_MANAGER_JOB, age, seed, 1)
    if model_key == "zimage_turbo":
        text, _ = outfit_clothes_and_prop(outfit, woman=female)
    else:
        text = man_prompt.outfit_sentence(outfit, headshot=True)
    return text, outfit


def auto_outfit(home: Kit, career_key: str, uid: int, age: int | None) -> str:
    text, _ = automatic_outfit(home, career_key, uid, age, model_key="realvis", female=False)
    return text


def effective_outfit(
    studio: StudioSettings, home: Kit, career_key: str, uid: int, age: int | None
) -> str:
    # An old single-field form used an empty outfit to request the automatic wardrobe.
    if studio.appearance_prompt is None and not studio.outfit_prompt:
        return auto_outfit(home, career_key, uid, age)
    return resolve_outfit(studio.outfit_prompt, home)


def automatic_face_realism(
    subject: CharacterSheet | man_traits.ManSheet | None, model: ImageModel, mode: str
) -> FaceRealism:
    if subject is None:
        return FaceRealism()
    return resolve_face_realism(
        subject.base_seed,
        mode=mode,
        appearance_schema=subject.appearance_schema,
        photo=model.photo and model.dialect == "sentences",
    )


def assemble(
    style: StyleSettings,
    gender: str,
    appearance_prompt: str,
    outfit_prompt: str,
    *,
    shot: ResolvedShot | None = None,
    model_key: str | None = None,
    automatic_subject: CharacterSheet | man_traits.ManSheet | None = None,
    age: int | None = None,
    banned_traits: Collection[str] = (),
    image_version: int = 1,
    nation: int | None = None,
    my_club: MyClubSettings | None = None,
    resolved_appearance: zimage_prompt.ResolvedAppearance | None = None,
) -> prompt.Prompt:
    """Assemble the editor fields, using realism only for an automatic appearance."""
    if gender not in GENDERS:
        raise ValueError(f"unknown manager gender {gender!r}")
    if model_key is None:
        model_key = style.model_for(staff=True, media_role=None)
    if model_key == "zimage_turbo":
        return zimage_prompt.assemble_manager(
            style,
            gender,
            appearance_prompt,
            outfit_prompt,
            shot=shot,
            automatic_subject=automatic_subject,
            age=age,
            banned_traits=banned_traits,
            image_version=image_version,
            nation=nation,
            my_club=my_club,
            resolved_appearance=resolved_appearance,
        )
    return _assemble_legacy(
        style,
        gender,
        appearance_prompt,
        outfit_prompt,
        model=IMAGE_MODELS[model_key],
        shot=shot,
        automatic_subject=automatic_subject,
        age=age,
        banned_traits=banned_traits,
    )


def _assemble_legacy(
    style: StyleSettings,
    gender: str,
    appearance_prompt: str,
    outfit_prompt: str,
    *,
    model: ImageModel,
    shot: ResolvedShot | None,
    automatic_subject: CharacterSheet | man_traits.ManSheet | None,
    age: int | None,
    banned_traits: Collection[str],
) -> prompt.Prompt:
    man = gender == "man"
    appearance, outfit = normalize_prompt(appearance_prompt), normalize_prompt(outfit_prompt)
    headshot = style.framing == "face"
    realism = automatic_face_realism(automatic_subject, model, style.face_realism)
    if realism.active:
        assert automatic_subject is not None
        return _assemble_realistic(
            realism,
            automatic_subject,
            age,
            appearance,
            outfit,
            model,
            headshot,
            shot,
            banned_traits,
        )
    if model.dialect == "sentences":
        subject = "male" if man else "female"
        medium = "Professional studio photograph" if model.photo else "Studio illustration"
        pronoun = "He" if man else "She"
        subject_words = f"{medium} of a {subject} soccer manager"
        if headshot:
            introduction = f"{subject_words}, head and shoulders, centred and facing the camera."
        else:
            frame = shot.sentence_words(pronoun) if shot else "The frame includes the upper body."
            introduction = f"{subject_words}. {frame}"
        positive = " ".join(
            s
            for s in (
                introduction,
                appearance
                if not appearance or appearance.endswith((".", "!", "?"))
                else appearance + ".",
                f"{pronoun} wears {outfit.removesuffix('.')}, fully clothed."
                if outfit
                else "Fully clothed.",
                f"A plain grey studio background, {man_prompt.LIGHTING}."
                if model.photo
                else "Soft light models the face against a plain grey studio background.",
                man_prompt.ONLY_PERSON if man else woman_photo.ONLY_PERSON,
            )
            if s
        )
    else:
        if headshot:
            portrait_tags = (appearance, outfit, prompt.HEADSHOT)
        else:
            portrait_tags = (
                # Danbooru reads "football" as American football; a photo tag model says soccer.
                "soccer manager" if model.photo else "",
                shot.tag_words() if shot else "upper body",
                appearance,
                outfit,
            )
        positive = ", ".join(
            s
            for s in (
                man_prompt.MAN_SUBJECT if man else prompt.SUBJECT,
                *portrait_tags,
                "plain grey studio background"
                if model.photo
                else "simple background, grey background",
                "" if headshot else "fully clothed",
                prompt.STAFF_POSITIVE,
                man_prompt.LIGHTING if model.photo else prompt.QUALITY,
            )
            if s
        )
    if not model.negative:
        return prompt.Prompt(positive, "")
    if model.photo:
        builder = man_prompt.photo_negative if man else woman_photo.photo_negative
        negative = builder(wear=prompt.STAFF_NEGATIVE)
    else:
        negative = prompt.anime_negative(male=man, headshot=headshot, studio=True)
    return prompt.Prompt(positive, negative)


def _assemble_realistic(
    realism: FaceRealism,
    subject: CharacterSheet | man_traits.ManSheet,
    age: int | None,
    appearance: str,
    outfit: str,
    model: ImageModel,
    headshot: bool,
    shot: ResolvedShot | None,
    banned_traits: Collection[str],
) -> prompt.Prompt:
    male = isinstance(subject, man_traits.ManSheet)
    pronoun = "He" if male else "She"
    depth = (
        subject.skin
        if subject.skin_step is None
        else skin_key(subject.skin_step, male=male, mode=subject.palette_mode or "faithful")
    )
    dark = depth in man_prompt.DARK_SKIN_KEYS if male else depth == "dark"
    colour = "brown-skinned " if male and depth == "brown" else "dark-skinned " if dark else ""
    who = f"{colour}{'male' if male else 'female'} soccer manager"
    if age is not None:
        introduction = man_prompt.realism_subject(who, realism, age=age, headshot=headshot)
    else:
        prefix = "Unretouched team ID headshot" if headshot else "Unretouched team ID"
        introduction = f"{prefix}: {realism_build(realism)} {who}."
    frame = (
        "Head and shoulders, centred and facing the camera."
        if headshot
        else shot.sentence_words(pronoun)
        if shot
        else "The frame includes the upper body."
    )
    facial_hair = (
        (man_traits.drawn(subject, age).facial_hair if age is not None else subject.facial_hair)
        if male
        else "none"
    )
    structure = realism_structure_sentence(
        realism, male=male, age=age if age is not None else 0, facial_hair=facial_hair
    )
    positive = " ".join(
        s
        for s in (
            introduction,
            f"{pronoun} wears {outfit.removesuffix('.')}, fully clothed."
            if outfit
            else "Fully clothed.",
            frame,
            appearance
            if not appearance or appearance.endswith((".", "!", "?"))
            else appearance + ".",
            structure,
            "Her face has bare skin with no makeup." if not male else "",
            f"A plain grey studio background, {man_prompt.REALISM_LIGHTING}.",
            man_prompt.ONLY_PERSON if male else woman_photo.ONLY_PERSON,
        )
        if s
    )
    negative = ""
    if model.negative:
        young = age is not None and age < man_prompt.ADULT_FROM_AGE
        bans = prompt.banned_trait_terms(banned_traits, male=male)
        if male:
            negative = man_prompt.photo_negative(
                youth=man_prompt.BOY_NEGATIVE if young else "",
                dark=dark,
                wear=prompt.STAFF_NEGATIVE,
                bans=bans,
                anti_beauty=man_prompt.MAN_ANTI_BEAUTY,
            )
        else:
            negative = woman_photo.photo_negative(
                young=young,
                dark=dark,
                wear=prompt.STAFF_NEGATIVE,
                bans=bans,
                anti_beauty=woman_photo.WOMAN_ANTI_BEAUTY,
            )
    return prompt.Prompt(positive, negative)
