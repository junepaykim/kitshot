"""Editable human-manager prompt fields and the exact model input shared with the studio."""

from kitshot.core import man_prompt, man_traits, prompt, woman_photo
from kitshot.core.fm_palette import fm_hair_shade
from kitshot.core.kit_values import COLOURS, Kit
from kitshot.core.manager_studio import GENDERS, StudioSettings, fill_colours, normalize_prompt
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import IMAGE_MODELS, StyleSettings
from kitshot.core.swatch import skin_shade
from kitshot.core.traits import CharacterSheet, derive_seed, sample_sheet
from kitshot.core.wardrobe import outfit_for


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
) -> str:
    """Use save facts where known, and the selected face's sheet for other suggestions."""
    age_words = f"{age} years old" if age is not None else ""
    skin = skin_shade(fm_skin_tone) if fm_skin_tone is not None and 0 <= fm_skin_tone < 20 else ""
    hair = fm_hair_shade(fm_hair_colour)
    if gender == "man":
        man = man or man_traits.sample_man_sheet(career_key, uid, version, nation=nation)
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
        if not skin:
            skin = (
                skin_shade(man.fm_skin_tone)
                if man.fm_skin_tone is not None
                else man_traits.SKIN[man.skin].photo
            )
        facial = now.facial_hair if now else man.facial_hair
        features = (
            man_traits.LOOKS[man.look].words,
            f"{skin} skin",
            hair_words,
            man_traits.FACIAL_HAIR[facial].photo,
            f"{man.eye_colour} eyes",
            "glasses" if man.glasses else "",
        )
    elif gender == "woman":
        sheet = sheet or sample_sheet(career_key, uid, version, manager=True)
        if not skin:
            skin = (
                skin_shade(sheet.skin_tone)
                if sheet.skin_tone is not None
                else woman_photo.SKIN[sheet.skin]
            )
        features = (
            f"{skin} skin",
            woman_photo.HAIR_STYLE[sheet.hair_style].format(
                c=hair or sheet.hair_shade or sheet.hair_colour
            ),
            woman_photo.FRINGE[sheet.fringe],
            f"{sheet.eye_colour} eyes",
        )
    else:
        raise ValueError(f"unknown manager gender {gender!r}")
    return ", ".join(s for s in (age_words, *features) if s)


NEUTRAL_KIT = Kit(shirt=("navy",))


def resolve_outfit(text: str, home: Kit) -> str:
    primary = COLOURS[home.shirt[0]].words
    accent = home.trim or next((c for c in home.shirt if c != home.shirt[0]), home.shirt[0])
    return normalize_prompt(fill_colours(text, primary, COLOURS[accent].words))


def auto_outfit(home: Kit, career_key: str, uid: int, age: int | None) -> str:
    seed = derive_seed("seed", career_key, uid, 1)
    outfit = outfit_for(home, HUMAN_MANAGER_JOB, age, seed, 1)
    return man_prompt.outfit_sentence(outfit, headshot=True)


def effective_outfit(
    studio: StudioSettings, home: Kit, career_key: str, uid: int, age: int | None
) -> str:
    # An old single-field form used an empty outfit to request the automatic wardrobe.
    if studio.appearance_prompt is None and not studio.outfit_prompt:
        return auto_outfit(home, career_key, uid, age)
    return resolve_outfit(studio.outfit_prompt, home)


def assemble(
    style: StyleSettings,
    gender: str,
    appearance_prompt: str,
    outfit_prompt: str,
) -> prompt.Prompt:
    """Only the two visible fields describe the manager's looks and outfit."""
    if gender not in GENDERS:
        raise ValueError(f"unknown manager gender {gender!r}")
    man = gender == "man"
    appearance, outfit = normalize_prompt(appearance_prompt), normalize_prompt(outfit_prompt)
    model = IMAGE_MODELS[style.model]
    headshot = style.framing == "face"
    if model.photo:
        subject = "male" if man else "female"
        frame = "head and shoulders" if headshot else "upper body"
        pronoun = "He" if man else "She"
        positive = " ".join(
            s
            for s in (
                (
                    f"Professional studio photograph of a {subject} football manager, {frame}, "
                    "centred and facing the camera."
                ),
                appearance
                if not appearance or appearance.endswith((".", "!", "?"))
                else appearance + ".",
                f"{pronoun} wears {outfit.removesuffix('.')}, fully clothed."
                if outfit
                else "Fully clothed.",
                f"A plain grey studio background, {man_prompt.LIGHTING}.",
                man_prompt.ONLY_PERSON if man else woman_photo.ONLY_PERSON,
            )
            if s
        )
        content = (
            man_prompt.PHOTO_CONTENT_NEGATIVE if man else woman_photo.PHOTO_WOMAN_CONTENT_NEGATIVE
        )
        negative = (content, man_prompt.PHOTO_COMPOSITION_NEGATIVE, man_prompt.PHOTO_STYLE_NEGATIVE)
    else:
        positive = ", ".join(
            s
            for s in (
                man_prompt.MAN_SUBJECT if man else prompt.SUBJECT,
                prompt.RATING,
                appearance,
                outfit,
                prompt.HEADSHOT if headshot else "upper body, looking at viewer",
                "plain grey studio background",
                prompt.STAFF_POSITIVE,
                prompt.QUALITY,
            )
            if s
        )
        negative = (
            prompt.CONTENT_NEGATIVE,
            man_prompt.MAN_CONTENT_NEGATIVE if man else "",
            man_prompt.MAN_COMPOSITION_NEGATIVE if man else prompt.COMPOSITION_NEGATIVE,
            prompt.HEADSHOT_QUALITY_NEGATIVE if headshot else prompt.QUALITY_NEGATIVE,
        )
    terms = (*negative, prompt.STAFF_NEGATIVE)
    return prompt.Prompt(positive, ", ".join(s for s in terms if s) if model.negative else "")
