"""Identity-first Z-Image-Turbo portrait and Studio recipes."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass, replace
from types import MappingProxyType

from kitshot.core import man_prompt, man_traits, woman_photo, zimage_match
from kitshot.core.body import DEFAULT_BODY, BodyThresholds
from kitshot.core.face_structure import FaceRealism, resolve_face_realism
from kitshot.core.hair_catalog import (
    BARE_HAIRLINES,
    BASE_CUTS,
    FULL_SILHOUETTE_CUTS,
    HAIR_DETAILS,
    HAIR_FRINGES,
    hair_texture,
)
from kitshot.core.man_traits import ManSheet
from kitshot.core.prompt import (
    Prompt,
    Wear,
    drawn_appearance,
    drawn_eye_shape,
    drawn_mark,
    effective_eye_shape,
    effective_hair_detail,
    eye_feature_words,
    grounded_features,
    resolved_pose,
    role_words,
)
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import MAN, WOMAN, MyClubSettings, StyleSettings
from kitshot.core.shoot import DEFAULT_BACKDROP, Backdrop, KitLook, Pose, ResolvedShot, shot_crop
from kitshot.core.swatch import expanded_hair_shade, skin_key, skin_shade, swatch_by_id
from kitshot.core.traits import (
    EXPRESSION_V2,
    Appearance,
    CharacterSheet,
    effective_palette_mode,
    visible_glasses,
)
from kitshot.core.wardrobe import Outfit
from kitshot.core.zimage_anatomy import (
    AnatomySelection,
    BodyResolution,
    age_maturity_skin_sentence,
    derive_female_look,
    documentary_descriptor,
    ears_visible,
    join_oxford,
    resolve_zimage_body,
    seamless_backdrop_sentence,
    select_combinatorial_anatomy,
    select_editorial_lighting,
)
from kitshot.core.zimage_kit import (
    kit_clothes_sentence,
    outfit_clothes_and_prop,
    wardrobe_posture_shot,
)

PROMPT_RECIPE = "zimage_v2"


@dataclass(frozen=True, slots=True)
class ResolvedAppearance:
    """One Z-Image appearance choice shared by prompt text and render provenance."""

    realism: FaceRealism
    body: BodyResolution
    anatomy: AnatomySelection
    look: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "anatomy", replace(self.anatomy, axes=MappingProxyType(dict(self.anatomy.axes)))
        )


def _cohesive_hair_sentence(
    appearance: Appearance,
    *,
    pronoun: str,
    poss: str,
    male: bool,
    banned: Collection[str],
    grey_override: str | None = None,
    greying_temples: bool = False,
    facial_hair_phrase: str = "",
    grooming_nuance: str = "",
) -> str:
    """Bind hair colour, accent placement, cut, texture, fringe, greying & facial hair cohesively."""
    drawn_app = drawn_appearance(appearance, photo=True, male=male)
    if drawn_app.base_cut == "bald":
        base = f"{pronoun} has a clean-shaven head"
        if facial_hair_phrase and facial_hair_phrase != "no facial hair":
            return f"{base} and {facial_hair_phrase}."
        if facial_hair_phrase == "no facial hair":
            return f"{base} and a clean-shaven face."
        return f"{base}."

    cut_words = BASE_CUTS[drawn_app.base_cut].words.photo
    texture_words = hair_texture(drawn_app.texture).photo
    fringe_words = (
        ""
        if drawn_app.base_cut in FULL_SILHOUETTE_CUTS and drawn_app.fringe in BARE_HAIRLINES
        else HAIR_FRINGES[drawn_app.fringe].photo
    )
    detail = effective_hair_detail(drawn_app, banned)
    detail_words = HAIR_DETAILS[detail].photo if detail != "none" else ""

    # Hair colour phrase without redundant "in the studio light".
    swatch = swatch_by_id(drawn_app.swatch_id, revision=drawn_app.palette_revision)
    shade = expanded_hair_shade(swatch.shade, photo=True, free=appearance.palette_mode == "free")
    accent = expanded_hair_shade(
        swatch.accent or "", photo=True, free=appearance.palette_mode == "free"
    )
    accent_clause = ""
    if grey_override:
        colour_phrase = "grey"
    elif swatch.placement is None:
        raw = swatch.photo
        if raw.startswith("The hair appears ") and raw.endswith(" in the studio light."):
            colour_phrase = raw.removeprefix("The hair appears ").removesuffix(
                " in the studio light."
            )
        elif raw.startswith("Natural roots show where the strands have been dyed "):
            dyed = raw.removeprefix(
                "Natural roots show where the strands have been dyed "
            ).removesuffix(".")
            colour_phrase = f"{dyed}-dyed"
            accent_clause = "visible natural roots"
        else:
            colour_phrase = shade
    else:
        colour_phrase = shade
        if swatch.placement == "inner":
            accent_clause = f"a subtle {accent} underlayer beneath the outer strands"
        elif swatch.placement == "streak":
            accent_clause = f"fine {accent} highlights woven through"
        elif swatch.placement == "tip":
            accent_clause = f"a gradual blend into {accent} tips"
        elif swatch.placement == "split":
            accent_clause = (
                f"{shade} dye on the left and {accent} dye on the right beneath natural roots"
            )
            colour_phrase = ""

    # Handle shades containing "with" (e.g. "dark with a midnight-blue cast") grammatically.
    if not colour_phrase:
        hair_subject = f"{poss} hair"
    elif " with " in colour_phrase:
        lead, _, tail = colour_phrase.partition(" with ")
        hair_subject = f"{poss} {lead} hair with {tail}"
    else:
        hair_subject = f"{poss} {colour_phrase} hair"

    if greying_temples and not grey_override:
        hair_subject += ", greying naturally at the temples,"

    traits = [
        p for p in (texture_words, fringe_words, detail_words, accent_clause, grooming_nuance) if p
    ]
    if cut_words.startswith("loose hair "):
        styled = f"{hair_subject} hangs loose, {cut_words.removeprefix('loose hair ')}"
    elif cut_words.startswith("long straight hair "):
        styled = (
            f"{hair_subject} is long and straight {cut_words.removeprefix('long straight hair ')}"
        )
    elif cut_words.startswith("long hair "):
        styled = f"{hair_subject} is long, {cut_words.removeprefix('long hair ')}"
    elif cut_words.startswith("hair "):
        styled = f"{hair_subject} is {cut_words.removeprefix('hair ')}"
    elif cut_words.startswith(("a ", "an ", "one ", "two ")):
        styled = f"{hair_subject} is styled in {cut_words}"
    else:
        styled = f"{hair_subject} is arranged with {cut_words}"
    if traits:
        styled += f", featuring {join_oxford(traits)}"
    if male and facial_hair_phrase:
        if facial_hair_phrase == "no facial hair":
            styled += ", and he is clean-shaven"
        else:
            styled += f", paired with {facial_hair_phrase}"
    return f"{styled}."


def _cohesive_eye_phrase(
    appearance: Appearance,
    *,
    base_seed: int,
    my_club: MyClubSettings | None,
    male: bool,
) -> str:
    shape = effective_eye_shape(appearance.eye_shape, base_seed, my_club)
    grounded = grounded_features(photo=True, male=male, mode=appearance.palette_mode)
    words = eye_feature_words(appearance, shape=shape, tags=False, photo=True, grounded=grounded)
    shape_words = words["eye_shape"]
    extras = []
    if appearance.eye_secondary is not None:
        base = (
            f"heterochromatic eyes, the left iris {words['eye_primary']} and "
            f"the right iris {words['eye_secondary']}"
        )
        extras.append(shape_words if shape != "round" else "naturally rounded shapes")
    else:
        colour = words["eye_primary"]
        shape_prefix = "naturally rounded " if shape == "round" else ""
        if " with " in colour:
            lead, _, undertone = colour.partition(" with ")
            base = f"{shape_prefix}{lead} eyes"
            extras.append(undertone)
        else:
            base = f"{shape_prefix}{colour} eyes"
        if shape != "round":
            extras.append(shape_words)
        if appearance.eye_intensity:
            extras.append(f"{appearance.eye_intensity} pigmentation")

    for axis in ("sanpaku", "iris_effect", "pupil_shape"):
        if axis == "iris_effect" and appearance.iris_effect == "heterochromia":
            continue
        if axis in words:
            extras.append(words[axis])
    return f"{base}, with {join_oxford(extras)}" if extras else base


def _framing_and_posture_clauses(
    shot: ResolvedShot, *, pronoun: str, poss: str, expression_phrase: str = ""
) -> tuple[str, str]:
    """Return cohesive `(framing_clause, posture_sentence)` matching `shot`."""
    crop_map = {
        "face": "framed from the head and shoulders, centred",
        "bust": "framed from mid-chest up",
        "upper": (
            "framed standing from the upper body down to the waist"
            if shot.standing
            else "framed standing from the upper torso and elbows up"
        ),
        "waist": "framed from the waist up with room for the hands",
    }
    orient_map = {
        "front": "facing the camera squarely",
        "three_quarter": "standing with shoulders turned at a shallow three-quarter angle",
        "slight_left": "turned slightly left with shoulders almost square to the camera",
        "slight_right": "turned slightly right with shoulders almost square to the camera",
        "look_back": "torso turned away while looking back over the near shoulder",
    }
    elev_map = {
        "eye": "at eye level",
        "above": "from slightly above eye level",
        "below": "from just a touch below eye level",
    }
    gaze = {
        "viewer": "eyes meeting the lens",
        "side": "eyes glancing just off camera",
        "away": "gaze turned toward a point beside the photographer",
    }[shot.gaze]
    if expression_phrase:
        gaze += f" with {expression_phrase}"
    framing = (
        f"{crop_map[shot.crop]}, {orient_map[shot.orientation]}, {elev_map[shot.elevation]}, {gaze}"
    )
    posture_bits: list[str] = []
    if shot.lean == "forward":
        posture_bits.append(f"{poss} upper body leans slightly toward the camera.")
    if shot.tilt == "head_tilt":
        posture_bits.append(f"{poss} head tilts subtly to one side.")
    # The gesture is the last sentence when active props are excluded.
    if shot.gesture != "none":
        raw = shot.sentence_words(pronoun.lower(), include_prop=False)
        preceding = replace(shot, gesture="none").sentence_words(
            pronoun.lower(), include_prop=False
        )
        posture_bits.append(raw.removeprefix(preceding).strip())
    return framing, " ".join(posture_bits)


def _editorial_medium_opener(wear: Wear, *, headshot: bool, realistic: bool) -> str:
    if isinstance(wear, Outfit):
        if wear.role in AGENT_ROLES:
            kind = "editorial executive"
        elif wear.role == "journalist":
            kind = "editorial press"
        else:
            kind = "editorial club staff"
    else:
        kind = "editorial club media-day"
    shot_noun = "headshot photograph" if headshot else "portrait photograph"
    prefix = "An unretouched" if realistic else "An"
    return f"{prefix} {kind} {shot_noun}"


def resolve_identity(
    subject: CharacterSheet | ManSheet,
    *,
    age: int | None,
    realism: FaceRealism,
    body_resolution: BodyResolution,
    look: str | None = None,
) -> AnatomySelection:
    """Select the same anatomy used by both the narrative and render provenance."""
    male = isinstance(subject, ManSheet)
    facial = _facial_hair(subject, age)
    appearance = subject.appearance
    visible = (
        ears_visible(drawn_appearance(appearance, photo=True, male=male).base_cut)
        if appearance
        else subject.hair_style not in {"long", "bob", "medium", "medium wavy", "medium curly"}
    )
    return select_combinatorial_anatomy(
        subject.base_seed,
        male=male,
        age=age,
        realism=realism,
        facial_hair=facial,
        body_bias=body_resolution.anatomy_bias,
        ears_visible=visible,
        look=look,
    )


def _facial_hair(subject: CharacterSheet | ManSheet, age: int | None) -> str:
    if isinstance(subject, ManSheet):
        return (
            man_traits.drawn(subject, age).facial_hair if age is not None else subject.facial_hair
        )
    return "none"


def portrait_anatomy(
    subject: CharacterSheet | ManSheet,
    sheet: CharacterSheet,
    *,
    age: int | None,
    realism: FaceRealism,
    is_player: bool,
    height_cm: int | None = None,
    strength: int | None = None,
    banned_traits: Collection[str] = (),
    body: BodyThresholds = DEFAULT_BODY,
    nation: int | None = None,
    look: str | None = None,
) -> tuple[BodyResolution, AnatomySelection]:
    resolution = resolve_zimage_body(
        base_seed=subject.base_seed,
        male=isinstance(subject, ManSheet),
        age=age,
        realism=realism,
        height_cm=height_cm,
        strength=strength,
        sheet_height=sheet.height,
        sheet_build=sheet.build,
        banned_traits=banned_traits,
        is_player=is_player,
        body=body,
    )
    return resolution, resolve_identity(
        subject,
        age=age,
        realism=realism,
        body_resolution=resolution,
        look=look if look is not None else _regional_look(subject, nation),
    )


def studio_anatomy(
    subject: CharacterSheet | ManSheet,
    age: int | None,
    realism: FaceRealism,
    *,
    nation: int | None = None,
    look: str | None = None,
) -> AnatomySelection:
    return resolve_identity(
        subject,
        age=age,
        realism=realism,
        body_resolution=BodyResolution("average", "average", "", "neutral"),
        look=look if look is not None else _regional_look(subject, nation),
    )


def _regional_look(subject: CharacterSheet | ManSheet, nation: int | None) -> str:
    if isinstance(subject, ManSheet):
        return subject.look
    if nation is None and subject.companion_inputs is not None:
        nation = subject.companion_inputs.nation
    return derive_female_look(
        subject.base_seed,
        nation,
        skin_step=subject.skin_step,
        palette_mode=effective_palette_mode(subject),
    )


def resolve_portrait_appearance(
    subject: CharacterSheet | ManSheet,
    sheet: CharacterSheet,
    *,
    age: int,
    face_realism: str,
    is_player: bool,
    height_cm: int | None = None,
    strength: int | None = None,
    banned_traits: Collection[str] = (),
    body: BodyThresholds = DEFAULT_BODY,
    nation: int | None = None,
) -> ResolvedAppearance:
    realism = resolve_face_realism(
        subject.base_seed,
        mode=face_realism,
        appearance_schema=subject.appearance_schema,
        photo=True,
    )
    look = _regional_look(subject, nation)
    resolution, anatomy = portrait_anatomy(
        subject,
        sheet,
        age=age,
        realism=realism,
        is_player=is_player,
        height_cm=height_cm,
        strength=strength,
        banned_traits=banned_traits,
        body=body,
        nation=nation,
        look=look,
    )
    return ResolvedAppearance(realism, resolution, anatomy, look)


def resolve_studio_appearance(
    subject: CharacterSheet | ManSheet,
    age: int | None,
    face_realism: str,
    *,
    nation: int | None = None,
) -> ResolvedAppearance:
    realism = resolve_face_realism(
        subject.base_seed,
        mode=face_realism,
        appearance_schema=subject.appearance_schema,
        photo=True,
    )
    look = _regional_look(subject, nation)
    anatomy = studio_anatomy(subject, age, realism, nation=nation, look=look)
    return ResolvedAppearance(
        realism, BodyResolution("average", "average", "", "neutral"), anatomy, look
    )


def _face_and_hair(
    subject: CharacterSheet | ManSheet,
    age: int | None,
    realism: FaceRealism,
    anatomy: AnatomySelection,
    *,
    staff: bool,
    my_club: MyClubSettings | None,
) -> tuple[str, str]:
    male = isinstance(subject, ManSheet)
    pronoun, poss = ("He", "His") if male else ("She", "Her")
    banned = my_club.banned_traits if my_club else ()
    app = subject.appearance
    skin = (
        skin_shade(subject.skin_step, mode=effective_palette_mode(subject))
        if subject.skin_step is not None
        else man_traits.SKIN[subject.skin].photo
        if male
        else woman_photo.SKIN[subject.skin]
    )
    mark = (
        "" if male else woman_photo.MARK[drawn_mark(subject, photo=True, banned=frozenset(banned))]
    )
    facial = man_traits.FACIAL_HAIR[_facial_hair(subject, age)].photo if male else ""
    now = man_traits.drawn(subject, age) if male and age is not None else None
    if app:
        eyes = _cohesive_eye_phrase(app, base_seed=subject.base_seed, my_club=my_club, male=male)
        hair = _cohesive_hair_sentence(
            app,
            pronoun=pronoun,
            poss=poss,
            male=male,
            banned=banned,
            grey_override=man_prompt.grey_hair_override(subject, age) if male else None,
            greying_temples=bool(now and now.greying),
            facial_hair_phrase=facial,
            grooming_nuance=anatomy.grooming_nuance,
        )
    elif male:
        colour = (
            (now.hair_shade or now.hair_colour)
            if now
            else subject.hair_shade or subject.hair_colour
        )
        cut = man_traits.HAIR_STYLE[subject.hair_style].photo.format(c=colour)
        eyes = f"{man_traits.EYE_COLOUR[subject.eye_colour].photo} eyes"
        if now and now.greying:
            cut += ", going grey at the temples"
        hair = f"He has {cut}, {facial}."
    else:
        colour = subject.hair_shade or subject.hair_colour
        cut = woman_photo.HAIR_STYLE[subject.hair_style].format(c=colour)
        eyes = f"{woman_photo.EYE_SHAPE[drawn_eye_shape(subject, my_club)]} {subject.eye_colour} eyes".strip()
        hair = f"She has {cut} with {woman_photo.FRINGE[subject.fringe]}."
        if subject.accessory not in {"none", "glasses", *banned}:
            hair += " " + woman_photo.ACCESSORY[subject.accessory]
    face = " ".join(
        filter(
            None,
            (
                age_maturity_skin_sentence(
                    age, poss=poss, realistic=realism.active, skin_desc=skin, mark_phrase=mark
                ),
                f"{pronoun} has {eyes}.",
                f"{poss} facial features include {join_oxford(anatomy.cues)}.",
                "Her face shows completely bare, unretouched skin with no makeup."
                if not male and realism.active
                else "",
            ),
        )
    )
    if visible_glasses(subject, staff=staff, banned_traits=banned):
        hair += f" {pronoun} wears glasses."
    return face, hair


def portrait_prompt(
    gender: str,
    *,
    sheet: CharacterSheet,
    man: ManSheet | None,
    age: int | None,
    wear: Wear,
    pose: str | Pose | ResolvedShot,
    backdrop: Backdrop,
    my_club: MyClubSettings | None = None,
    framing: str = "face",
    image_version: int = 1,
    shot: ResolvedShot | None = None,
    face_realism: str = "standard",
    height_cm: int | None = None,
    strength: int | None = None,
    nation: int | None = None,
    body: BodyThresholds = DEFAULT_BODY,
    resolved_appearance: ResolvedAppearance | None = None,
    prompt_mode: str = "studio",
) -> Prompt | None:
    if prompt_mode not in ("studio", "gunzo"):
        raise ValueError(f"unknown Z-Image prompt mode {prompt_mode!r}")
    if gender == MAN and man is None:
        raise ValueError("a picture of a man needs his sheet")
    if gender not in (MAN, WOMAN):
        raise ValueError(f"no gender called {gender!r}")
    if age is None:
        return None
    male = gender == MAN
    subject = man if male else sheet
    assert subject is not None
    pronoun, poss = ("He", "His") if male else ("She", "Her")
    banned = my_club.banned_traits if my_club else ()
    staff = isinstance(wear, Outfit)
    resolved = resolved_appearance or resolve_portrait_appearance(
        subject,
        sheet,
        age=age,
        face_realism=face_realism,
        is_player=not staff,
        height_cm=height_cm,
        strength=strength,
        banned_traits=banned,
        body=body,
        nation=nation,
    )
    realism, resolution, anatomy = resolved.realism, resolved.body, resolved.anatomy
    shot = resolved_pose(
        pose,
        shot,
        sheet=subject,
        wear=wear,
        framing=framing,
        image_version=image_version,
        my_club=my_club,
        compose=True,
    )
    assert shot is not None
    if "glasses" in banned and shot.gesture == "adjust_glasses":
        shot = replace(shot, gesture="none")
    role = (
        role_words(wear)
        if male
        else f"{'girl' if age < man_prompt.ADULT_FROM_AGE else 'woman'}, a female {role_words(wear)}"
    )
    depth = (
        skin_key(subject.skin_step, male=male, mode=effective_palette_mode(subject))
        if subject.skin_step is not None
        else subject.skin
    )
    dark = depth in man_prompt.DARK_SKIN_KEYS if male else depth == "dark"
    skin_prefix = ("brown-skinned" if male and depth == "brown" else "dark-skinned") if dark else ""
    descriptors = " ".join(
        filter(
            None,
            (
                resolution.opener_phrase,
                documentary_descriptor(realism, male=male, age=age),
                skin_prefix,
                man_traits.LOOKS[resolved.look].words,
                "male" if male else "",
                role,
            ),
        )
    )
    if prompt_mode == "gunzo" and not isinstance(wear, Outfit):
        wear = zimage_match.match_kit_look(wear)
        moment = zimage_match.select_match_moment(subject.base_seed, image_version)
        scene = zimage_match.select_stadium_lighting(subject.base_seed, image_version)
        prefix = "An unretouched" if realism.active else "A"
        intro = (
            f"{prefix} candid match-action photograph of {man_prompt.age_phrase(age)} "
            f"{descriptors}, {moment}, {zimage_match.MATCH_FRAMING}."
        )
        clothes = kit_clothes_sentence(wear, ResolvedShot("upper"))
        prop, posture = "", ""
        backdrop_sentence = f"Captured with {zimage_match.MATCH_OPTICS}, {scene}."
    else:
        expression = (
            EXPRESSION_V2[subject.appearance.expression].photo
            if subject.appearance
            else man_traits.EXPRESSION[subject.expression].photo
        )
        if isinstance(wear, Outfit):
            clothes, prop = outfit_clothes_and_prop(wear, shot, woman=not male)
            posture_shot = wardrobe_posture_shot(wear, shot)
        else:
            clothes, prop = kit_clothes_sentence(wear, shot), ""
            posture_shot = shot
        frame, posture = _framing_and_posture_clauses(
            posture_shot, pronoun=pronoun, poss=poss, expression_phrase=expression
        )
        intro = f"{_editorial_medium_opener(wear, headshot=shot.crop == 'face', realistic=realism.active)} of {man_prompt.age_phrase(age)} {descriptors}, {frame}."
        role_key = (
            wear.role
            if isinstance(wear, Outfit)
            else "keeper"
            if (wear.kit if isinstance(wear, KitLook) else wear).goalkeeper
            else "player"
        )
        _, light = select_editorial_lighting(subject.base_seed, image_version, role=role_key)
        background = (
            zimage_match.WHITE_STUDIO_BACKDROP
            if prompt_mode == "gunzo"
            else seamless_backdrop_sentence(backdrop)
        )
        backdrop_sentence = f"{background}, {light}."
    face, hair = _face_and_hair(subject, age, realism, anatomy, staff=staff, my_club=my_club)
    return Prompt(
        " ".join(
            filter(
                None,
                (
                    intro,
                    face,
                    hair,
                    _wardrobe_sentence(pronoun, clothes),
                    prop,
                    posture,
                    backdrop_sentence,
                    f"{pronoun} is the only person in the picture.",
                ),
            )
        ),
        "",
    )


def _wardrobe_sentence(pronoun: str, text: str) -> str:
    """Keep user text intact, including final punctuation."""
    if not text:
        return "Fully clothed."
    if text.rstrip().endswith((".", "!", "?")):
        return f"{pronoun} wears {text} {pronoun} is fully clothed."
    return f"{pronoun} wears {text}, fully clothed."


def assemble_manager(
    style: StyleSettings,
    gender: str,
    appearance_prompt: str,
    outfit_prompt: str,
    *,
    shot: ResolvedShot | None = None,
    automatic_subject: CharacterSheet | ManSheet | None = None,
    age: int | None = None,
    banned_traits: Collection[str] = (),
    image_version: int = 1,
    nation: int | None = None,
    my_club: MyClubSettings | None = None,
    resolved_appearance: ResolvedAppearance | None = None,
) -> Prompt:
    if gender not in (MAN, WOMAN):
        raise ValueError(f"no gender called {gender!r}")
    male = gender == MAN
    pronoun, poss = ("He", "His") if male else ("She", "Her")
    subject = automatic_subject
    seed = subject.base_seed if subject else 0
    shot = shot or ResolvedShot(
        shot_crop(seed, image_version, framing=style.framing, role="manager")
    )
    frame, posture = _framing_and_posture_clauses(shot, pronoun=pronoun, poss=poss)
    noun = "headshot photograph" if shot.crop == "face" else "portrait photograph"
    role = f"{'male' if male else 'female'} soccer manager"
    if subject is None:
        intro = f"An editorial club studio {noun} of a {role}, {frame}."
        face = appearance_prompt
        if face and not face.rstrip().endswith((".", "!", "?")):
            face += "."
        hair = ""
        _, light = select_editorial_lighting(0, 1, role="manager")
    else:
        resolved = resolved_appearance or resolve_studio_appearance(
            subject, age, style.face_realism, nation=nation
        )
        realism, anatomy = resolved.realism, resolved.anatomy
        descriptors = " ".join(
            filter(
                None,
                (
                    documentary_descriptor(realism, male=male, age=age),
                    man_traits.LOOKS[resolved.look].words,
                    role,
                ),
            )
        )
        age_words = man_prompt.age_phrase(age) if age is not None else "a"
        prefix = "An unretouched" if realism.active else "An"
        intro = f"{prefix} editorial club manager {noun} of {age_words} {descriptors}, {frame}."
        face, hair = _face_and_hair(
            subject,
            age,
            realism,
            anatomy,
            staff=True,
            my_club=my_club or MyClubSettings(banned_traits=frozenset(banned_traits)),
        )
        _, light = select_editorial_lighting(seed, image_version, role="manager")
    return Prompt(
        " ".join(
            filter(
                None,
                (
                    intro,
                    face,
                    hair,
                    _wardrobe_sentence(pronoun, outfit_prompt),
                    posture,
                    f"{seamless_backdrop_sentence(DEFAULT_BACKDROP)}, {light}.",
                    f"{pronoun} is the only person in the picture.",
                ),
            )
        ),
        "",
    )
