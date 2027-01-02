"""Portrait shoot/outfit setup, prompt preparation, and render metadata recording."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Collection
from dataclasses import asdict, dataclass, replace
from typing import Any

from kitshot.core import man_traits, manager_prompt, woman_photo, zimage_match, zimage_prompt
from kitshot.core.age import age_wording
from kitshot.core.face_structure import (
    FaceRealism,
    realism_structure_sentence,
    resolve_face_realism,
    structure_cues,
    structure_tags,
)
from kitshot.core.job_records import Career, Job
from kitshot.core.kit_values import HELD_PROPS, Kit, KitSource, KitTable
from kitshot.core.man_prompt import grey_hair_override
from kitshot.core.man_traits import ManSheet
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.prompt import (
    Prompt,
    Wear,
    drawn_appearance,
    effective_eye_shape,
    effective_hair_detail,
    eye_feature_words,
    eye_sentences,
    eye_tags,
    fallback_skin_tags,
    grounded_features,
    hair_colour_words,
    hair_structure_words,
    skin_tags,
)
from kitshot.core.records import AGENT_ROLES, HUMAN_MANAGER_JOB, is_first_team_manager
from kitshot.core.settings_values import (
    IMAGE_MODELS,
    RENDER_SIZES,
    ImageModel,
    MyClubSettings,
    Settings,
)
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    MEDIA_ROLE,
    Backdrop,
    KitLook,
    Pose,
    ResolvedShot,
    Shoot,
    clothes_families,
    hair_avoid_families,
    mirrored_picture,
    pick_backdrop,
    shoot_for,
    shot_crop,
    studio_shot,
)
from kitshot.core.style import kit_for_model, portrait_prompt, shoot_hair
from kitshot.core.swatch import skin_presentation, skin_shade
from kitshot.core.traits import (
    EXPRESSION_V2,
    Appearance,
    CharacterSheet,
    effective_palette_mode,
    hair_reaches_ear,
    personality_from_json,
    pick_pose,
    visible_glasses,
)
from kitshot.core.wardrobe import (
    Outfit,
    PreviousOutfit,
    media_pose,
    outfit_for,
    shot_role,
    staff_shot_for,
)
from kitshot.core.zimage_kit import directional_kit
from kitshot.persistence import jobs, sheet_store
from kitshot.persistence.image_store import ImageStore
from kitshot.pipeline.draw_files import ImageRecord
from kitshot.render.renderer import Renderer


@dataclass(frozen=True, slots=True)
class Setup:
    """What one picture shows besides the character sheet: clothes, pose and backdrop."""

    wear: Wear
    pose: str | Pose
    backdrop: Backdrop
    kit_source: KitSource
    """Where the kit's colours came from: config/kits.toml, the kit catalog, the bundled
    catalog or the fallback."""
    shot: ResolvedShot
    """The composition used for every candidate and in both prompt dialects."""
    shoot: Shoot | None = None
    """A player's shoot; None for staff."""
    requested_prop: str = "none"
    """The wardrobe prop before applying the crop."""

    def pose_text(self) -> str:
        if isinstance(self.pose, Pose):
            return self.pose.describe()
        return self.pose or "no arm pose"

    def describe(self) -> str:
        """Clothes, pose and backdrop in a few words, for logs and previews."""
        return f"{self.wear.describe()}, {self.pose_text()}, {self.backdrop.describe()} backdrop"


@dataclass(frozen=True, slots=True)
class StudioPreview:
    """Editable fields, composition and exact model input for the next Studio picture."""

    version: int
    setup: Setup
    gender: str
    appearance_defaults: dict[str, str]
    appearance_prompt: str
    outfit_prompt: str
    prompt: Prompt
    model_key: str
    realism: FaceRealism
    zimage_anatomy: zimage_prompt.AnatomySelection | None = None


@dataclass(frozen=True, slots=True)
class _PreparedPortrait:
    version: int
    wording: str | None
    setup: Setup
    my_club: MyClubSettings | None
    prompt: Prompt | None
    gender: str
    """The resolved gender recorded with the picture."""
    sheet: CharacterSheet
    man: ManSheet | None
    appearance_prompt: str | None
    outfit_prompt: str
    model_key: str
    face_realism: str
    realism: FaceRealism
    zimage_anatomy: zimage_prompt.AnatomySelection | None = None

    prompt_mode: str = "studio"

    def pose_text(self) -> str:
        if self.prompt_mode == "match":
            subject = self.man if self.gender == "man" and self.man is not None else self.sheet
            return zimage_match.select_match_moment(subject.base_seed, self.version)
        return self.setup.pose_text()

    def backdrop_text(self) -> str:
        if self.prompt_mode == "match":
            subject = self.man if self.gender == "man" and self.man is not None else self.sheet
            return zimage_match.select_stadium_lighting(subject.base_seed, self.version)
        return self.setup.backdrop.describe()

    def render_context(self, settings: Settings, job: Job) -> dict[str, Any]:
        """Record the assigned identity separately from this picture's actual directions."""
        style = settings.style
        model = IMAGE_MODELS[self.model_key]
        shot = self.setup.shot
        appearance, effective, substitutions = self._appearance_context(model, job)
        held_prop = shot.prop if shot.prop in HELD_PROPS else None
        if shot.gesture == "ball":
            held_prop = "ball"
        if self.setup.requested_prop != shot.prop:
            substitutions["prop"] = shot.prop
        return {
            **(
                {"prompt_recipe": zimage_prompt.PROMPT_RECIPE}
                if self.model_key == "zimage_turbo"
                else {}
            ),
            **(
                {"card_style": "classic", "prompt_mode": self.prompt_mode, "crop_box": None}
                if settings.picture.background == "gunzo"
                else {}
            ),
            "mirrored": self.mirrored(),
            "face_realism": self.face_realism,
            "requested": {
                "framing": style.framing,
                "palette_mode": style.palette_mode,
                "face_realism": self.face_realism,
                "prop": self.setup.requested_prop,
                "gender": job.gender_override
                or (style.staff_gender if job.staff or job.media_role else style.player_gender),
            },
            "role": self.setup.wear.role if isinstance(self.setup.wear, Outfit) else shot.role,
            "gender": self.gender,
            "capabilities": {
                "model": self.model_key,
                "dialect": model.dialect,
                "photo": model.photo,
                "reference": model.reference,
                "negative": model.negative,
            },
            "shot": {
                **shot.context(),
                "look_back": shot.orientation == "look_back",
                "held_prop": held_prop,
            },
            "appearance": appearance,
            "effective": effective,
            "substitutions": substitutions,
        }

    def mirrored(self) -> bool:
        """Whether the final picture is flipped left to right (shoot.mirrored_picture).

        Never a picture whose sides matter: two eye colours or a diagonal sash."""
        subject = self.man if self.gender == "man" and self.man is not None else self.sheet
        identity = subject.appearance
        wear = self.setup.wear
        kit = wear.kit if isinstance(wear, KitLook) else wear if isinstance(wear, Kit) else None
        directional = (identity is not None and identity.iris_effect == "heterochromia") or (
            kit is not None
            and (
                directional_kit(kit)
                if self.model_key == "zimage_turbo" or kit.pack_shirt
                else kit.pattern == "sash"
            )
        )
        return mirrored_picture(
            self.sheet.base_seed, self.version, model=self.model_key, directional=directional
        )

    def _appearance_context(
        self, model: ImageModel, job: Job
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        subject = self.man if self.gender == "man" and self.man is not None else self.sheet
        mode = effective_palette_mode(subject)
        appearance = (
            asdict(subject.appearance)
            if subject.appearance
            else {
                "appearance_schema": 1,
                "palette_mode": mode,
                "palette_revision": None,
                "swatch_id": None,
                "skin_step": subject.skin_step,
                "source_hair_code": None,
                "source_skin_code": None,
                "hair_origin": None,
                "skin_origin": None,
            }
        )
        if self.appearance_prompt is not None:
            # Studio's fields are authoritative; only automatic appearances add realism cues.
            effective: dict[str, Any] = {
                "appearance_prompt": self.appearance_prompt,
                "outfit_prompt": self.outfit_prompt,
            }
            if self.zimage_anatomy is not None:
                effective.update(self._zimage_structure())
            elif self.realism.active:
                effective.update(self._realism_context(subject, job.age))
            return appearance, effective, {}
        effective = {"skin": _rendered_skin(subject, model)}
        identity = subject.appearance
        if identity is None:
            if self.zimage_anatomy is not None:
                effective.update(self._zimage_structure())
            return appearance, effective, {}

        male = isinstance(subject, ManSheet)
        banned = self.my_club.banned_traits if self.my_club else ()
        grounded = grounded_features(photo=model.photo, male=male, mode=mode)
        shape = effective_eye_shape(identity.eye_shape, subject.base_seed, self.my_club)
        grey = grey_hair_override(subject, job.age) if male else None
        hair, hair_changes = _rendered_hair(
            identity, model, grounded, banned, grey, male=male, base_seed=subject.base_seed
        )
        eyes, eye_changes = _rendered_eyes(identity, model, grounded, shape)
        expression = EXPRESSION_V2[identity.expression]
        effective.update(
            hair,
            **eyes,
            grounded_features=grounded,
            expression=(
                expression.tag
                if model.dialect == "tags"
                else expression.photo
                if model.photo
                else expression.illustration
            ),
        )
        substitutions = {**hair_changes, **eye_changes}

        glasses = visible_glasses(
            subject,
            staff=job.staff,
            media=bool(job.media_role),
            banned_traits=banned,
        )
        effective["glasses"] = glasses
        appearance["glasses"] = subject.glasses if male else subject.accessory == "glasses"
        if appearance["glasses"] != glasses:
            substitutions["glasses"] = glasses
        if self.zimage_anatomy is not None:
            effective.update(self._zimage_structure())
        elif self.realism.active:
            effective.update(self._realism_context(subject, job.age))
        else:
            effective["face_structure"] = _rendered_structure(subject, model, job.age, male=male)
        if male and job.age is not None:
            drawn = man_traits.drawn(subject, job.age)
            appearance["facial_hair"] = subject.facial_hair
            effective.update(facial_hair=drawn.facial_hair, greying=drawn.greying)
            if drawn.facial_hair != subject.facial_hair:
                substitutions["facial_hair"] = drawn.facial_hair
        return appearance, effective, substitutions

    def _zimage_structure(self) -> dict[str, Any]:
        anatomy = self.zimage_anatomy
        assert anatomy is not None
        return {
            **({"face_realism": asdict(self.realism)} if self.realism.active else {}),
            "face_structure": {**anatomy.axes, "words": zimage_prompt.join_oxford(anatomy.cues)},
        }

    def _realism_context(
        self, subject: CharacterSheet | ManSheet, age: int | None
    ) -> dict[str, Any]:
        male = isinstance(subject, ManSheet)
        facial_hair = (
            (man_traits.drawn(subject, age).facial_hair if age is not None else subject.facial_hair)
            if male
            else "none"
        )
        return {
            "face_realism": asdict(self.realism),
            "face_structure": {
                "words": realism_structure_sentence(
                    self.realism,
                    male=male,
                    age=age if age is not None else 0,
                    facial_hair=facial_hair,
                )
            },
        }


def _rendered_skin(subject: CharacterSheet | ManSheet, model: ImageModel) -> str:
    """Exact complexion wording for a saved FM step or the subject's own fallback."""
    tone = subject.skin_step
    mode = effective_palette_mode(subject)
    if model.dialect == "tags":
        if tone is not None:
            return skin_tags(tone, mode, photo=model.photo)[0]
        if isinstance(subject, ManSheet):
            return man_traits.SKIN[subject.skin].anime
        return fallback_skin_tags(subject)
    if tone is not None:
        if subject.appearance is not None:
            skin = skin_presentation(tone, mode=mode)
            return skin.photo if model.photo else skin.illustration
        return f"{skin_shade(tone)} skin"
    shade = (
        man_traits.SKIN[subject.skin].photo
        if isinstance(subject, ManSheet)
        else woman_photo.SKIN[subject.skin]
    )
    return f"{shade} skin"


def _rendered_structure(
    subject: CharacterSheet | ManSheet, model: ImageModel, age: int | None, *, male: bool
) -> dict[str, str]:
    """The face shape, eyebrow and nose keys the prompt wrote (face_structure.py)."""
    if model.dialect == "tags":
        return {"eyebrows": "thick"} if structure_tags(subject.base_seed, male=male) else {}
    if age is None:
        return {}
    facial_hair = man_traits.drawn(subject, age).facial_hair if male else "none"
    return structure_cues(subject.base_seed, male=male, age=age, facial_hair=facial_hair)


def _rendered_hair(
    identity: Appearance,
    model: ImageModel,
    grounded: bool,
    banned: Collection[str],
    grey: str | None,
    *,
    male: bool,
    base_seed: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tags = model.dialect == "tags"
    colour = hair_colour_words(identity, tags=tags, photo=model.photo, colour=grey)
    axes = ("base_cut", "texture", "fringe", "hair_detail")
    requested = hair_structure_words(identity, tags=tags, photo=False)
    applied = hair_structure_words(
        drawn_appearance(identity, photo=model.photo, male=male, base_seed=base_seed),
        tags=tags,
        photo=model.photo,
        grounded=grounded,
        banned=banned,
    )
    changes = {
        axis: new or "none"
        for axis, old, new in zip(axes, requested, applied, strict=True)
        if old != new
    }
    if identity.base_cut == "bald" or grey is not None:
        changes["swatch_id"] = None if identity.base_cut == "bald" else grey
    elif colour != hair_colour_words(identity, tags=tags, photo=False):
        changes["swatch"] = colour
    words = dict(zip(axes, applied, strict=True))
    return {
        "swatch": colour or None,
        "hair_structure": words,
        "hair_detail": changes.get("hair_detail", effective_hair_detail(identity, banned)),
    }, changes


def _rendered_eyes(
    identity: Appearance, model: ImageModel, grounded: bool, shape: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    tags = model.dialect == "tags"
    requested = eye_feature_words(identity, shape=identity.eye_shape, tags=tags, photo=False)
    applied = eye_feature_words(
        identity, shape=shape, tags=tags, photo=model.photo, grounded=grounded
    )
    changes: dict[str, Any] = {
        field: applied.get(field) for field, old in requested.items() if applied.get(field) != old
    }
    if identity.eye_shape != shape:
        changes["eye_shape"] = shape
    sanpaku = "sanpaku" in applied
    if identity.sanpaku != sanpaku:
        changes["sanpaku"] = sanpaku
    words = (
        eye_tags(identity, shape=shape, grounded=grounded, photo=model.photo)
        if tags
        else eye_sentences(
            identity,
            shape=shape,
            grounded=grounded,
            photo=model.photo,
        )
    )
    return {
        "eyes": words,
        "eye_features": applied,
        "eye_shape": shape,
        "sanpaku": sanpaku,
    }, changes


def _studio_wear(
    studio: StudioSettings, home: Kit, career: Career, job: Job, *, model_key: str, female: bool
) -> Outfit:
    """Keep Studio's editable clothes text authoritative when selecting garment-dependent poses."""
    automatic = None
    if not studio.outfit_prompt and studio.appearance_prompt is None:
        text, automatic = manager_prompt.automatic_outfit(
            home, career.key, job.unique_id, job.age, model_key=model_key, female=female
        )
    else:
        text = manager_prompt.resolve_outfit(studio.outfit_prompt, home, model_key=model_key)
    wear = Outfit(
        role="manager",
        look="custom" if text else "unspecified",
        prop="none",
        text=text,
        sporty=False,
        home=home,
        custom=text,
    )
    if automatic is None:
        return wear
    return replace(
        wear,
        has_pockets=automatic.has_pockets,
        has_collar=automatic.has_collar,
        training_attire=automatic.training_attire,
    )


def _studio_setup(
    settings: Settings,
    kit: tuple[Kit, KitSource],
    career: Career,
    job: Job,
    sheet: CharacterSheet,
    version: int,
    man: ManSheet | None,
    studio: StudioSettings,
    *,
    model_key: str,
) -> Setup:
    home, source = kit
    wear = _studio_wear(
        studio,
        manager_prompt.NEUTRAL_KIT if source == "fallback" else kit_for_model(home, model_key),
        career,
        job,
        model_key=model_key,
        female=man is None,
    )
    subject = man or sheet
    automatic_appearance = studio.appearance_prompt is None
    framing = settings.style.framing
    shot = studio_shot(
        sheet.base_seed,
        version,
        framing=framing,
        mode=effective_palette_mode(subject),
        has_pockets=wear.has_pockets,
        has_collar=wear.has_collar,
        training_attire=wear.training_attire,
        hair_tuckable=automatic_appearance and hair_reaches_ear(subject),
        wearing_glasses=automatic_appearance
        and visible_glasses(
            subject,
            staff=True,
            banned_traits=settings.my_club.banned_traits if job.at_my_club else (),
        ),
        model=model_key,
    )
    pose = media_pose(wear, sheet.base_seed, version) if framing == "face" else shot.to_pose()
    return Setup(wear, pose, DEFAULT_BACKDROP, source, shot)


def setup_portrait(
    settings: Settings,
    kits: KitTable,
    career: Career,
    job: Job,
    sheet: CharacterSheet,
    version: int,
    man: ManSheet | None = None,
    previous: PreviousOutfit | None = None,
    *,
    studio_prompt: str = "",
    studio: StudioSettings | None = None,
    model_key: str | None = None,
) -> Setup:
    """Resolve the shot with the outfit, worn accessories and hair visible in this picture."""
    if model_key is None:
        model_key = job.portrait_model(settings.style)
    if job.staff and job.staff_job == HUMAN_MANAGER_JOB:
        return _studio_setup(
            settings,
            kits.kit_for(job.target_club_id, False),
            career,
            job,
            sheet,
            version,
            man,
            studio or StudioSettings(outfit_prompt=studio_prompt),
            model_key=model_key,
        )
    framing = settings.style.framing
    subject = man or sheet
    mode = effective_palette_mode(subject)
    hair_tuckable = hair_reaches_ear(subject)
    glasses = visible_glasses(
        subject,
        staff=job.staff,
        media=bool(job.media_role),
        banned_traits=settings.my_club.banned_traits if job.at_my_club else (),
    )
    if job.staff or job.media_role:
        agent = job.media_role in AGENT_ROLES
        outfit_home, source = (
            (None, "fallback") if agent else kits.kit_for(job.target_club_id, False)
        )
        if outfit_home is not None:
            outfit_home = kit_for_model(outfit_home, model_key)
        manager = job.staff and is_first_team_manager(job.staff_job)
        outfit_args = (
            outfit_home,
            job.media_role or job.staff_job,
            job.age,
            sheet.base_seed,
            version,
        )
        outfit = outfit_for(*outfit_args, previous=previous, group=job.group)
        requested_prop = outfit.prop
        role = shot_role(outfit.role, manager=manager)
        crop = shot_crop(sheet.base_seed, version, framing=framing, role=role)
        if (framing == "varied" or agent) and not outfit.prop_visible(crop):
            outfit = outfit_for(*outfit_args, previous=previous, crop=crop, group=job.group)
        shot = staff_shot_for(
            outfit,
            sheet.base_seed,
            version,
            framing=framing,
            mode=mode,
            role=role,
            hair_tuckable=hair_tuckable,
            wearing_glasses=glasses,
            model=model_key,
        )
        pose = shot.to_pose()
        if framing == "face":
            pose = (
                media_pose(outfit, sheet.base_seed, version)
                if job.media_role or manager
                else pick_pose(sheet.base_seed, version)
            )
            if not agent:
                return Setup(
                    outfit, pose, DEFAULT_BACKDROP, source, shot, requested_prop=requested_prop
                )
        hair_colour = shoot_hair(sheet, man, job.age)
        media = role == MEDIA_ROLE
        # Media avoid only the colours their clothes show, including agents' off-club palette.
        clothes = outfit.backdrop_families() if media else clothes_families(outfit_home)
        avoid = clothes | hair_avoid_families(hair_colour, sheet, man, age=job.age)
        backdrop = pick_backdrop(sheet.base_seed, version, avoid, media=media, agent=agent)
        return Setup(outfit, pose, backdrop, source, shot, requested_prop=requested_prop)
    kit, source = kits.kit_for(job.target_club_id, job.goalkeeper)
    kit = kit_for_model(kit, model_key)
    home = kit
    if job.goalkeeper:
        home, _ = (replace(kits, packs={}) if kits.packs else kits).kit_for(
            job.target_club_id, False
        )
        home = kit_for_model(home, model_key)
    hair_colour = shoot_hair(sheet, man, job.age)
    shoot = shoot_for(
        kit,
        hair_colour,
        sheet.base_seed,
        version,
        home=home,
        age=job.age,
        game_date=career.game_date,
        framing=framing,
        mode=mode,
        hair_tuckable=hair_tuckable,
        wearing_glasses=glasses,
        hair_families=(
            hair_avoid_families(hair_colour, sheet, man, age=job.age)
            if framing == "varied"
            else None
        ),
        model=model_key,
    )
    assert shoot.shot is not None  # Explicit framing always selects a shot.
    return Setup(shoot.wear, shoot.pose, shoot.backdrop, source, shoot.shot, shoot)


def preview_sheets(
    conn: sqlite3.Connection, career: Career, job: Job, settings: Settings, *, include_man: bool
) -> tuple[int, CharacterSheet, ManSheet | None]:
    """Read or sample the sheets that claiming this job would assign."""
    found = sheet_store.load_sheet(conn, career.id, job.unique_id, job.traits_version)
    man = None
    if found is None or (job.kind == "reroll" and job.traits_version is None):
        version = sheet_store.next_sheet_version(conn, career.id, job.unique_id)
        sheet = jobs.preview_sheet(career.key, job, version, settings)
    else:
        version, sheet = found
        if include_man:
            man = sheet_store.load_man_sheet(conn, career.id, job.unique_id, version)
    if include_man and man is None:
        man = jobs.preview_man_sheet(career.key, job, version, settings, sheet=sheet)
    return version, sheet, man


def _prepare_studio(
    settings: Settings,
    kit: tuple[Kit, KitSource],
    images: ImageStore,
    job: Job,
    sheet: CharacterSheet,
    man: ManSheet | None,
    gender: str,
    studio: StudioSettings,
    *,
    model_key: str,
    include_defaults: bool = False,
) -> StudioPreview:
    version = job.reserved_portrait_version or images.next_version(job.unique_id)
    setup = _studio_setup(
        settings,
        kit,
        images.career,
        job,
        sheet,
        version,
        man if gender == "man" else None,
        studio,
        model_key=model_key,
    )
    if settings.style.framing == "face":
        setup = replace(setup, pose="")
    appearance = studio.appearance_prompt
    defaults = {}
    if appearance is None or include_defaults:
        defaults = sheet_store.manager_appearance_defaults(
            images.conn,
            images.career,
            job.unique_id,
            age=job.age,
            nation=job.nation,
            fm_skin_tone=job.fm_skin_tone,
            fm_hair_colour=job.fm_hair_colour,
            sheet=sheet,
            man=man,
            version=job.traits_version or 1,
            palette_mode=settings.style.palette_mode,
            photo=IMAGE_MODELS[model_key].photo,
            banned_traits=settings.my_club.banned_traits if job.at_my_club else (),
            round_eyes=settings.my_club.round_eyes if job.at_my_club else 0.0,
        )
        if appearance is None:
            appearance = defaults[gender]
    outfit = setup.wear.words(crop=setup.shot.crop)
    automatic_subject = (
        (man if gender == "man" else sheet) if studio.appearance_prompt is None else None
    )
    style = replace(settings.style, face_realism=job.portrait_face_realism(settings.style))
    resolved = (
        zimage_prompt.resolve_studio_appearance(
            automatic_subject, job.age, style.face_realism, nation=job.nation
        )
        if model_key == "zimage_turbo" and automatic_subject is not None
        else None
    )
    realism = (
        resolved.realism
        if resolved is not None
        else manager_prompt.automatic_face_realism(
            automatic_subject, IMAGE_MODELS[model_key], style.face_realism
        )
    )
    prompt = manager_prompt.assemble(
        style,
        gender,
        appearance,
        outfit,
        shot=setup.shot,
        model_key=model_key,
        automatic_subject=automatic_subject,
        age=job.age,
        banned_traits=settings.my_club.banned_traits if job.at_my_club else (),
        image_version=version,
        nation=job.nation,
        my_club=settings.my_club if job.at_my_club else None,
        resolved_appearance=resolved,
    )
    anatomy = resolved.anatomy if resolved is not None else None
    return StudioPreview(
        version, setup, gender, defaults, appearance, outfit, prompt, model_key, realism, anatomy
    )


def studio_preview(
    conn: sqlite3.Connection,
    career: Career,
    uid: int,
    studio: StudioSettings,
    settings: Settings,
    *,
    kit: tuple[Kit, KitSource],
    new_face: bool = False,
) -> StudioPreview:
    """Preview a proposed Studio draw before queuing it, using the club's home kit and source."""
    from kitshot.pipeline.manager_portrait import studio_person

    person = studio_person(conn, career.id, uid)
    job = Job(
        id=0,
        unique_id=uid,
        kind="reroll" if new_face else "redraw",
        group=person["group_name"] or "a",
        target_club_id=person["club_id"],
        target_band=None,
        name=person["name"],
        at_my_club=bool(person["at_my_club"]),
        goalkeeper=False,
        height_cm=person["height_cm"],
        strength=person["strength"],
        age=person["age"],
        personality=personality_from_json(person["personality"]),
        staff=True,
        staff_job=HUMAN_MANAGER_JOB,
        nation=person["nation"],
        female=person["female"],
        fm_skin_tone=person["fm_skin_tone"],
        fm_hair_colour=person["fm_hair_colour"],
        gender_override=studio.gender,
    )
    version, sheet, man = preview_sheets(conn, career, job, settings, include_man=True)
    return _prepare_studio(
        settings,
        kit,
        ImageStore(conn, settings.paths.data_dir, career),
        replace(job, traits_version=version),
        sheet,
        man,
        job.portrait_gender(settings.style),
        studio,
        model_key=job.portrait_model(settings.style),
        include_defaults=True,
    )


def prepare_portrait(
    settings: Settings,
    kits: KitTable,
    career: Career,
    images: ImageStore,
    job: Job,
    sheet: CharacterSheet,
    man: ManSheet | None,
    gender: str,
    *,
    studio: StudioSettings | None = None,
    birefnet_ready: bool | None = None,
) -> _PreparedPortrait:
    """Choose the next picture's setup and prompt without assigning a sheet or rendering.

    The age wording is the picture's age band for everyone: a man is re-drawn when it
    changes too, and his prompt states his age in years (user, 2026-11-20)."""
    style = settings.style
    model_key = job.portrait_model(style)
    face_realism = job.portrait_face_realism(style)
    wording = job.target_band or age_wording(
        job.age,
        job.group,
        job.at_my_club,
        settings.age,
        staff=job.staff,
        media=job.media_role is not None,
    )
    my_club = settings.my_club if job.at_my_club else None
    if job.staff and job.staff_job == HUMAN_MANAGER_JOB:
        result = _prepare_studio(
            settings,
            kits.kit_for(job.target_club_id, False),
            images,
            job,
            sheet,
            man,
            gender,
            studio or StudioSettings(),
            model_key=model_key,
        )
        return _PreparedPortrait(
            result.version,
            wording,
            result.setup,
            my_club,
            result.prompt,
            gender,
            sheet,
            man,
            result.appearance_prompt,
            result.outfit_prompt,
            model_key,
            face_realism,
            result.realism,
            result.zimage_anatomy,
        )

    version = job.reserved_portrait_version or images.next_version(job.unique_id)
    previous = images.current_outfit(job.unique_id) if job.season_outfit else None
    setup = setup_portrait(
        settings,
        kits,
        career,
        job,
        sheet,
        version,
        man if gender == "man" else None,
        previous,
        model_key=model_key,
    )
    if style.framing == "face":
        setup = replace(setup, pose="")
    prompt_mode = "studio"
    if settings.picture.background == "gunzo" and model_key == "zimage_turbo":
        if birefnet_ready is None:
            from kitshot.core.settings_values import CUTOUT_MODEL
            from kitshot.pipeline.masking import model_ready

            birefnet_ready = model_ready(CUTOUT_MODEL)
        if birefnet_ready:
            prompt_mode = "white_studio" if isinstance(setup.wear, Outfit) else "match"
            if prompt_mode == "match":
                wear = zimage_match.match_kit_look(setup.wear)
                shot = ResolvedShot("upper", role=setup.shot.role, mode=setup.shot.mode)
                assert setup.shoot is not None and isinstance(wear, KitLook)
                setup = replace(
                    setup,
                    wear=wear,
                    pose="",
                    shot=shot,
                    shoot=replace(setup.shoot, wear=wear, shot=shot),
                )
            else:
                setup = replace(setup, backdrop=Backdrop("plain", ("white",)))
    subject = man if gender == "man" and man is not None else sheet
    resolved = None
    if model_key == "zimage_turbo" and wording is not None and job.age is not None:
        resolved = zimage_prompt.resolve_portrait_appearance(
            subject,
            sheet,
            age=job.age,
            face_realism=face_realism,
            is_player=not isinstance(setup.wear, Outfit),
            height_cm=job.height_cm,
            strength=job.strength,
            banned_traits=my_club.banned_traits if my_club else (),
            body=settings.body,
            nation=job.nation,
        )
    prompt = None
    if wording is not None:
        prompt = portrait_prompt(
            model_key,
            gender,
            sheet=sheet,
            man=man,
            wording=wording,
            age=job.age,
            wear=setup.wear,
            pose=setup.pose,
            shot=setup.shot,
            backdrop=setup.backdrop,
            my_club=my_club,
            framing=style.framing,
            image_version=version,
            face_realism=face_realism,
            height_cm=job.height_cm,
            strength=job.strength,
            nation=job.nation,
            body=settings.body,
            resolved_appearance=resolved,
            **({"prompt_mode": "gunzo"} if prompt_mode != "studio" else {}),
        )
    model = IMAGE_MODELS[model_key]
    realism = (
        resolved.realism
        if resolved is not None
        else resolve_face_realism(
            subject.base_seed,
            mode=face_realism,
            appearance_schema=subject.appearance_schema,
            photo=prompt is not None and model.photo and model.dialect == "sentences",
        )
    )
    anatomy = resolved.anatomy if resolved is not None else None
    return _PreparedPortrait(
        version,
        wording,
        setup,
        my_club,
        prompt,
        gender,
        sheet,
        man,
        None,
        "",
        model_key,
        face_realism,
        realism,
        anatomy,
        prompt_mode,
    )


def build_image_record(
    renderer: Renderer,
    settings: Settings,
    seed: int,
    context: dict[str, Any],
    check_result: dict[str, Any],
    seconds: float,
) -> ImageRecord:
    """Capture the renderer, prompt and QC metadata while this job owns the GPU."""
    aspect = context["aspect"]
    prompt: Prompt = context["prompt"]
    width, height = RENDER_SIZES[aspect]
    drawn = {
        **renderer.settings(),
        "width": width,
        "height": height,
        "tagger_keep_on_gpu": settings.render.tagger_keep_on_gpu,
    }
    model = renderer.model
    render = {**drawn, **_model_extras(renderer, prompt)}
    render.update({k: v for k, v in context.items() if k != "prompt"})
    render["seconds"] = round(seconds, 2)
    return ImageRecord(
        prompt,
        model,
        aspect,
        context["sheet_version"],
        context["wording"],
        seed,
        json.dumps(drawn),
        json.dumps(render),
        json.dumps(check_result),
    )


def _model_extras(renderer: Renderer, prompt: Prompt) -> dict[str, Any]:
    """The prompt's length as the model reads it: SDXL's 75-token chunks, or Z-Image-Turbo's
    tokens."""
    chunks = getattr(renderer, "prompt_chunks", None)
    if chunks:
        return {"prompt_chunks": chunks(prompt)}
    tokens = getattr(renderer, "prompt_tokens", None)
    return {"prompt_tokens": tokens(prompt)} if tokens else {}


def _detail_settings(renderer: Renderer) -> dict[str, Any]:
    fn = getattr(renderer, "detail_settings", None)
    return fn() if fn else {}


def _reference_settings(renderer: Renderer) -> dict[str, Any]:
    fn = getattr(renderer, "reference_settings", None)
    return fn() if fn else {}
