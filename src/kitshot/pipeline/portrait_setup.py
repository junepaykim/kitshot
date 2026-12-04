"""Portrait shoot/outfit setup, prompt preparation, and render metadata recording."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from typing import Any

from kitshot.core.age import age_wording
from kitshot.core.job_records import Career, Job
from kitshot.core.kit_values import Kit, KitSource, KitTable
from kitshot.core.man_traits import ManSheet
from kitshot.core.manager_studio import (
    MAN_HAIR_STYLES,
    StudioLook,
    apply_to_man_sheet,
    apply_to_sheet,
)
from kitshot.core.prompt import Prompt, Wear
from kitshot.core.records import is_first_team_manager
from kitshot.core.settings_values import RENDER_SIZES, MyClubSettings, Settings
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    HAIR_FAMILIES,
    Backdrop,
    Pose,
    Shoot,
    clothes_families,
    pick_backdrop,
    shoot_for,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import CharacterSheet, pick_pose
from kitshot.core.wardrobe import PreviousOutfit, media_pose, outfit_for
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
    shoot: Shoot | None = None
    """A player's shoot; None for staff."""

    def pose_text(self) -> str:
        if isinstance(self.pose, Pose):
            return self.pose.describe()
        return self.pose or "no arm pose"

    def describe(self) -> str:
        """Clothes, pose and backdrop in a few words, for logs and previews."""
        return f"{self.wear.describe()}, {self.pose_text()}, {self.backdrop.describe()} backdrop"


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
    look: StudioLook | None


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
    look: StudioLook | None = None,
) -> Setup:
    """Select a player shoot or a staff/media outfit with its role's pose and backdrop."""
    setup, _, _ = _prepare_setup(settings, kits, career, job, sheet, version, man, previous, look)
    return setup


def _prepare_setup(
    settings: Settings,
    kits: KitTable,
    career: Career,
    job: Job,
    sheet: CharacterSheet,
    version: int,
    man: ManSheet | None,
    previous: PreviousOutfit | None,
    look: StudioLook | None,
) -> tuple[Setup, CharacterSheet, ManSheet | None]:
    if look is not None:
        sheet = apply_to_sheet(sheet, look)
        if man is not None:
            man = apply_to_man_sheet(man, look)
    if job.staff or job.media_role:
        manager = job.staff and is_first_team_manager(job.staff_job)
        home, source = kits.kit_for(job.target_club_id, False)
        outfit = outfit_for(
            home,
            job.media_role or job.staff_job,
            job.age,
            sheet.base_seed,
            version,
            previous=previous,
            look=look.outfit if look and job.staff else None,
        )
        pose = (
            media_pose(outfit, sheet.base_seed, version)
            if job.media_role or manager
            else pick_pose(sheet.base_seed, version)
        )
        backdrop = DEFAULT_BACKDROP
        if settings.style.framing == "varied":
            # Ordinary staff shoots use the character sheet's colour. A men's hairstyle
            # preset needs the colour actually drawn, including greying or a shaved head.
            hair = sheet.hair_colour
            if man is not None and look and look.hair_style in MAN_HAIR_STYLES:
                hair = shoot_hair(sheet, man, job.age)
            avoid = clothes_families(home) | HAIR_FAMILIES.get(hair, frozenset())
            backdrop = pick_backdrop(sheet.base_seed, version, avoid)
        return Setup(outfit, pose, backdrop, source), sheet, man
    kit, source = kits.kit_for(job.target_club_id, job.goalkeeper)
    home: Kit = kit
    if job.goalkeeper:
        home, _ = kits.kit_for(job.target_club_id, False)
    shoot = shoot_for(
        kit,
        shoot_hair(sheet, man, job.age),
        sheet.base_seed,
        version,
        home=home,
        age=job.age,
        game_date=career.game_date,
    )
    return Setup(shoot.wear, shoot.pose, shoot.backdrop, source, shoot), sheet, man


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
    look: StudioLook | None = None,
) -> _PreparedPortrait:
    """Choose the next picture's setup and prompt without assigning a sheet or rendering.

    The age wording is the picture's age band for everyone: a man is re-drawn when it
    changes too, and his prompt states his age in years (user, 2026-11-20)."""
    style = settings.style
    version = images.next_version(job.unique_id)
    wording = job.target_band or age_wording(
        job.age,
        job.group,
        job.at_my_club,
        settings.age,
        staff=job.staff,
        media=job.media_role is not None,
    )
    previous = images.current_outfit(job.unique_id) if job.season_outfit else None
    setup, sheet, man = _prepare_setup(
        settings, kits, career, job, sheet, version, man, previous, look
    )
    if style.framing == "face":
        setup = replace(setup, pose="")
    my_club = settings.my_club if job.at_my_club else None
    prompt = None
    if wording is not None:
        prompt = portrait_prompt(
            style.model,
            gender,
            sheet=sheet,
            man=man,
            wording=wording,
            age=job.age,
            wear=setup.wear,
            pose=setup.pose,
            backdrop=setup.backdrop,
            my_club=my_club,
            framing=style.framing,
            image_version=version,
            extra=look.text if look else "",
        )
    return _PreparedPortrait(version, wording, setup, my_club, prompt, gender, sheet, man, look)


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
