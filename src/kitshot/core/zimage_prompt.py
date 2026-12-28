"""Z-Image-Turbo's legacy sentence recipe and its future prompt input boundary."""

from __future__ import annotations

from collections.abc import Collection

from kitshot.core import man_prompt, woman_photo
from kitshot.core.man_traits import ManSheet
from kitshot.core.prompt import Prompt, Wear
from kitshot.core.settings_values import IMAGE_MODELS, MAN, WOMAN, MyClubSettings, StyleSettings
from kitshot.core.shoot import Backdrop, Pose, ResolvedShot
from kitshot.core.traits import CharacterSheet

PROMPT_RECIPE = "legacy_shared_v1"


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
) -> Prompt | None:
    """Replay the 1.2.0 wording. Physique and nation are reserved for later recipes."""
    if gender == MAN and man is None:
        raise ValueError("a picture of a man needs his sheet")
    if gender not in (MAN, WOMAN):
        raise ValueError(f"no gender called {gender!r}")
    if age is None:
        return None

    result = (
        man_prompt.photo_prompt(
            man,
            age,
            wear,
            pose=pose,
            backdrop=backdrop,
            framing=framing,
            image_version=image_version,
            shot=shot,
            my_club=my_club,
            face_realism=face_realism,
        )
        if man is not None and gender == MAN
        else woman_photo.photo_prompt(
            sheet,
            age,
            wear,
            pose=pose,
            backdrop=backdrop,
            framing=framing,
            image_version=image_version,
            shot=shot,
            my_club=my_club,
            face_realism=face_realism,
        )
    )
    return Prompt(result.positive, "")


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
) -> Prompt:
    """Replay the shared Studio sentence recipe without guidance."""
    from kitshot.core.manager_prompt import _assemble_legacy

    return _assemble_legacy(
        style,
        gender,
        appearance_prompt,
        outfit_prompt,
        model=IMAGE_MODELS["zimage_turbo"],
        shot=shot,
        automatic_subject=automatic_subject,
        age=age,
        banned_traits=banned_traits,
    )
