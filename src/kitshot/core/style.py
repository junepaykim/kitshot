"""Route the assigned portrait identity through the selected model's prompt dialect."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

from kitshot.core import woman_photo, zimage_prompt
from kitshot.core.body import DEFAULT_BODY, BodyThresholds
from kitshot.core.kit_values import GameShirt, Kit, game_home_kit
from kitshot.core.man_prompt import anime_prompt, photo_prompt
from kitshot.core.man_traits import HAIR_STYLE, ManSheet, drawn
from kitshot.core.prompt import Prompt, Wear, build_prompt
from kitshot.core.settings_values import IMAGE_MODELS, MAN, WOMAN, ImageModel
from kitshot.core.shoot import Backdrop, KitLook, Pose, ResolvedShot
from kitshot.core.traits import CharacterSheet
from kitshot.core.wardrobe import LOOKS, Outfit, dress

if TYPE_CHECKING:
    from kitshot.core.settings_values import MyClubSettings


def kit_for_model(kit: Kit, model: str | ImageModel) -> Kit:
    """Keep the original two-slot home colours for legacy selection, ranking and prompts.

    Only Z-Image uses the expanded templates. The kit table retains the full design
    for signatures, including when a legacy model draws the portrait.
    """
    shirt = kit.game_shirt
    if (
        model != "zimage_turbo"
        and model is not IMAGE_MODELS["zimage_turbo"]
        and not kit.goalkeeper
        and shirt is not None
        and shirt.style in (17, 18, 26, 27, 34, 40, 42, 50, 52, 54, 55)
    ):
        return game_home_kit(GameShirt(0, shirt.colours))
    return kit


def _legacy_wear(wear: Wear, model: ImageModel) -> Wear:
    """Also support callers that supply an already dressed look directly."""
    if isinstance(wear, Outfit):
        if wear.home is None or wear.custom or wear.look not in LOOKS:
            return wear
        home = kit_for_model(wear.home, model)
        if home is wear.home:
            return wear
        # Tags read the prebuilt words, while sentences use the home kit.
        dressed = dress(
            home, wear.role, wear.look, wear.prop, wear.tone, press_pass=wear.press_pass
        )
        return replace(wear, home=home, text=dressed.text, rank=dressed.rank)
    if isinstance(wear, KitLook):
        kit = kit_for_model(wear.kit, model)
        return wear if kit is wear.kit else replace(wear, kit=kit)
    return kit_for_model(wear, model)


def portrait_prompt(
    model: str | ImageModel,
    gender: str,
    *,
    sheet: CharacterSheet,
    man: ManSheet | None,
    wording: str,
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
    resolved_appearance: zimage_prompt.ResolvedAppearance | None = None,
    prompt_mode: str = "studio",
) -> Prompt | None:
    """Serialize identity and composition, with optional Z-Image-only Gunzo prompts.

    The caller enables ``prompt_mode="gunzo"`` after verifying match-photo QC availability.
    Sentence prompts and men's age tags need an age.
    """
    spec = IMAGE_MODELS[model] if isinstance(model, str) else model
    if model == "zimage_turbo" or spec is IMAGE_MODELS["zimage_turbo"]:
        if nation is None and gender == WOMAN and sheet.companion_inputs is not None:
            nation = sheet.companion_inputs.nation
        return zimage_prompt.portrait_prompt(
            gender,
            sheet=sheet,
            man=man,
            age=age,
            wear=wear,
            pose=pose,
            backdrop=backdrop,
            my_club=my_club,
            framing=framing,
            image_version=image_version,
            shot=shot,
            face_realism=face_realism,
            height_cm=height_cm,
            strength=strength,
            nation=nation,
            body=body,
            resolved_appearance=resolved_appearance,
            prompt_mode=prompt_mode,
        )
    wear = _legacy_wear(wear, spec)
    if gender == MAN:
        if man is None:
            raise ValueError("a picture of a man needs his sheet")
        if age is None:
            return None
        builder = (
            partial(photo_prompt, face_realism=face_realism)
            if spec.dialect == "sentences"
            else anime_prompt
        )
        prompt = builder(
            man,
            age,
            wear,
            pose=pose,
            backdrop=backdrop,
            framing=framing,
            image_version=image_version,
            shot=shot,
            photo=spec.photo,
            my_club=my_club,
        )
    elif gender == WOMAN:
        if spec.dialect == "sentences":
            if age is None:
                return None
            prompt = woman_photo.photo_prompt(
                sheet,
                age,
                wear,
                pose=pose,
                backdrop=backdrop,
                my_club=my_club,
                framing=framing,
                image_version=image_version,
                shot=shot,
                photo=spec.photo,
                face_realism=face_realism,
            )
        else:
            prompt = build_prompt(
                sheet,
                wording,
                wear,
                pose,
                my_club,
                backdrop=backdrop,
                framing=framing,
                image_version=image_version,
                shot=shot,
                photo=spec.photo,
            )
    else:
        raise ValueError(f"no gender called {gender!r}")
    return prompt if spec.negative else Prompt(prompt.positive, "")


def shoot_hair(sheet: CharacterSheet, man: ManSheet | None, age: int | None) -> str:
    """The hair colour a player's shoot keeps the backdrop clear of (shoot.HAIR_FAMILIES):
    the women's sheet's, or a man's as drawn at `age` ("" for a shaved head)."""
    if man is None:
        return sheet.hair_colour
    if not HAIR_STYLE[man.hair_style].coloured:
        return ""
    return man.hair_colour if age is None else drawn(man, age).hair_colour
