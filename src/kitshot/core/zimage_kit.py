"""Z-Image-Turbo's validated match-kit and role wardrobe prose."""

from __future__ import annotations

from dataclasses import replace

from kitshot.core.kit_values import (
    HELD_PROPS,
    PATTERNS,
    SHIRT_STYLES,
    GameShirt,
    Kit,
    colour_name,
    fine_shade_name,
    game_collar_slot,
    game_plain_accent,
    join_and,
)
from kitshot.core.man_prompt import OUTFIT_SENTENCES, prop_sentence
from kitshot.core.shoot import KitLook, ResolvedShot
from kitshot.core.wardrobe import AGENT_ROLES, Outfit, accent_colour


def _a(phrase: str) -> str:
    return f"{'an' if phrase[:1].lower() in 'aeiou' else 'a'} {phrase}"


def _slot_shade(source: GameShirt, slot: int) -> str:
    rgb = source.colours[slot - 1]
    return fine_shade_name(rgb, colour_name(rgb))


def kit_shades(kit: Kit) -> tuple[str, list[str], str | None]:
    """Project shirt geometry and textile shades from packs, FM slots or canonical colours."""
    if (pack := kit.pack_shirt) is not None:
        shades = list(
            dict.fromkeys(
                fine_shade_name(rgb, colour_name(rgb))
                for rgb in (pack.body_rgb, *pack.pattern_rgbs)
            )
        )
        pattern = pack.pattern if len(shades) >= PATTERNS[pack.pattern][0] else "plain"
        trim = (
            fine_shade_name(pack.collar_rgb, colour_name(pack.collar_rgb))
            if pack.collar_rgb
            else None
        )
        return pattern, shades, trim
    source = kit.game_shirt
    if source is None:
        return (
            kit.pattern,
            [fine_shade_name(None, colour) for colour in kit.shirt],
            fine_shade_name(None, kit.trim) if kit.trim else None,
        )

    pattern, slots = SHIRT_STYLES.get(source.style, ("mixed", (1,)))
    body = _slot_shade(source, 2)
    shades = [body]
    distinct = list(dict.fromkeys([body, *(_slot_shade(source, slot) for slot in slots)]))
    collar_slot = game_collar_slot(source)
    collar = _slot_shade(source, collar_slot) if collar_slot is not None else None
    trim = collar if collar != body else None
    if pattern != "plain":
        shades = distinct[: PATTERNS[pattern][1]]
        if len(shades) == 1:
            pattern = "plain"
    return pattern, shades, trim


def directional_kit(kit: Kit) -> bool:
    """Whether mirroring would reverse an asymmetric match-shirt design."""
    if kit.pack_shirt is not None:
        region = kit.pack_shirt.two_tone_region
        if region is not None:
            return region not in ("top", "bottom")
        return kit.pack_shirt.directional or kit.pack_shirt.pattern == "sash"
    pattern = kit.game_pattern or kit.pattern
    return pattern == "sash" or (
        kit.game_shirt is not None and kit.game_shirt.style in (17, 18, 26, 27, 28, 42, 43)
    )


def _two_tone(kit: Kit, shades: list[str]) -> str:
    c0, c1 = shades
    if (pack := kit.pack_shirt) is not None:
        match pack.two_tone_region:
            case "left" | "right" as region:
                opposite = "right" if region == "left" else "left"
                return (
                    f"split vertically into a solid {c0} {region} half and a solid {c1} "
                    f"{opposite} half as viewed from the front"
                )
            case "top" | "bottom" as region:
                opposite = "bottom" if region == "top" else "top"
                return f"split horizontally into a solid {c0} {region} half and a solid {c1} {opposite} half"
            case "upper-left" | "upper-right" | "lower-left" | "lower-right" as region:
                opposite = {
                    "upper-left": "lower-right",
                    "upper-right": "lower-left",
                    "lower-left": "upper-right",
                    "lower-right": "upper-left",
                }[region]
                return (
                    f"split diagonally into a solid {c0} {region} half and a solid {c1} "
                    f"{opposite} half as viewed from the front"
                )
            case "quarters-upper-left" | "quarters-upper-right" as region:
                first, second = (
                    ("left", "right") if region == "quarters-upper-left" else ("right", "left")
                )
                return (
                    f"divided into four alternating quarters, with {c0} upper {first} and lower {second} "
                    f"and {c1} upper {second} and lower {first} as viewed from the front"
                )
            case _:
                return f"with solid {c0} and {c1} two-tone panels across the front"
    style = kit.game_shirt.style if kit.game_shirt else 5
    match style:
        case 6:
            return (
                f"divided into four alternating quarters, with {c0} upper right and lower left "
                f"and {c1} upper left and lower right across the front"
            )
        case 19:
            return f"split horizontally into a solid {c0} top half and a solid {c1} bottom half"
        case 28:
            return (
                f"split diagonally into a solid {c1} upper-right half and a solid {c0} "
                "lower-left half across the front"
            )
        case 43:
            return (
                f"split diagonally into a solid {c1} upper-left half and a solid {c0} "
                "lower-right half across the front"
            )
        case _:
            return (
                f"split vertically down the exact center into a solid {c0} right half "
                f"and a solid {c1} left half across the front"
            )


def _crest_clause() -> str:
    """Restrained, text-free woven chest-crest patch cue."""
    return (
        ", with a small minimalist embroidered geometric shield emblem stitched on the left chest"
        " and an otherwise clean unbranded front"
    )


def _template_geometry(source: GameShirt, sleeves: str) -> str | None:
    """Describe verified placements using the original slots, even when shades repeat."""
    first, body, third = (_slot_shade(source, slot) for slot in (1, 2, 3))
    match source.style:
        case 17 | 18:
            side = "right" if source.style == 17 else "left"
            return f"with a single wide vertical {first} stripe panel on the viewer's {side}"
        case 26 | 27:
            side = "left" if source.style == 26 else "right"
            other = "right" if side == "left" else "left"
            length = "long " if sleeves == "long-sleeved" else ""
            return (
                f"with a single contrasting {first} {length}raglan sleeve on the viewer's {side}"
                f" and a {body} sleeve on the viewer's {other}"
            )
        case 34:
            return f"with a solid {first} shoulder yoke across the upper chest"
        case 40:
            return f"with two thin chest chevrons, an upper {first} V and a lower {third} V"
        case 42:
            return (
                f"with a {third} side stripe on the viewer's left and a {first} side stripe"
                f" on the viewer's right, and {body} sleeves with matching split edge detailing"
            )
        case 50:
            return (
                f"with a {first} shoulder yoke and matching sleeves, separated from the"
                f" {body} torso by a thin {third} horizontal divider stripe"
            )
        case 52:
            return f"with two broad chest chevrons, an upper {third} V and a lower {first} V"
        case 54:
            return f"with a narrow horizontal {first} band above a solid {third} lower body"
        case 55:
            return f"with paired fine vertical {first} pinstripes running down the front"
        case _:
            return None


def shirt_sentence(
    kit: Kit,
    *,
    sleeves: str = "short-sleeved",
    collar_style: str = "ribbed crew neck",
    with_crest: bool = True,
) -> str:
    """Build Qwen3-native match-jersey construction with RGB fine shades and clear geometry."""
    pattern, shades, trim = kit_shades(kit)
    garment = "goalkeeper match jersey" if kit.goalkeeper else "athletic match jersey"
    fabric = "in breathable textured technical knit fabric"
    cuff = "sleeve cuffs"
    pack = kit.pack_shirt

    source = kit.game_shirt
    geometry = (
        _template_geometry(source, sleeves) if source is not None and pattern != "plain" else None
    )
    if geometry:
        base = f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} {geometry}"
    else:
        base = _pattern_sentence(kit, pattern, shades, sleeves, garment, fabric)

    accent = game_plain_accent(source) if source is not None else None
    if accent:
        placement, shade = accent
        base += f" with {shade} {placement}"

    if pack is not None:
        collar_style = {
            "round": "ribbed crew neck",
            "v": "V-neck",
            "polo": "turned-down polo collar",
        }.get(pack.collar_shape, collar_style)
        if pack.sleeve_rgb is not None and pattern != "sleeves":
            sleeve = fine_shade_name(pack.sleeve_rgb, colour_name(pack.sleeve_rgb))
            base += f" with contrasting {sleeve} sleeves"
        if pack.shoulder_stripes and pack.accent_rgb is not None:
            stripe = fine_shade_name(pack.accent_rgb, colour_name(pack.accent_rgb))
            base += f" and narrow {stripe} shoulder stripes"

    if source is not None and game_collar_slot(source) is not None and trim:
        neckline = f", featuring a {collar_style} trimmed in {trim} and finished {cuff}"
    elif source is not None and source.style in (10, 36):
        neckline = f", featuring a {shades[0]} {collar_style} and finished {cuff}"
    elif pack is not None or pattern == "sleeves":
        neckline = (
            f", featuring a {collar_style} trimmed in {trim}"
            if trim
            else f", featuring a neat {collar_style}"
        )
    elif trim:
        neckline = f", featuring a {collar_style} and {cuff} trimmed in {trim}"
    else:
        neckline = f", featuring a neat {collar_style} and finished {cuff}"
    crest = _crest_clause() if with_crest else ""
    return f"{base}{neckline}{crest}"


def _pattern_sentence(
    kit: Kit, pattern: str, shades: list[str], sleeves: str, garment: str, fabric: str
) -> str:
    pack = kit.pack_shirt
    patterned_sleeves = "" if pack is not None and pack.sleeve_rgb else " and sleeves"
    match pattern:
        case "plain":
            base = f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric}"
        case "stripes":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with bold alternating "
                f"{join_and(shades)} vertical stripes running down the front{patterned_sleeves}"
            )
        case "hoops":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with bold alternating "
                f"{shades[0]} and {shades[1]} horizontal hoops across the torso{patterned_sleeves}"
            )
        case "sleeves":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with a solid {shades[0]} torso and "
                f"contrasting {shades[1]} {'long ' if sleeves == 'long-sleeved' else ''}"
                "raglan sleeves with finished cuffs"
            )
        case "two-tone":
            base = f"{_a(f'{sleeves} {garment}')} {fabric} {_two_tone(kit, shades)}"
        case "pinstripes":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} patterned with fine, crisp "
                f"vertical {shades[1]} pinstripes running down the front"
            )
        case "thin-hoops":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with narrow horizontal "
                f"{shades[1]} stripes across the front"
            )
        case "checks":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with a crisp {shades[0]} and {shades[1]} "
                "checkerboard pattern across the front"
            )
        case "centre-stripe":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} featuring a single wide "
                f"vertical {shades[1]} central stripe panel down the front"
            )
        case "sash":
            sash_colour = join_and(shades[1:])
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} crossed by a crisp "
                f"{sash_colour} diagonal sash from shoulder to hip"
            )
        case "band":
            band_colour = join_and(shades[1:])
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with a bold horizontal "
                f"{band_colour} band across the chest"
            )
        case "chevron":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with a sharp {shades[1]} "
                "V-shaped chevron across the upper chest"
            )
        case "cross":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with a bold {shades[1]} "
                "cross across the front"
            )
        case _:
            base = (
                f"{_a(f'{sleeves} {shades[0]} and {shades[1]} {garment}')} {fabric} with clean "
                "athletic seam panelling"
            )

    return base


def jacket_sentence(
    kit: Kit,
    *,
    open_front: bool = False,
    high_collar: bool = False,
    with_crest: bool = True,
) -> str:
    pattern, shades, trim = kit_shades(kit)
    opener = "an unzipped" if open_front else "a zipped-up"
    if pattern == "sleeves":
        body = (
            f"{opener} {shades[0]} matte technical warm-up track jacket with contrasting "
            f"{shades[1]} sleeves"
        )
    else:
        body = f"{opener} {join_and(shades)} matte technical warm-up track jacket"
    collar = "fastened up to a high funnel collar" if high_collar else "with a neat stand collar"
    accent = game_plain_accent(kit.game_shirt) if kit.game_shirt is not None else None
    piping = accent[1] if accent else trim
    if piping:
        collar += f" and subtle {piping} piping"
    crest = _crest_clause() if with_crest and not open_front else ""
    return f"{body} {collar}{crest}"


def kit_clothes_sentence(
    wear: Kit | KitLook,
    shot: ResolvedShot | None = None,
    *,
    with_crest: bool = True,
) -> str:
    """Render K1/K2/K3 kit clothes sentence matching crop visibility rules."""
    if isinstance(wear, Kit):
        kit = wear
        look_name = "long sleeves" if kit.goalkeeper else "short sleeves"
        extra = "none"
    else:
        kit = wear.kit
        look_name = wear.look
        extra = wear.extra

    match look_name:
        case "short sleeves":
            garment = shirt_sentence(
                kit,
                sleeves="short-sleeved",
                with_crest=with_crest,
            )
        case "long sleeves":
            garment = shirt_sentence(
                kit,
                sleeves="long-sleeved",
                with_crest=with_crest,
            )
        case "layered sleeves":
            inner_shirt = shirt_sentence(
                kit,
                sleeves="short-sleeved",
                with_crest=with_crest,
            )
            garment = f"{inner_shirt} worn over a fitted long-sleeved athletic compression layer"
        case "collared shirt":
            sleeves = "long-sleeved" if kit.goalkeeper else "short-sleeved"
            garment = shirt_sentence(
                kit,
                sleeves=sleeves,
                collar_style="classic turned-down knit polo collar with a short buttoned placket",
                with_crest=with_crest,
            )
        case "track jacket":
            garment = jacket_sentence(
                kit,
                with_crest=with_crest,
            )
        case "open jacket":
            jacket = jacket_sentence(
                kit,
                open_front=True,
                with_crest=False,
            )
            inner = shirt_sentence(
                kit,
                sleeves="long-sleeved" if kit.goalkeeper else "short-sleeved",
                with_crest=with_crest,
            )
            garment = f"{jacket} worn open over {inner}"
        case "high collar":
            garment = jacket_sentence(
                kit,
                high_collar=True,
                with_crest=with_crest,
            )
        case _:
            raise ValueError(f"Unknown look {look_name!r}")

    crop = shot.crop if shot else "face"
    gesture = shot.gesture if shot else None
    legacy_words = wear.words(crop=crop, gesture=gesture).split(", ")
    additions: list[str] = []
    if kit.shorts and kit.shorts_words() in legacy_words:
        additions.append(f"{fine_shade_name(None, kit.shorts)} athletic match shorts")
    if kit.goalkeeper and kit.gloves_words() in legacy_words:
        glove_shade = fine_shade_name(None, kit.gloves or "black")
        additions.append(f"padded {glove_shade} goalkeeper gloves")
    if extra != "none" and extra in legacy_words:
        additions.append(_a(extra))
    if not additions:
        return garment
    return f"{garment}, paired with {join_and(additions)}"


# FEAT-042 tailoring overrides, with the existing full layered wardrobe for other looks.

_K4_OUTFIT_SENTENCES: dict[str, str] = {
    "suit and tie": (
        "a sharply tailored {tone} worsted wool suit jacket over a crisp white cotton dress shirt"
        " with a structured collar and a {accent} silk necktie"
    ),
    "polo and jacket": (
        "an unzipped {tone} matte technical athletic warm-up jacket worn over a breathable "
        "{club} piqué-knit club polo shirt with a neat folded collar"
    ),
    "overcoat and suit": (
        "a structured {tone} tailored wool overcoat layered over a dark suit jacket, a crisp "
        "white collared dress shirt, and a neatly draped {accent} woven wool scarf"
    ),
    "open-collar blazer": (
        "a tailored {tone} wool-blend blazer with subtle weave texture over a crisp white cotton"
        " dress shirt worn with a relaxed open collar"
    ),
    "press trench coat": (
        "a structured beige cotton gabardine trench coat with crisp lapels layered over a "
        "fine-gauge {tone} merino turtleneck sweater"
    ),
    "double-breasted suit": (
        "a sharply tailored long-sleeved {tone} double-breasted worsted wool suit with peaked "
        "lapels over a crisp white cotton dress shirt with an open collar and no tie"
    ),
    "pinstripe suit": (
        "a sharply tailored long-sleeved {tone} chalk-pinstripe wool suit jacket over a sleek "
        "black cotton dress shirt with an open collar and no tie"
    ),
    "monochrome turtleneck suit": (
        "a sleek tailored long-sleeved {tone} wool suit jacket over a fine-knit black merino "
        "turtleneck sweater"
    ),
    "luxury suede jacket": (
        "a refined long-sleeved {tone} brushed suede jacket with clean tailored seams over a "
        "soft fine-gauge cashmere turtleneck sweater"
    ),
}

_K4_WORN_PROPS: dict[str, str] = {
    "whistle": "a matte-black coaching whistle hanging on a dark woven cord around {poss} neck",
    "lanyard": "a laminated press credential pass on a dark woven lanyard around {poss} neck",
    "wristwatch": "a classic metallic wristwatch visible at the sleeve cuff",
}


def _club_colours(home: Kit) -> dict[str, str]:
    _, shades, trim = kit_shades(home)
    accent = accent_colour(home)
    # Match the existing accent selection to its original RGB slot.
    accent_shade = fine_shade_name(None, accent)
    if accent in home.shirt:
        if home.pack_shirt is not None:
            pack = home.pack_shirt
            for rgb in (pack.body_rgb, *pack.pattern_rgbs):
                if colour_name(rgb) == accent:
                    accent_shade = fine_shade_name(rgb, accent)
                    break
        source = home.game_shirt
        if source is not None:
            _, slots = SHIRT_STYLES.get(source.style, ("mixed", (1,)))
            for slot in (2, *slots):
                rgb = source.colours[slot - 1]
                if colour_name(rgb) == accent:
                    accent_shade = fine_shade_name(rgb, accent)
                    break
    elif accent == home.trim:
        if home.game_shirt is not None:
            accent_shade = _slot_shade(home.game_shirt, 1)
        elif trim:
            accent_shade = trim
    return {"club": shades[0], "accent": accent_shade}


def _visible_prop(outfit: Outfit, shot: ResolvedShot | None) -> str:
    crop = shot.crop if shot else "face"
    if outfit.custom or not outfit.prop_visible(crop):
        return "none"
    return outfit.prop


def outfit_clothes_and_prop(
    outfit: Outfit, shot: ResolvedShot | None = None, *, woman: bool = False
) -> tuple[str, str]:
    """Return clothing prose and an early action sentence for the visible active prop.

    The caller places the latter immediately after the fully clothed wardrobe anchor.
    Custom text is passed through verbatim, without automatic accessories.
    """
    if outfit.custom:
        return outfit.custom, ""
    poss = "her" if woman else "his"
    home = outfit.home
    if outfit.look == "track jacket" and home is not None:
        text = jacket_sentence(home, with_crest=False)
    else:
        colours = _club_colours(home) if home is not None else {}
        template = _K4_OUTFIT_SENTENCES.get(outfit.look, OUTFIT_SENTENCES[outfit.look])
        values = {"tone": outfit.tone or "", **colours}
        for name, value in values.items():
            if value:
                template = template.replace("a {" + name + "}", _a(value))
        text = template.format(**values)

    prop = _visible_prop(outfit, shot)
    worn: list[str] = []
    if outfit.press_pass and prop != "lanyard":
        worn.append(_K4_WORN_PROPS["lanyard"].format(poss=poss))
    agent = outfit.role in AGENT_ROLES
    active = prop in HELD_PROPS or (agent and prop == "wristwatch")
    if prop != "none" and not active:
        template = _K4_WORN_PROPS.get(prop)
        worn.append(template.format(poss=poss) if template else prop_sentence(prop, woman=woman))
    if worn:
        text = f"{text}, with {join_and(worn)}"
    return text, integrated_prop_sentence(prop, woman=woman, agent=agent) if active else ""


def integrated_prop_sentence(prop: str, *, woman: bool = False, agent: bool = False) -> str:
    """Natural active-prop prose, including the approved Round-2 cuff and portfolio cues."""
    subj = "she" if woman else "he"
    poss = "her" if woman else "his"
    match prop:
        case "smartphone":
            return (
                f"In a relaxed upright posture, {subj} holds a sleek dark smartphone "
                "naturally in one hand near waist-to-chest height."
            )
        case "portfolio":
            return (
                f"Standing naturally upright, {subj} holds a slim dark leather document portfolio "
                f"cradled neatly against {poss} forearm at mid-chest level."
            )
        case "wristwatch" if agent:
            return (
                f"Standing with {poss} arms folded naturally across {poss} chest, {poss} tailored "
                "jacket cuff pulls back slightly to show a refined metallic wristwatch on "
                f"{poss} wrist."
            )
        case "notebook":
            return (
                f"In a poised upright press stance, {subj} holds an open reporter's spiral notebook "
                "in one hand and a pen in the other."
            )
        case "microphone":
            return (
                f"In a composed upright stance, {subj} holds a matte-black handheld interview "
                "microphone naturally at upper-chest height."
            )
        case "clipboard":
            return f"{subj.capitalize()} holds a clipboard in one hand in front of {poss} chest."
        case _:
            return ""


def wardrobe_posture_shot(outfit: Outfit, shot: ResolvedShot) -> ResolvedShot:
    """Suppress the folded-arms phrase already supplied by the agent's wristwatch action."""
    if (
        outfit.role in AGENT_ROLES
        and _visible_prop(outfit, shot) == "wristwatch"
        and shot.gesture == "crossed"
    ):
        return replace(shot, gesture="none")
    return shot
