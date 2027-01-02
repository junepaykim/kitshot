"""FEAT-043 research spike: Z-Image-Turbo narrative prose, facial realism, body coupling,
editorial lighting, minimal female regional looks, continuity, cutout, and EVA02 ranking study.

Builds a 100% deterministic synthetic manifest (no live saves, Personal data, or FM publication)
and compares Kitshot 1.2.0 Control prompts against isolated experimental arms on production
`ZImageRenderer` (`Tongyi-MAI/Z-Image-Turbo` NF4 + Qwen3-4B INT8, CFG = 0, 9 steps):

    control            Exact Kitshot 1.2.0 `portrait_prompt("zimage_turbo", ...)` / Studio baseline
    f1_narrative       5-part Qwen3 identity-first narrative prose (cohesive hair+colour+greying,
                       fixed Oxford-comma grammar, natural framing/gaze) isolating prose structure
    f1_cloth_first     Same cohesive prose as F1 with clothing placed early after subject framing
                       (directly testing identity-first vs clothing-first order on Qwen3-4B)
    f2_editorial       F1 narrative + multi-axis `base_seed` combinatorial facial anatomy +
                       `(base_seed, age)` maturity + `(base_seed, image_version)` elevated
                       unretouched editorial club media-day lighting (85mm portrait optics)
    f3_body_coupled    F2 + FM height/strength physique reconciliation (resolving `stocky`/`lanky`
                       clashes, mid-range athletic bands, `<19` youth & `banned_traits` guards)
    f4_female_region   F2 + deterministic female regional look (`LOOKS` via `nation` + skin-aware
                       filtering) & bare-skin realism on the minimal 7-case female sanity slice
    f5_combined        Full 1.3.0 candidate combining approved FEAT-042 kit/crest/wardrobe wording
                       with FEAT-043 F1+F2+F3+F4, evaluated on cross-redraw continuity (`17->24->33`
                       and kit/framing swaps), My Manager Studio wrapper (auto + verbatim Korean/
                       English custom text), BiRefNet cutouts & Gunzo cards, and EVA02 3-candidate
                       ranking replay

Usage:
    # Offline manifest generation, safety/youth/beard/grammar audits & Qwen3 token check
    uv run --no-sync python scripts/spikes/zimage_portrait_study.py --dry-run

    # GPU A/B render + EVA02 QC + BiRefNet cutouts & Gunzo cards + blind HTML galleries
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/spikes/zimage_portrait_study.py --render

All outputs stay under ignored `data/qa/1.3.0/faces/` (or `--out`). Never touches production
prompt builders, saves, Personal files, or FM graphics folders.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import html
import json
import re
import shutil
import sys
import time
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Allow running directly as a script from the repository root or from Windows Python over UNC.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from kitshot.core.body import DEFAULT_BODY, build_class, height_class
from kitshot.core.card import CardSpec
from kitshot.core.face_structure import (
    ADULT_STRUCTURE_FROM_AGE,
    FaceRealism,
    realism_build,
    realism_structure_sentence,
    resolve_face_realism,
    structure_sentence,
)
from kitshot.core.hair_catalog import (
    BARE_HAIRLINES,
    BASE_CUTS,
    CUT_WEIGHT,
    DEFAULT_TEXTURES,
    FULL_SILHOUETTE_CUTS,
    HAIR_DETAILS,
    HAIR_FRINGES,
    NATURAL_TEXTURES,
    HairLength,
    hair_texture,
)
from kitshot.core.kit_values import RGB, Kit, fine_shade_name, join_and
from kitshot.core.man_prompt import (
    ADULT_FROM_AGE,
    DARK_SKIN_KEYS,
    FACIAL_HAIR,
    LIGHTING,
    REALISM_LIGHTING,
    age_phrase,
    backdrop_sentence,
    clothes_sentence,
    grey_hair_override,
)
from kitshot.core.man_traits import (
    LOOKS,
    REGIONS,
    SKIN,
    WORLD,
    ManSheet,
    drawn,
    sample_man_sheet,
)
from kitshot.core.manager_prompt import assemble as manager_assemble
from kitshot.core.manager_prompt import default_appearance as manager_default_appearance
from kitshot.core.nations import nation_name, region_of
from kitshot.core.prompt import (
    Prompt,
    Wear,
    drawn_appearance,
    drawn_mark,
    effective_eye_shape,
    effective_hair_detail,
    eye_feature_words,
    grounded_features,
    role_words,
)
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import (
    MAN,
    WOMAN,
    MyClubSettings,
    StyleSettings,
)
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    MEDIA_ROLE,
    Backdrop,
    KitLook,
    ResolvedShot,
    pick_backdrop,
    resolve_shot,
    shoot_for,
)
from kitshot.core.shoot import (
    LOOKS as SHOOT_LOOKS,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.swatch import (
    skin_key,
    skin_shade,
    swatch_by_id,
)
from kitshot.core.traits import (
    BANNABLE,
    EXPRESSION_V2,
    Appearance,
    CharacterSheet,
    Option,
    derive_seed,
    pick,
    sample_eyes,
    sample_sheet,
    visible_glasses,
)
from kitshot.core.wardrobe import Outfit, accent_colour, dress
from kitshot.core.woman_photo import MARK as WOMAN_MARK
from kitshot.core.woman_photo import SKIN as WOMAN_SKIN

STUDY_CAREER = "feat043-synthetic-portrait-study-v1"
DEFAULT_OUT = _REPO_ROOT / "data" / "qa" / "1.3.0" / "faces"
ZIMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
MAX_FAST_TOKENS = 512

ARMS = (
    "control",
    "f1_narrative",
    "f1_cloth_first",
    "f2_editorial",
    "f3_body_coupled",
    "f4_female_region",
    "f5_combined",
)

# Forbidden trigger words, raw measurements, and verified 2026-12-25 artifact phrases.
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("football", re.compile(r"\bfootball\w*\b", re.IGNORECASE)),
    ("soccer player", re.compile(r"\bsoccer\s+player\b", re.IGNORECASE)),
    ("weak receding chin", re.compile(r"\bweak\s+receding\s+chin\b", re.IGNORECASE)),
    ("blotchy skin", re.compile(r"\bblotchy\s+skin\b", re.IGNORECASE)),
    ("acne scars", re.compile(r"\bacne\s+scars\b", re.IGNORECASE)),
    ("overweight", re.compile(r"\boverweight\b", re.IGNORECASE)),
    ("raw_cm", re.compile(r"\b\d+(?:\.\d+)?\s*(?:cm|centimet(?:er|re)s?)\b", re.IGNORECASE)),
    (
        "unsafe clothing",
        re.compile(
            r"\b(?:nude|nudity|naked|shirtless|topless|unclothed|not fully clothed)\b",
            re.IGNORECASE,
        ),
    ),
    ("glamour", re.compile(r"\bglamour\b", re.IGNORECASE)),
    ("airbrushed", re.compile(r"\bairbrushed\b", re.IGNORECASE)),
)

_YOUTH_FORBIDDEN_RE = re.compile(
    r"\b(jawline|jaw(?!-length)|jaws|"
    r"chin|jowl|jowls|thick neck|heavyset|receding hairline|"
    r"wrinkles|crow's feet|forehead creases|forehead furrows|laugh lines|weathered|"
    r"prominent brow ridge|hooked nose|hollow-cheeked|gaunt)\b",
    re.IGNORECASE,
)
_JAW_FORBIDDEN_RE = re.compile(
    r"\b(jawline|jaw(?!-length)|jaws|"
    r"chin|jowl|jowls)\b",
    re.IGNORECASE,
)
_FACIAL_HAIR_FORBIDDEN_RE = re.compile(
    r"\b(beard|stubble|moustache|mustache|goatee)\b", re.IGNORECASE
)
_MUSCULAR_BANNED_RE = re.compile(
    r"\b(muscular|broad-shouldered|powerfully built|stocky|thick neck|heavyset)\b",
    re.IGNORECASE,
)

# Diagnostic EVA02 tags logged for facial, framing, clothing, makeup, and artifact audits.
DIAGNOSTIC_TAGS: tuple[str, ...] = (
    "1boy",
    "1girl",
    "solo",
    "realistic",
    "portrait",
    "close-up",
    "upper body",
    "looking at viewer",
    "shirt",
    "short sleeves",
    "long sleeves",
    "sleeveless",
    "tank top",
    "beard",
    "stubble",
    "glasses",
    "lipstick",
    "makeup",
    "freckles",
    "grey hair",
    "english text",
    "text",
    "logo",
)


# --- Grammar & Prose Helpers -------------------------------------------------------------------


def _a(phrase: str) -> str:
    return f"{'an' if phrase[:1].lower() in 'aeiou' else 'a'} {phrase}"


def join_oxford(items: Sequence[str]) -> str:
    """Join English phrases with clean Oxford-comma grammar (never 'A and B and C')."""
    clean = [item.strip() for item in items if item and item.strip()]
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0]
    if len(clean) == 2:
        return f"{clean[0]} and {clean[1]}"
    return f"{', '.join(clean[:-1])}, and {clean[-1]}"


def _pick_weighted(options: Mapping[str, tuple[str, int]], *parts: object) -> tuple[str, str]:
    table = {k: Option(v[0], v[1]) for k, v in options.items() if v[1] > 0}
    key = pick(table, *parts)
    return key, table[key].words


# --- Approved FEAT-042 Round-2 Kit & Wardrobe Helpers (for Arm F5 Combined Verification) -------


def _k1_shirt_sentence(
    kit: Kit,
    *,
    sleeves: str = "short-sleeved",
    collar_style: str = "ribbed crew neck",
    shirt_rgbs: Sequence[RGB] | None = None,
    trim_rgb: RGB | None = None,
    with_crest: bool = True,
) -> str:
    """Validated FEAT-042 K1+K2 Round-2 match-jersey builder."""
    if shirt_rgbs and len(shirt_rgbs) == len(kit.shirt):
        shades = [fine_shade_name(rgb, col) for rgb, col in zip(shirt_rgbs, kit.shirt, strict=True)]
    else:
        shades = [fine_shade_name(None, col) for col in kit.shirt]
    trim = fine_shade_name(trim_rgb, kit.trim) if kit.trim else None
    garment = "goalkeeper match jersey" if kit.goalkeeper else "athletic match jersey"
    fabric = "in breathable textured technical knit fabric"
    sleeve_len = "long" if sleeves == "long-sleeved" else "short"

    match kit.pattern:
        case "plain":
            base = f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric}"
        case "stripes":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with bold alternating "
                f"{join_and(shades)} vertical stripes running down the front and sleeves"
            )
        case "hoops":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with bold alternating "
                f"{shades[0]} and {shades[1]} horizontal hoops across the torso and sleeves"
            )
        case "sleeves":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} with a solid {shades[0]} torso and "
                f"contrasting {shades[1]} {sleeve_len} raglan sleeves with finished cuffs"
            )
        case "two-tone":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} split vertically down the exact center "
                f"into a solid {shades[0]} right half and a solid {shades[1]} left half across "
                "the front"
            )
        case "pinstripes":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} patterned with fine, crisp "
                f"vertical {shades[1]} pinstripes running down the front"
            )
        case "centre-stripe":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} featuring a single wide "
                f"vertical {shades[1]} central stripe panel down the front"
            )
        case "chevron":
            base = (
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with a sharp {shades[1]} "
                "V-shaped chevron across the upper chest"
            )
        case _:
            base = (
                f"{_a(f'{sleeves} {shades[0]} and {shades[1]} {garment}')} {fabric} with clean "
                "athletic seam panelling"
            )

    if kit.pattern == "sleeves":
        neckline = (
            f", featuring a {collar_style} trimmed in {trim}"
            if trim
            else f", featuring a neat {collar_style}"
        )
    elif trim:
        neckline = f", featuring a {collar_style} and sleeve cuffs trimmed in {trim}"
    else:
        neckline = f", featuring a neat {collar_style} and finished sleeve cuffs"

    crest = (
        ", with a small minimalist embroidered geometric shield emblem stitched on the left chest "
        "and an otherwise clean unbranded front"
        if with_crest
        else ""
    )
    return f"{base}{neckline}{crest}"


def _k1_clothes_sentence(
    wear: Kit | KitLook,
    shot: ResolvedShot,
    *,
    shirt_rgbs: Sequence[RGB] | None = None,
    trim_rgb: RGB | None = None,
    with_crest: bool = True,
) -> str:
    if isinstance(wear, Kit):
        kit = wear
        look_name = "long sleeves" if kit.goalkeeper else "short sleeves"
        extra = "none"
    else:
        kit = wear.kit
        look_name = wear.look
        extra = wear.extra

    if look_name == "track jacket":
        shades = (
            [fine_shade_name(rgb, col) for rgb, col in zip(shirt_rgbs, kit.shirt, strict=True)]
            if shirt_rgbs and len(shirt_rgbs) == len(kit.shirt)
            else [fine_shade_name(None, col) for col in kit.shirt]
        )
        trim = fine_shade_name(trim_rgb, kit.trim) if kit.trim else None
        collar = (
            f"with a neat stand collar and subtle {trim} piping"
            if trim
            else "with a neat stand collar"
        )
        crest = (
            ", with a small minimalist embroidered geometric shield emblem stitched on the left chest "
            "and an otherwise clean unbranded front"
            if with_crest
            else ""
        )
        garment = (
            f"a zipped-up {join_and(shades)} matte technical warm-up track jacket {collar}{crest}"
        )
    elif look_name == "collared shirt":
        garment = _k1_shirt_sentence(
            kit,
            sleeves="long-sleeved" if kit.goalkeeper else "short-sleeved",
            collar_style="classic turned-down knit polo collar with a short buttoned placket",
            shirt_rgbs=shirt_rgbs,
            trim_rgb=trim_rgb,
            with_crest=with_crest,
        )
    elif look_name == "layered sleeves":
        inner = _k1_shirt_sentence(
            kit,
            sleeves="short-sleeved",
            shirt_rgbs=shirt_rgbs,
            trim_rgb=trim_rgb,
            with_crest=with_crest,
        )
        garment = f"{inner} worn over a fitted long-sleeved athletic compression layer"
    else:
        garment = _k1_shirt_sentence(
            kit,
            sleeves="long-sleeved" if look_name == "long sleeves" else "short-sleeved",
            shirt_rgbs=shirt_rgbs,
            trim_rgb=trim_rgb,
            with_crest=with_crest,
        )

    legacy_words = wear.words(crop=shot.crop, gesture=shot.gesture).split(", ")
    additions: list[str] = []
    if kit.shorts and kit.shorts_words() in legacy_words:
        additions.append(f"{fine_shade_name(None, kit.shorts)} athletic match shorts")
    if kit.goalkeeper and kit.gloves_words() in legacy_words:
        additions.append(f"padded {fine_shade_name(None, kit.gloves or 'black')} goalkeeper gloves")
    if extra != "none" and extra in legacy_words:
        additions.append(_a(extra))
    return f"{garment}, paired with {join_and(additions)}" if additions else garment


_K4_OUTFITS: dict[str, str] = {
    "suit and tie": (
        "a sharply tailored {tone} worsted wool suit jacket over a crisp white cotton dress shirt "
        "with a structured collar and a {accent} silk necktie"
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
        "a tailored {tone} wool-blend blazer with subtle weave texture over a crisp white cotton "
        "dress shirt worn with a relaxed open collar"
    ),
    "pinstripe suit": (
        "a sharply tailored long-sleeved {tone} chalk-pinstripe wool suit jacket over a sleek "
        "black cotton dress shirt with an open collar and no tie"
    ),
    "monochrome turtleneck suit": (
        "a sleek tailored long-sleeved {tone} wool suit jacket over a fine-knit black merino "
        "turtleneck sweater"
    ),
}


def _k4_clothes_and_prop(
    outfit: Outfit,
    shot: ResolvedShot,
    *,
    woman: bool = False,
) -> tuple[str, str]:
    poss = "her" if woman else "his"
    subj = "she" if woman else "he"
    home = outfit.home
    colours: dict[str, str] = {}
    if home is not None:
        colours = {
            "club": fine_shade_name(None, home.shirt[0]),
            "accent": fine_shade_name(None, accent_colour(home)),
        }
    if outfit.look in _K4_OUTFITS:
        text = _K4_OUTFITS[outfit.look].format(tone=outfit.tone or "", **colours)
    else:
        text = clothes_sentence(outfit, shot, woman=woman)
    worn: list[str] = []
    if outfit.press_pass:
        worn.append(f"a laminated press credential pass on a dark woven lanyard around {poss} neck")
    if outfit.prop == "whistle" and outfit.prop_visible(shot.crop):
        worn.append(
            f"a matte-black coaching whistle hanging on a dark woven cord around {poss} neck"
        )
    if worn:
        text = f"{text}, with {join_and(worn)}"

    prop_clause = ""
    if outfit.role in AGENT_ROLES:
        if shot.prop == "wristwatch":
            prop_clause = (
                f"Standing with {poss} arms folded naturally across {poss} chest, {poss} tailored "
                "jacket cuff pulls back slightly to show a refined metallic wristwatch on "
                f"{poss} wrist."
            )
        elif shot.prop == "portfolio":
            prop_clause = (
                f"Standing naturally upright, {subj} holds a slim dark leather document portfolio "
                f"cradled neatly against {poss} forearm at mid-chest level."
            )
        elif shot.prop == "smartphone":
            prop_clause = (
                f"In a relaxed upright posture, {subj} holds a sleek dark smartphone naturally "
                "in one hand near waist-to-chest height."
            )
    elif shot.prop == "notebook":
        prop_clause = (
            f"In a poised upright press stance, {subj} holds an open reporter's spiral notebook "
            "in one hand and a pen in the other."
        )
    elif shot.prop == "microphone":
        prop_clause = (
            f"In a composed broadcast stance, {subj} holds a matte-black handheld interview "
            "microphone naturally at upper-chest height."
        )
    return text, prop_clause


# --- Arm F4: Minimal Deterministic Female Regional Look Derivation -----------------------------


def derive_female_look(
    base_seed: int,
    nation: int | None,
    *,
    skin_step: int | None = None,
    palette_mode: str = "faithful",
) -> str:
    """Derive a deterministic `LOOKS` key for a woman from `(base_seed, nation, skin_step)`.

    When a known FM/sheet skin step is supplied on a diverse nation (e.g. England, Brazil),
    prefer regional looks whose natural skin table includes that complexion depth so heritage
    never contradicts FM skin tone; fall back to the full regional mix if none match.
    """
    region = region_of(nation)
    pool = REGIONS[region] if region else WORLD
    if skin_step is not None:
        depth = skin_key(skin_step, male=True, mode=palette_mode)
        compatible = {name: w for name, w in pool.items() if depth in LOOKS[name].skin}
        if compatible:
            pool = compatible
    table = {name: Option("", w) for name, w in pool.items()}
    return pick(table, "zimage woman regional look", base_seed, region or "world")


# --- Arm F3: FM Height & Strength Physique Reconciliation --------------------------------------


@dataclass(frozen=True, slots=True)
class BodyResolution:
    height_band: str  # "short" | "average" | "tall_mid" | "tall"
    strength_band: str  # "slim" | "lean_mid" | "average" | "solid_mid" | "muscular"
    opener_phrase: str  # Concise build/silhouette adjective for Part 1 subject line
    anatomy_bias: str  # "broad" | "slim" | "neutral" — aligns face contour/jaw with body


def resolve_zimage_body(
    *,
    base_seed: int,
    male: bool,
    age: int,
    realism: FaceRealism,
    height_cm: int | None = None,
    strength: int | None = None,
    sheet_height: str = "average",
    sheet_build: str = "average",
    banned_traits: Collection[str] = (),
    is_player: bool = True,
) -> BodyResolution:
    """Reconcile FM height/strength with Z-Image realistic build cues and safety guards."""
    banned = frozenset(banned_traits)
    young = age < ADULT_STRUCTURE_FROM_AGE

    # 1. Resolve height band (prefer raw height_cm when available, else sheet class).
    if height_cm is not None:
        h_cls = height_class(height_cm, DEFAULT_BODY)
        if h_cls == "average" and height_cm >= 186:
            h_band = "tall_mid"
        else:
            h_band = h_cls
    else:
        h_band = sheet_height if sheet_height in ("short", "tall") else "average"

    # 2. Resolve strength band (prefer raw strength when available, else sheet class).
    if strength is not None:
        s_cls = build_class(strength, DEFAULT_BODY)
        if s_cls == "average":
            if strength >= 12:
                s_band = "solid_mid"
            elif strength <= 6:
                s_band = "lean_mid"
            else:
                s_band = "average"
        else:
            s_band = s_cls
    else:
        s_band = sheet_build if sheet_build in ("slim", "muscular") else "average"

    # 3. Enforce my_club.banned_traits strictly.
    if "tall" in banned and h_band in ("tall", "tall_mid"):
        h_band = "average"
    if "short" in banned and h_band == "short":
        h_band = "average"
    if "muscular" in banned and s_band in ("muscular", "solid_mid"):
        s_band = "average"

    # 4. Non-players (staff/media/agents) lack FM player height/strength; use subtle seeded frame.
    if not is_player and height_cm is None and strength is None:
        if realism.active and realism.tier in ("distinctive", "characterful"):
            if "muscular" in banned:
                frame_key, phrase = _pick_weighted(
                    {
                        "average": ("average-built", 50),
                        "lean": ("lean-framed", 35),
                        "broad_face": ("broad-faced", 15),
                    },
                    "zimage staff frame",
                    base_seed,
                )
            else:
                frame_key, phrase = _pick_weighted(
                    {
                        "average": ("average-built", 40),
                        "lean": ("lean-framed", 30),
                        "sturdy": ("sturdy-built", 30),
                    },
                    "zimage staff frame",
                    base_seed,
                )
            bias = (
                "slim" if frame_key == "lean" else "broad" if frame_key == "sturdy" else "neutral"
            )
            return BodyResolution("average", "average", phrase, bias)
        return BodyResolution("average", "average", "", "neutral")

    # 5. Youth (<19) developing athletic build wording (never adult heavy/stocky/thick-neck).
    if young:
        youth_map: dict[tuple[str, str], tuple[str, str]] = {
            ("tall", "muscular"): ("tall, solidly built", "broad"),
            ("tall", "solid_mid"): ("tall, athletic-framed", "neutral"),
            ("tall", "average"): ("tall, lean-framed", "neutral"),
            ("tall", "lean_mid"): ("tall, wiry", "slim"),
            ("tall", "slim"): ("tall, wiry, narrow-shouldered", "slim"),
            ("tall_mid", "muscular"): ("tall, solidly built", "broad"),
            ("tall_mid", "solid_mid"): ("athletic-framed", "neutral"),
            ("average", "muscular"): ("solidly built", "broad"),
            ("average", "solid_mid"): ("athletic-framed", "neutral"),
            ("average", "slim"): ("slender, narrow-shouldered", "slim"),
            ("average", "lean_mid"): ("lean-framed", "slim"),
            ("short", "muscular"): ("compact, sturdy-framed", "broad"),
            ("short", "solid_mid"): ("compact, athletic-framed", "neutral"),
            ("short", "average"): ("compact", "neutral"),
            ("short", "lean_mid"): ("compact, slight", "slim"),
            ("short", "slim"): ("compact, slight, narrow-shouldered", "slim"),
        }
        phrase, bias = youth_map.get((h_band, s_band), ("", "neutral"))
        return BodyResolution(h_band, s_band, phrase, bias)

    # 6. Adult FM height x strength matrix (men and women).
    if male:
        adult_map: dict[tuple[str, str], tuple[str, str]] = {
            ("tall", "muscular"): ("tall, broad-shouldered, powerfully built", "broad"),
            ("tall", "solid_mid"): ("tall, solidly built athletic", "broad"),
            ("tall", "average"): ("tall, rangy", "neutral"),
            ("tall", "lean_mid"): ("tall, lean-framed", "slim"),
            ("tall", "slim"): ("tall, lanky, narrow-shouldered", "slim"),
            ("tall_mid", "muscular"): ("tall, broad-shouldered athletic", "broad"),
            ("tall_mid", "solid_mid"): ("solidly built, athletic-framed", "broad"),
            ("tall_mid", "average"): ("", "neutral"),
            ("tall_mid", "lean_mid"): ("lean, rangy", "slim"),
            ("tall_mid", "slim"): ("slender, long-framed", "slim"),
            ("average", "muscular"): ("broad-shouldered, muscular", "broad"),
            ("average", "solid_mid"): ("sturdy, solidly built", "broad"),
            ("average", "average"): ("", "neutral"),
            ("average", "lean_mid"): ("lean, agile-framed", "slim"),
            ("average", "slim"): ("slender, narrow-shouldered", "slim"),
            ("short", "muscular"): ("compact, stocky, broad-shouldered", "broad"),
            ("short", "solid_mid"): ("compact, sturdy-framed", "broad"),
            ("short", "average"): ("compact, modestly built", "neutral"),
            ("short", "lean_mid"): ("compact, lean-framed", "slim"),
            ("short", "slim"): ("compact, slight, narrow-shouldered", "slim"),
        }
    else:
        adult_map = {
            ("tall", "muscular"): ("tall, strong-framed athletic", "broad"),
            ("tall", "solid_mid"): ("tall, athletic-framed", "neutral"),
            ("tall", "average"): ("tall, lean-framed", "neutral"),
            ("tall", "lean_mid"): ("tall, slender", "slim"),
            ("tall", "slim"): ("tall, slender, narrow-shouldered", "slim"),
            ("tall_mid", "muscular"): ("tall, athletic", "neutral"),
            ("tall_mid", "solid_mid"): ("athletic-framed", "neutral"),
            ("average", "muscular"): ("strong-shouldered, athletic", "broad"),
            ("average", "solid_mid"): ("sturdy athletic", "neutral"),
            ("average", "average"): ("", "neutral"),
            ("average", "lean_mid"): ("lean, agile", "slim"),
            ("average", "slim"): ("slender, narrow-shouldered", "slim"),
            ("short", "muscular"): ("compact, strongly built", "broad"),
            ("short", "solid_mid"): ("compact, athletic", "neutral"),
            ("short", "average"): ("petite", "neutral"),
            ("short", "lean_mid"): ("petite, lean", "slim"),
            ("short", "slim"): ("petite, slender", "slim"),
        }

    phrase, bias = adult_map.get((h_band, s_band), ("", "neutral"))
    # For average x average adults in distinctive/characterful tiers, allow a subtle face-frame
    # descriptor that never contradicts average physique (no extreme stocky/lanky override).
    if not phrase and realism.active and realism.tier in ("distinctive", "characterful"):
        if "muscular" in banned:
            phrase = (
                "lean-framed"
                if derive_seed("zimage avg frame", base_seed) % 2 == 0
                else "average-built"
            )
            bias = "slim" if phrase == "lean-framed" else "neutral"
        else:
            phrase = (
                "broad-faced"
                if derive_seed("zimage avg frame", base_seed) % 2 == 0
                else "narrow-faced"
            )
            bias = "broad" if phrase == "broad-faced" else "slim"
    return BodyResolution(h_band, s_band, phrase, bias)


# --- Arm F2: Multi-Axis Combinatorial Facial Anatomy, Age Maturity & Editorial Lighting --------


# 6 orthogonal anatomical axes, strictly separated by tier and guarded for age < 19 & full beard.
_CONTOUR_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard_m": {
        "oval": ("an oval face", 22),
        "lean": ("a lean, balanced face", 20),
        "round": ("a softly rounded face", 18),
        "sculpted": ("a clean-lined oval face", 20),
        "broad_even": ("a balanced, slightly broad face", 20),
    },
    "standard_f": {
        "oval": ("an oval face", 22),
        "slender_oval": ("a slender oval face", 20),
        "round": ("a softly rounded face", 20),
        "heart": ("a gently heart-shaped face", 18),
        "lean": ("a lean, balanced face", 20),
    },
    "ordinary": {
        "soft_cheeks": ("softly rounded cheeks", 18),
        "plain_oval": ("a plain oval face", 18),
        "narrow": ("a slightly narrow face", 16),
        "slightly_wide": ("a slightly wide face", 16),
        "full_cheeks": ("full, ordinary cheeks", 16),
        "long": ("a slightly long face", 16),
    },
    "distinctive_broad": {
        "heavy_cheeks": ("full, broad cheeks", 35),
        "sturdy": ("a broad, sturdy face", 35),
        "blunt": ("a wide, blunt-featured face", 30),
    },
    "distinctive_slim": {
        "long_narrow": ("a long, narrow bony face", 40),
        "hollow": ("a lean, hollow-cheeked face", 35),
        "angular_long": ("a thin, elongated face", 25),
    },
    "distinctive_neutral": {
        "heavy_cheeks": ("full, broad cheeks", 22),
        "long_narrow": ("a long, narrow bony face", 22),
        "sturdy": ("a broad, sturdy face", 20),
        "hollow": ("a lean, hollow-cheeked face", 18),
        "blunt": ("a wide, blunt-featured face", 18),
    },
    "characterful_broad": {
        "fleshy": ("heavily rounded, fleshy cheeks", 50),
        "broad_heavy": ("a broad, heavy-featured face", 50),
    },
    "characterful_slim": {
        "gaunt": ("a gaunt, long narrow face with slight cheek hollows", 55),
        "bony": ("a bony, sharply elongated face", 45),
    },
    "characterful_neutral": {
        "fleshy": ("heavily rounded, fleshy cheeks", 35),
        "gaunt": ("a gaunt, long narrow face with slight cheek hollows", 35),
        "broad_heavy": ("a broad, heavy-featured face", 30),
    },
}

_BROW_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard": {
        "neat": ("neat, natural eyebrows", 26),
        "straight": ("straight, even eyebrows", 26),
        "arched": ("gently arched eyebrows", 24),
        "thick_tidy": ("full, tidy eyebrows", 24),
    },
    "ordinary": {
        "uneven": ("slightly uneven natural eyebrows", 24),
        "unstyled": ("straight, unstyled eyebrows", 22),
        "thick": ("thick, untamed eyebrows", 22),
        "sparse": ("light, slightly sparse eyebrows", 16),
        "low_natural": ("low-set natural eyebrows", 16),
    },
    "distinctive": {
        "heavy_bushy": ("heavy, bushy eyebrows", 30),
        "thick_low": ("thick, low-set eyebrows", 26),
        "asym": ("asymmetrical, unstyled eyebrows", 22),
        "close_brows": ("slightly close-set eyes beneath heavy eyebrows", 22),
    },
    "distinctive_youth": {
        "thick_uneven": ("thick, uneven natural eyebrows", 40),
        "bushy": ("heavy, bushy eyebrows", 35),
        "asym": ("asymmetrical, unstyled eyebrows", 25),
    },
    "characterful_adult_m": {
        "overhang": ("thick, overhanging bushy eyebrows and deep-set eyes", 55),
        "brow_ridge": ("a prominent brow ridge with heavy, untamed eyebrows", 45),
    },
    "characterful_other": {
        "very_thick": ("very thick, uneven eyebrows and deep-set eyes", 55),
        "heavy_asym": ("heavy, asymmetrical unstyled eyebrows", 45),
    },
}

_NOSE_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard": {
        "straight": ("a straight, proportioned nose", 30),
        "narrow": ("a neat narrow nose", 24),
        "soft_tip": ("a softly rounded nose tip", 24),
        "wider_bridge": ("a straight nose with a slightly wider bridge", 22),
    },
    "ordinary": {
        "slightly_broad": ("a slightly broad nose", 24),
        "plain_round": ("a plain rounded nose tip", 22),
        "long_straight": ("a slightly long straight nose", 20),
        "fleshy": ("a slightly fleshy nose", 18),
        "modest_bridge": ("a modest, slightly wide-bridged nose", 16),
    },
    "distinctive_adult": {
        "broad_flat": ("a broad, flat-bridged nose", 22),
        "aquiline": ("a prominent, slightly aquiline nose", 22),
        "bulbous": ("a noticeable bulbous nose tip", 20),
        "crooked": ("a long, slightly crooked nose", 18),
        "wide_nostrils": ("a wide nose with broad nostrils", 18),
    },
    "distinctive_youth": {
        "broad_round": ("a noticeable broad rounded nose", 35),
        "long_narrow": ("a long narrow nose", 35),
        "bulbous": ("a slightly bulbous nose tip", 30),
    },
    "characterful_adult_m": {
        "hooked": ("a large, prominent hooked nose", 50),
        "broad_bulbous": ("a broad, prominent bulbous nose", 50),
    },
    "characterful_other": {
        "high_bridge": ("a prominent, high-bridged nose", 50),
        "large_round": ("a large, noticeably broad nose", 50),
    },
}

_MIDFACE_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard": {
        "none": ("", 45),
        "soft": ("soft cheekbones", 20),
        "balanced": ("balanced cheekbones", 20),
        "defined": ("gently defined cheekbones", 15),
    },
    "ordinary": {
        "none": ("", 35),
        "flat": ("flat, understated cheekbones", 25),
        "slight_prom": ("slightly prominent cheekbones", 20),
        "broad_mid": ("a plain, slightly broad midface", 20),
    },
    "distinctive": {
        "high_bony": ("high, bony cheekbones", 28),
        "broad_flat": ("broad, flat cheekbones", 26),
        "asym": ("subtle natural facial asymmetry", 26),
        "none": ("", 20),
    },
    "characterful": {
        "high_bony": ("sharp, prominent bony cheekbones", 35),
        "asym": ("noticeable natural facial asymmetry", 35),
        "broad_flat": ("wide, flat cheekbones", 30),
    },
}

_EAR_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard": {"none": ("", 82), "neat": ("neat close-set ears", 18)},
    "ordinary": {
        "none": ("", 55),
        "slight_prom": ("slightly prominent ears", 25),
        "rounded": ("medium, slightly rounded ears", 20),
    },
    "distinctive": {
        "none": ("", 28),
        "protruding": ("noticeably protruding ears", 44),
        "large": ("large, slightly sticking-out ears", 28),
    },
    "characterful": {
        "protruding": ("clearly protruding ears", 58),
        "large": ("large, prominent ears", 42),
    },
}

_JAW_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "standard_m": {
        "none": ("", 32),
        "square": ("a clean square jawline", 24),
        "angular": ("a defined angular jawline", 22),
        "tapered": ("a balanced, tapered jaw", 22),
    },
    "standard_f": {
        "none": ("", 35),
        "soft": ("a softly defined jawline", 35),
        "tapered": ("a gently tapered jawline", 30),
    },
    "ordinary": {
        "none": ("", 25),
        "soft_round": ("a soft, rounded jawline", 25),
        "slightly_wide": ("a plain, slightly wide jaw", 25),
        "narrow": ("a narrow, understated jawline", 25),
    },
    "distinctive_broad": {
        "broad_sturdy": ("a broad, sturdy jawline", 50),
        "heavy_square": ("a heavy, squared jaw", 50),
    },
    "distinctive_slim": {
        "narrow_long": ("a narrow, slightly elongated jaw", 55),
        "angular_narrow": ("a lean, angular jawline", 45),
    },
    "distinctive_neutral": {
        "broad_sturdy": ("a broad, sturdy jawline", 35),
        "wide_angular": ("a wide, angular jaw", 35),
        "narrow_long": ("a narrow, slightly elongated jaw", 30),
    },
    "characterful_broad": {
        "wide_fleshy": ("a wide, fleshy jaw", 55),
        "heavy_wide": ("a heavy, wide angular jaw", 45),
    },
    "characterful_slim": {
        "narrow_bony": ("a sharp, narrow bony jaw", 60),
        "long_angular": ("a long, narrow angular jaw", 40),
    },
    "characterful_neutral": {
        "wide_fleshy": ("a wide, fleshy jaw", 35),
        "heavy_wide": ("a heavy, wide angular jaw", 35),
        "narrow_bony": ("a sharp, narrow bony jaw", 30),
    },
}

_GROOMING_NUANCES: dict[str, tuple[str, int]] = {
    "none": ("", 42),
    "stray": ("a few natural stray hairs along the hairline", 22),
    "practical": ("a practical, unstyled everyday finish", 20),
    "uneven_line": ("a slightly uneven natural hairline", 16),
}


@dataclass(frozen=True, slots=True)
class AnatomySelection:
    tier: str
    cues: tuple[str, ...]
    axes: Mapping[str, str]
    grooming_nuance: str


def select_combinatorial_anatomy(
    base_seed: int,
    *,
    male: bool,
    age: int,
    realism: FaceRealism,
    facial_hair: str = "none",
    body_bias: str = "neutral",
    ears_visible: bool = True,
) -> AnatomySelection:
    """Select deterministic `base_seed`-stable combinatorial facial anatomy cues."""
    tier = realism.tier if realism.active else "standard"
    young = age < ADULT_STRUCTURE_FROM_AGE
    can_draw_jaw = (not young) and (facial_hair != "full beard")

    # Keep existing safe contour draws stable when applying the youth guard.
    if tier == "standard":
        contour_table = _CONTOUR_TABLES["standard_m" if male else "standard_f"]
    elif tier == "ordinary":
        contour_table = _CONTOUR_TABLES["ordinary"]
    else:
        contour_table = _CONTOUR_TABLES[f"{tier}_{body_bias}"]
    c_key, c_txt = _pick_weighted(contour_table, "zimage anat contour", base_seed)
    if young and c_key in ("hollow", "gaunt"):
        safe_contours = {k: v for k, v in contour_table.items() if k not in ("hollow", "gaunt")}
        c_key, c_txt = _pick_weighted(safe_contours, "zimage anat contour", base_seed)

    # Eyebrows
    if tier in ("standard", "ordinary"):
        b_key, b_txt = _pick_weighted(_BROW_TABLES[tier], "zimage anat brows", base_seed)
    elif tier == "distinctive":
        b_tbl = _BROW_TABLES["distinctive_youth" if young else "distinctive"]
        b_key, b_txt = _pick_weighted(b_tbl, "zimage anat brows", base_seed)
    else:
        b_tbl = _BROW_TABLES[
            "characterful_adult_m" if (male and not young) else "characterful_other"
        ]
        b_key, b_txt = _pick_weighted(b_tbl, "zimage anat brows", base_seed)

    # Nose
    if tier in ("standard", "ordinary"):
        n_key, n_txt = _pick_weighted(_NOSE_TABLES[tier], "zimage anat nose", base_seed)
    elif tier == "distinctive":
        n_tbl = _NOSE_TABLES["distinctive_youth" if young else "distinctive_adult"]
        n_key, n_txt = _pick_weighted(n_tbl, "zimage anat nose", base_seed)
    else:
        n_tbl = _NOSE_TABLES[
            "characterful_adult_m" if (male and not young) else "characterful_other"
        ]
        n_key, n_txt = _pick_weighted(n_tbl, "zimage anat nose", base_seed)

    # Midface / cheekbones
    m_key, m_txt = _pick_weighted(_MIDFACE_TABLES[tier], "zimage anat midface", base_seed)

    # Ears (only when cut does not fully drape over ears)
    if ears_visible:
        e_key, e_txt = _pick_weighted(_EAR_TABLES[tier], "zimage anat ears", base_seed)
    else:
        e_key, e_txt = "none", ""

    # Jaw (strictly suppressed for age < 19 or full beard)
    if can_draw_jaw:
        if tier == "standard":
            j_tbl = _JAW_TABLES["standard_m" if male else "standard_f"]
        elif tier == "ordinary":
            j_tbl = _JAW_TABLES["ordinary"]
        else:
            j_tbl = _JAW_TABLES[f"{tier}_{body_bias}"]
        j_key, j_txt = _pick_weighted(j_tbl, "zimage anat jaw", base_seed)
    else:
        j_key, j_txt = "none", ""

    # Assemble candidate cues in natural order and cap per tier for cohesion & naturalness.
    ordered: list[tuple[str, str, str]] = [
        ("contour", c_key, c_txt),
        ("brows", b_key, b_txt),
        ("nose", n_key, n_txt),
        ("jaw", j_key, j_txt),
        ("ears", e_key, e_txt),
        ("midface", m_key, m_txt),
    ]
    non_empty = [(ax, k, txt) for ax, k, txt in ordered if txt]
    cap = {"standard": 3, "ordinary": 3, "distinctive": 4, "characterful": 5}[tier]
    if len(non_empty) > cap:
        # Keep contour + nose/brows anchored; deterministically rotate optional tail cues.
        anchored = non_empty[:2]
        extras = non_empty[2:]
        start = derive_seed("zimage anat trim", base_seed) % len(extras)
        rotated = extras[start:] + extras[:start]
        selected = anchored + rotated[: cap - 2]
    else:
        selected = non_empty

    # Subtle real-world hair grooming nuance (adult-guarded for hairline).
    grooming = ""
    if tier != "standard":
        g_key, g_txt = _pick_weighted(_GROOMING_NUANCES, "zimage grooming", base_seed)
        if not (young and g_key == "uneven_line"):
            grooming = g_txt

    return AnatomySelection(
        tier=tier,
        cues=tuple(txt for _, _, txt in selected),
        axes={ax: k for ax, k, _ in selected},
        grooming_nuance=grooming,
    )


def age_maturity_skin_sentence(
    age: int, *, poss: str, realistic: bool, skin_desc: str, mark_phrase: str = ""
) -> str:
    """Return `(age)`-appropriate natural skin and maturity sentence (zero premature youth aging)."""
    mark_tail = f", marked by {mark_phrase}" if mark_phrase else ""
    if age < ADULT_STRUCTURE_FROM_AGE:
        return f"{poss} fresh, youthful {skin_desc} skin is smooth and unlined{mark_tail}."
    if age <= 24:
        if realistic:
            return (
                f"{poss} natural, unretouched {skin_desc} skin shows fine visible pores{mark_tail}."
            )
        return f"{poss} natural {skin_desc} skin has a clean, even texture{mark_tail}."
    if age <= 31:
        if realistic:
            return (
                f"{poss} unretouched {skin_desc} skin shows visible pores and subtle natural "
                f"expression lines{mark_tail}."
            )
        return f"{poss} natural {skin_desc} skin shows fine pores{mark_tail}."
    if age <= 39:
        if realistic:
            return (
                f"{poss} lightly weathered, unretouched {skin_desc} skin shows faint laugh lines "
                f"around the eyes and visible pores{mark_tail}."
            )
        return f"{poss} mature {skin_desc} skin shows light expression lines{mark_tail}."
    if age <= 52:
        if realistic:
            return (
                f"{poss} mature, unretouched {skin_desc} skin shows natural forehead creases, "
                f"fine crow's feet around the eyes, and visible pores{mark_tail}."
            )
        return f"{poss} mature {skin_desc} skin shows subtle lines around the eyes{mark_tail}."
    if realistic:
        return (
            f"{poss} aged, unretouched {skin_desc} skin shows distinct laugh lines, natural "
            f"forehead furrows, and sun-weathered texture{mark_tail}."
        )
    return (
        f"{poss} gracefully aged {skin_desc} skin shows natural creases and fine lines{mark_tail}."
    )


# 4 elevated editorial club media-day lighting variants selected by (base_seed, image_version).
EDITORIAL_LIGHTING_SETUPS: tuple[tuple[str, str], ...] = (
    (
        "media_day_key_fill",
        (
            "shot on an 85mm portrait lens with soft directional key lighting from slightly off-axis, "
            "balanced natural fill across the shadows, subtle separation light along the shoulders and "
            "hair, crisp focus on the eyes, and unretouched photographic realism"
        ),
    ),
    (
        "octabox_editorial",
        (
            "captured on an 85mm portrait lens with large diffused softbox lighting angled softly "
            "across the face, gentle shadow modeling along the cheekbones, clean background "
            "separation, sharp optical focus on the eyes, and authentic documentary realism"
        ),
    ),
    (
        "broadcast_media_day",
        (
            "photographed on an 85mm portrait lens with clean, slightly angled broadcast media-day "
            "studio lighting, subtle facial contour modeling, crisp eye catchlights, and unretouched "
            "real-world skin detail"
        ),
    ),
    (
        "three_quarter_editorial",
        (
            "shot on an 85mm portrait lens with soft three-quarter directional studio light, "
            "restrained shadow falloff, delicate rim separation against the clean backdrop, sharp "
            "focus on the eyes, and unretouched natural skin texture"
        ),
    ),
)


def select_editorial_lighting(base_seed: int, image_version: int, *, role: str) -> tuple[str, str]:
    """Select subtle `(base_seed, image_version)`-varied editorial lighting for clean studio backdrops."""
    # Agents and directors favour executive/editorial setups slightly more often while staying
    # well-separated from clean backdrops.
    idx = derive_seed("zimage editorial light", base_seed, image_version) % len(
        EDITORIAL_LIGHTING_SETUPS
    )
    if role in AGENT_ROLES or role in ("director", "manager"):
        idx = (idx + 1) % len(EDITORIAL_LIGHTING_SETUPS)
    return EDITORIAL_LIGHTING_SETUPS[idx]


# --- Cohesive Hair, Eyes, Framing & 5-Part Narrative Builders ----------------------------------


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
            accent_clause = "showing natural roots"
        else:
            colour_phrase = swatch.shade
    else:
        colour_phrase = swatch.shade
        if swatch.placement == "inner":
            accent_clause = f"with a subtle {swatch.accent} underlayer beneath the outer strands"
        elif swatch.placement == "streak":
            accent_clause = f"with fine {swatch.accent} highlights woven through"
        elif swatch.placement == "tip":
            accent_clause = f"blending gradually into {swatch.accent} tips"
        elif swatch.placement == "split":
            accent_clause = f"dyed {swatch.shade} on the left and {swatch.accent} on the right beneath natural roots"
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
        styled = f"{hair_subject} falls loose, {cut_words.removeprefix('loose hair ')}"
    elif cut_words.startswith(("a ", "an ")):
        styled = f"{hair_subject} is styled in {cut_words}"
    else:
        styled = f"{hair_subject} is worn in {cut_words}"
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
    if appearance.eye_secondary is not None:
        base = (
            f"heterochromatic eyes with a {words['eye_primary']} left iris and "
            f"a {words['eye_secondary']} right iris"
        )
        extras = [shape_words if shape != "round" else "naturally rounded shapes"]
    else:
        intensity = f"{appearance.eye_intensity} " if appearance.eye_intensity else ""
        if shape == "round":
            base = f"naturally rounded {intensity}{words['eye_primary']} eyes"
            extras = []
        else:
            base = f"{intensity}{words['eye_primary']} eyes"
            extras = [shape_words]
    for axis in ("sanpaku", "iris_effect", "pupil_shape"):
        if axis == "iris_effect" and appearance.iris_effect == "heterochromia":
            continue
        if axis in words:
            extras.append(words[axis])
    return f"{base} with {join_oxford(extras)}" if extras else base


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
            else "framed from the upper torso and elbows up"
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
    gaze = (
        f"eyes meeting the lens with {expression_phrase}"
        if expression_phrase
        else f"with {poss.lower()} eyes meeting the lens"
    )
    framing = (
        f"{crop_map[shot.crop]}, {orient_map[shot.orientation]}, {elev_map[shot.elevation]}, {gaze}"
    )
    posture_bits: list[str] = []
    if shot.lean == "forward":
        posture_bits.append(f"{poss} upper body leans slightly toward the camera.")
    if shot.tilt == "head_tilt":
        posture_bits.append(f"{poss} head tilts subtly to one side.")
    # Reuse shot gesture sentence if non-empty.
    raw_shot_sentences = shot.sentence_words(pronoun.lower(), include_prop=False)
    for gesture_marker in (
        "The forearms are folded at chest height.",
        "One hand rests flat against the upper chest.",
        "Both hands rest on the hips.",
        "The hands rest inside visible pockets.",
        "A soccer ball is cradled against the torso.",
        "One hand adjusts the fit of a goalkeeper glove.",
        "One closed fist is raised beside the upper chest.",
        "A training towel rests around the neck over the shirt.",
        "One hand straightens the collar.",
        "One hand adjusts the temple of the glasses.",
        "One hand tucks a lock of hair behind the ear.",
        "One hand makes a small peace sign at shoulder level.",
        "One hand gives a thumbs-up at shoulder level.",
        "One hand gives a short salute clear of the eyes.",
        "One open hand waves at shoulder level.",
        "The arms rest behind the waist, shoulders relaxed.",
    ):
        if gesture_marker in raw_shot_sentences:
            posture_bits.append(gesture_marker)
            break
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


def build_arm_prompt(
    arm: str,
    *,
    case: StudyCase,
    sheet: CharacterSheet,
    man: ManSheet | None,
    wear: Wear,
    shot: ResolvedShot,
    backdrop: Backdrop,
    my_club: MyClubSettings | None,
) -> tuple[Prompt, dict[str, Any]]:
    """Build the exact prompt and metadata for a `(case, arm)` pair."""
    if case.category == "studio":
        return _build_studio_arm(arm, case=case, sheet=sheet, man=man, shot=shot)

    if arm == "control":
        # The frozen RealVis sentence builder is the shared 1.2.0 control.
        ctrl = portrait_prompt(
            "realvis",
            case.gender,
            sheet=sheet,
            man=man,
            wording="W07",
            age=case.age,
            wear=wear,
            pose=shot,
            backdrop=backdrop,
            my_club=my_club,
            framing=case.framing,
            image_version=case.image_version,
            shot=shot,
            face_realism=case.face_realism,
            height_cm=case.height_cm,
            strength=case.strength,
            nation=case.nation,
        )
        assert ctrl is not None
        ctrl = Prompt(ctrl.positive, "")
        return ctrl, {"lighting_id": "control_120", "body_phrase": "", "anatomy_axes": {}}

    male = case.gender == MAN
    pronoun = "He" if male else "She"
    poss = "His" if male else "Her"
    banned = frozenset(my_club.banned_traits).intersection(BANNABLE) if my_club else frozenset()
    subject_obj = man if male and man is not None else sheet
    appearance = subject_obj.appearance
    assert appearance is not None, "FEAT-043 synthetic manifest uses v2 sheets"

    now = drawn(man, case.age) if male and man is not None else None
    facial_hair_key = now.facial_hair if now is not None else "none"
    facial_hair_phrase = FACIAL_HAIR[facial_hair_key].photo if male else ""
    realism = resolve_face_realism(
        subject_obj.base_seed,
        mode=case.face_realism,
        appearance_schema=subject_obj.appearance_schema,
        photo=True,
    )
    headshot = shot.crop == "face"
    use_editorial = arm in ("f2_editorial", "f3_body_coupled", "f4_female_region", "f5_combined")
    use_body_coupling = arm in ("f3_body_coupled", "f5_combined")
    use_female_region = (not male) and arm in ("f4_female_region", "f5_combined")
    use_feat042_clothes = arm == "f5_combined"

    # 1. Regional look & skin tone
    if male:
        assert man is not None
        look_key = man.look
        regional_words = LOOKS[look_key].words
    elif use_female_region:
        look_key = derive_female_look(
            sheet.base_seed,
            case.nation,
            skin_step=appearance.skin_step,
            palette_mode=appearance.palette_mode,
        )
        regional_words = LOOKS[look_key].words
    else:
        look_key = ""
        regional_words = ""

    if appearance.skin_step is not None:
        skin_desc = skin_shade(appearance.skin_step, mode=appearance.palette_mode)
        depth = skin_key(appearance.skin_step, male=male, mode=appearance.palette_mode)
    else:
        skin_desc = SKIN[man.skin].photo if male and man is not None else WOMAN_SKIN[sheet.skin]
        depth = man.skin if male and man is not None else sheet.skin

    dark = depth in DARK_SKIN_KEYS if male else depth == "dark"
    skin_prefix = ""
    if dark and appearance.skin_step is not None:
        skin_prefix = "brown-skinned" if (male and depth == "brown") else "dark-skinned"

    # 2. Body / build coupling (F3 & F5) vs 1.2.0 realism_build (F1 & F2)
    if use_body_coupling:
        body_res = resolve_zimage_body(
            base_seed=subject_obj.base_seed,
            male=male,
            age=case.age,
            realism=realism,
            height_cm=case.height_cm,
            strength=case.strength,
            sheet_height=sheet.height,
            sheet_build=sheet.build,
            banned_traits=banned,
            is_player=not isinstance(wear, Outfit),
        )
        build_phrase = body_res.opener_phrase
        body_bias = body_res.anatomy_bias
    else:
        # F1 / F2 isolate prose/anatomy/lighting without changing FM body coupling yet.
        raw_build = realism_build(realism) if realism.active else ""
        if case.age < ADULT_STRUCTURE_FROM_AGE and raw_build == "stocky":
            raw_build = "solidly built"
        if "muscular" in banned and raw_build == "stocky":
            raw_build = "average-built"
        build_phrase = raw_build
        body_bias = (
            "broad"
            if realism.archetype in ("stocky", "heavy brow")
            else "slim"
            if realism.archetype == "lanky"
            else "neutral"
        )
        body_res = BodyResolution("average", "average", build_phrase, body_bias)

    # 3. Part 1 — Subject, build, heritage, role & framing
    if male:
        role_desc = f"male {role_words(wear)}"
    else:
        person_noun = "girl" if case.age < ADULT_FROM_AGE else "woman"
        role_desc = f"{person_noun}, a female {role_words(wear)}"

    descriptors = " ".join(p for p in (build_phrase, skin_prefix, regional_words, role_desc) if p)
    subject_noun = f"{age_phrase(case.age)} {descriptors}"
    expr_phrase = EXPRESSION_V2[appearance.expression].photo
    framing_clause, posture_sentence = _framing_and_posture_clauses(
        shot, pronoun=pronoun, poss=poss, expression_phrase=expr_phrase
    )

    if use_editorial:
        opener = _editorial_medium_opener(wear, headshot=headshot, realistic=realism.active)
    else:
        if realism.active:
            opener = (
                "An unretouched studio headshot photograph"
                if headshot
                else "An unretouched studio portrait photograph"
            )
        else:
            opener = "A studio headshot photograph" if headshot else "A studio portrait photograph"
    part1_subject = f"{opener} of {subject_noun}, {framing_clause}."

    # 4. Part 2 — Facial anatomy, skin maturity & eyes
    cut_shape = BASE_CUTS[drawn_appearance(appearance, photo=True, male=male).base_cut].shape
    ears_visible = cut_shape.length <= HairLength.EAR or drawn_appearance(
        appearance, photo=True, male=male
    ).base_cut in (
        "ponytail",
        "high ponytail",
        "low ponytail",
        "bun",
        "twin buns",
        "braid",
        "french braid",
    )

    mark_phrase = ""
    if not male:
        mark_key = drawn_mark(sheet, photo=True, banned=banned)
        mark_phrase = WOMAN_MARK[mark_key]

    if use_editorial:
        anat = select_combinatorial_anatomy(
            subject_obj.base_seed,
            male=male,
            age=case.age,
            realism=realism,
            facial_hair=facial_hair_key,
            body_bias=body_bias,
            ears_visible=ears_visible,
        )
        anat_cues = list(anat.cues)
        grooming = anat.grooming_nuance
        anat_axes = dict(anat.axes)
        skin_sentence = age_maturity_skin_sentence(
            case.age,
            poss=poss,
            realistic=realism.active,
            skin_desc=skin_desc,
            mark_phrase=mark_phrase,
        )
    else:
        # F1 isolates prose cohesion using 1.2.0's exact structure cues, fixing Oxford-comma grammar.
        raw_struct = (
            realism_structure_sentence(
                realism, male=male, age=case.age, facial_hair=facial_hair_key
            )
            if realism.active
            else structure_sentence(
                subject_obj.base_seed, male=male, age=case.age, facial_hair=facial_hair_key
            )
        )
        body_part = raw_struct.removeprefix(f"{pronoun} has ").removesuffix(".")
        anat_cues = [p.strip() for p in body_part.split(" and ") if p.strip()] if body_part else []
        grooming = ""
        anat_axes = {"legacy_cues": ",".join(anat_cues)}
        mark_tail = f" and {mark_phrase}" if mark_phrase else ""
        skin_sentence = f"{pronoun} has {skin_desc} skin{mark_tail}."

    eye_phrase = _cohesive_eye_phrase(
        appearance, base_seed=subject_obj.base_seed, my_club=my_club, male=male
    )
    part2_bits = [skin_sentence, f"{pronoun} has {eye_phrase}."]
    if anat_cues:
        part2_bits.append(f"{poss} facial features include {join_oxford(anat_cues)}.")
    if (not male) and realism.active:
        part2_bits.append("Her face shows completely bare, unretouched skin with no makeup.")
    part2_face = " ".join(part2_bits)

    # 5. Part 3 — Cohesive hair, greying, grooming, facial hair & glasses
    part3_hair = _cohesive_hair_sentence(
        appearance,
        pronoun=pronoun,
        poss=poss,
        male=male,
        banned=banned,
        grey_override=grey_hair_override(man, case.age) if male and man is not None else None,
        greying_temples=bool(now and now.greying),
        facial_hair_phrase=facial_hair_phrase,
        grooming_nuance=grooming,
    )
    glasses = visible_glasses(subject_obj, staff=isinstance(wear, Outfit), banned_traits=banned)
    if glasses:
        part3_hair += f" {pronoun} wears glasses."

    # 6. Part 4 — Wardrobe / Match Kit & Active Props
    prop_sentence_text = ""
    if use_feat042_clothes:
        if isinstance(wear, Outfit):
            clothes_txt, prop_sentence_text = _k4_clothes_and_prop(wear, shot, woman=not male)
            if wear.role in AGENT_ROLES and shot.prop == "wristwatch":
                # Wristwatch sentence already specifies the folded-arms cuff posture.
                posture_sentence = posture_sentence.replace(
                    "The forearms are folded at chest height.", ""
                ).strip()
        else:
            clothes_txt = _k1_clothes_sentence(
                wear,
                shot,
                shirt_rgbs=case.shirt_rgbs,
                trim_rgb=case.trim_rgb,
                with_crest=True,
            )
    else:
        clothes_txt = clothes_sentence(wear, shot, woman=not male)
        is_agent = isinstance(wear, Outfit) and wear.role in AGENT_ROLES
        if shot.prop != "none":
            prop_sentence_text = shot.prop_sentence_words(pronoun.lower(), agent=is_agent)

    part4_bits = [f"{pronoun} wears {clothes_txt}, fully clothed."]
    if prop_sentence_text:
        part4_bits.append(prop_sentence_text)
    if posture_sentence:
        part4_bits.append(posture_sentence)
    part4_wardrobe = " ".join(part4_bits)

    # 7. Part 5 — Clean Studio Backdrop, Editorial Lighting & Single-Subject Anchor
    if use_editorial:
        role_key = (
            wear.role
            if isinstance(wear, Outfit)
            else (
                "keeper"
                if (isinstance(wear, Kit) and wear.goalkeeper)
                or (isinstance(wear, KitLook) and wear.kit.goalkeeper)
                else "player"
            )
        )
        light_id, light_words = select_editorial_lighting(
            subject_obj.base_seed, case.image_version, role=role_key
        )
    else:
        light_id = "legacy_realism" if realism.active else "legacy_standard"
        light_words = REALISM_LIGHTING if realism.active else LIGHTING
    only_person = f"{pronoun} is the only person in the picture."
    part5_studio = f"{backdrop_sentence(backdrop)}, {light_words}. {only_person}"

    # 8. Assemble according to arm ordering (identity-first vs clothing-first in F1b)
    if arm == "f1_cloth_first":
        sections = (part1_subject, part4_wardrobe, part2_face, part3_hair, part5_studio)
    else:
        sections = (part1_subject, part2_face, part3_hair, part4_wardrobe, part5_studio)

    positive = " ".join(s for s in sections if s)
    meta = {
        "realism_tier": realism.tier if realism.active else "standard",
        "legacy_archetype": realism.archetype,
        "look_key": look_key,
        "body_height_band": body_res.height_band,
        "body_strength_band": body_res.strength_band,
        "body_phrase": body_res.opener_phrase,
        "anatomy_axes": anat_axes,
        "lighting_id": light_id,
    }
    return Prompt(positive, ""), meta


def _build_studio_arm(
    arm: str,
    *,
    case: StudyCase,
    sheet: CharacterSheet,
    man: ManSheet | None,
    shot: ResolvedShot,
) -> tuple[Prompt, dict[str, Any]]:
    """Build My Manager Studio Control vs 1.3.0 Editorial Wrapper (auto + verbatim custom)."""
    male = case.gender == MAN
    pronoun = "He" if male else "She"
    poss = "His" if male else "Her"
    style = StyleSettings(
        model="zimage_turbo",
        framing=case.framing,
        face_realism=case.face_realism,
    )
    subject_obj = man if male and man is not None else sheet

    if case.custom_appearance is not None:
        app_text = case.custom_appearance
        out_text = case.custom_outfit or ""
        auto_subj = None
    else:
        app_text = manager_default_appearance(
            "man" if male else "woman",
            STUDY_CAREER,
            case.unique_id,
            age=case.age,
            nation=case.nation,
            fm_skin_tone=case.fm_skin_tone,
            fm_hair_colour=case.fm_hair_colour,
            sheet=sheet,
            man=man,
            palette_mode=case.palette_mode,
            photo=True,
        )
        out_text = (
            case.custom_outfit
            or "a charcoal worsted wool suit jacket over a crisp white dress shirt and a navy silk necktie"
        )
        auto_subj = subject_obj

    if arm == "control":
        ctrl = manager_assemble(
            style,
            "man" if male else "woman",
            app_text,
            out_text,
            shot=shot,
            model_key="realvis",
            automatic_subject=auto_subj,
            age=case.age,
        )
        return Prompt(ctrl.positive, ""), {
            "lighting_id": "control_studio",
            "studio_custom": auto_subj is None,
        }

    # 1.3.0 Z-Image Studio editorial wrapper: preserves custom text 100% verbatim!
    headshot = case.framing == "face"
    framing_clause, posture_sentence = _framing_and_posture_clauses(
        shot, pronoun=pronoun, poss=poss
    )
    light_id, light_words = select_editorial_lighting(
        subject_obj.base_seed, case.image_version, role="manager"
    )
    only_person = f"{pronoun} is the only person in the picture."

    if auto_subj is None:
        # Custom user-authored appearance & outfit: zero alteration of user text!
        who = "male soccer manager" if male else "female soccer manager"
        shot_noun = "headshot photograph" if headshot else "portrait photograph"
        intro = f"An editorial club studio {shot_noun} of a {who}, {framing_clause}."
        app_sentence = (
            app_text if not app_text or app_text.endswith((".", "!", "?")) else f"{app_text}."
        )
        out_sentence = (
            f"{pronoun} wears {out_text.removesuffix('.')}, fully clothed."
            if out_text
            else "Fully clothed."
        )
        pos = " ".join(
            s
            for s in (
                intro,
                app_sentence,
                out_sentence,
                posture_sentence,
                f"A plain grey studio background, {light_words}.",
                only_person,
            )
            if s
        )
        return Prompt(pos, ""), {"lighting_id": light_id, "studio_custom": True}

    # Automatic Studio path: adds editorial lighting, combinatorial anatomy, and female regional look.
    realism = resolve_face_realism(
        auto_subj.base_seed,
        mode=case.face_realism,
        appearance_schema=auto_subj.appearance_schema,
        photo=True,
    )
    if male:
        assert man is not None
        regional = LOOKS[man.look].words
        facial_hair_key = drawn(man, case.age).facial_hair
    else:
        look_key = derive_female_look(
            sheet.base_seed,
            case.nation,
            skin_step=sheet.appearance.skin_step if sheet.appearance else None,
            palette_mode=case.palette_mode,
        )
        regional = LOOKS[look_key].words
        facial_hair_key = "none"

    anat = select_combinatorial_anatomy(
        auto_subj.base_seed,
        male=male,
        age=case.age,
        realism=realism,
        facial_hair=facial_hair_key,
        body_bias="neutral",
        ears_visible=True,
    )
    prefix = (
        "An unretouched editorial club manager" if realism.active else "An editorial club manager"
    )
    shot_noun = "headshot photograph" if headshot else "portrait photograph"
    who = f"{regional} {'male' if male else 'female'} soccer manager"
    intro = f"{prefix} {shot_noun} of {age_phrase(case.age)} {who}, {framing_clause}."
    app_sentence = app_text if app_text.endswith((".", "!", "?")) else f"{app_text}."
    struct_sentence = f"{pronoun} has {join_oxford(anat.cues)}." if anat.cues else ""
    bare = (
        "Her face shows completely bare, unretouched skin with no makeup."
        if (not male and realism.active)
        else ""
    )
    out_sentence = f"{pronoun} wears {out_text.removesuffix('.')}, fully clothed."
    pos = " ".join(
        s
        for s in (
            intro,
            app_sentence,
            struct_sentence,
            bare,
            out_sentence,
            posture_sentence,
            f"A plain grey studio background, {light_words}.",
            only_person,
        )
        if s
    )
    return Prompt(pos, ""), {
        "lighting_id": light_id,
        "studio_custom": False,
        "realism_tier": realism.tier if realism.active else "standard",
        "anatomy_axes": dict(anat.axes),
        "look_key": regional,
    }


# --- Synthetic Manifest Definition -------------------------------------------------------------


@dataclass(frozen=True)
class StudyCase:
    case_id: str
    category: str  # "narrative" | "editorial_anatomy" | "body_coupling" | "continuity" | "female_regional" | "studio" | "ranking"
    label: str
    gender: str
    age: int
    nation: int
    unique_id: int
    framing: str
    aspect: str  # "1:1" | "3:4"
    face_realism: str
    arms: tuple[str, ...]
    palette_mode: str = "faithful"
    image_version: int = 1
    candidate_index: int = 0
    # FM physical / palette inputs
    height_cm: int | None = None
    strength: int | None = None
    fm_skin_tone: int | None = None
    fm_hair_colour: int | None = None
    banned_traits: tuple[str, ...] = ()
    # Clothing
    kit: Kit | None = None
    shirt_rgbs: tuple[RGB, ...] | None = None
    trim_rgb: RGB | None = None
    kit_look: str = "short sleeves"
    outfit_role: str | None = None
    outfit_look: str | None = None
    outfit_prop: str = "none"
    outfit_tone: str | None = None
    outfit_press_pass: bool = False
    outfit_home: Kit | None = None
    # Studio custom fields
    custom_appearance: str | None = None
    custom_outfit: str | None = None
    # Cutout & continuity tagging
    run_cutout: bool = False
    continuity_group: str | None = None
    ranking_group: str | None = None
    notes: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return (1024, 1024) if self.aspect == "1:1" else (896, 1152)


@dataclass(frozen=True)
class PreparedItem:
    case: StudyCase
    arm: str
    prompt: Prompt
    seed: int
    sheet: CharacterSheet
    man: ManSheet | None
    wear: Wear | None
    shot: ResolvedShot
    backdrop: Backdrop
    my_club: MyClubSettings | None
    meta: Mapping[str, Any]
    audit_issues: tuple[str, ...]


# Reusable representative club kits
_KIT_STRIPES_RW = Kit(("red", "white"), "stripes", trim="black")
_KIT_HOOPS_GW = Kit(("green", "white"), "hoops", trim="white")
_KIT_CENTRE_YB = Kit(("yellow", "blue"), "centre-stripe", trim="navy")
_KIT_SLEEVES_CS = Kit(("claret", "sky"), "sleeves", trim="white")
_KIT_CHEVRON_FC = Kit(("green", "white"), "chevron", trim="white")
_KIT_PLAIN_AN = Kit(("amber",), "plain", trim="navy")
_KIT_PINSTRIPES_NW = Kit(("navy", "white"), "pinstripes", trim="red")
_KIT_TWOTONE_RW = Kit(("red", "white"), "two-tone", trim="black")
_KIT_GK_TEAL = Kit(("blue", "yellow"), "chevron", trim="black", goalkeeper=True, gloves="black")


def build_study_cases() -> list[StudyCase]:
    """Construct the deterministic FEAT-043 synthetic cohort (~37 male IDs, 7 female regional slice)."""
    cases: list[StudyCase] = [
        # --- Cohort A: Narrative Cohesion & Sentence Order (F1a, F1b vs Control + F2) ---
        StudyCase(
            case_id="A01_eng24_stripes_face",
            category="narrative",
            label="24M England player (distinctive, faithful, face 1:1)",
            gender=MAN,
            age=24,
            nation=765,
            unique_id=1002,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f1_narrative", "f1_cloth_first", "f2_editorial"),
            kit=_KIT_STRIPES_RW,
            shirt_rgbs=((200, 22, 34), (245, 245, 242)),
            trim_rgb=(20, 20, 24),
            run_cutout=True,
            notes="Isolates 5-part identity-first vs clothing-first vs editorial lighting+anatomy.",
        ),
        StudyCase(
            case_id="A02_esp17_hoops_varied",
            category="narrative",
            label="17M Spain youth player (ordinary, varied 1:1)",
            gender=MAN,
            age=17,
            nation=796,
            unique_id=1101,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f1_narrative", "f1_cloth_first", "f2_editorial"),
            kit=_KIT_HOOPS_GW,
            shirt_rgbs=((14, 136, 62), (244, 246, 244)),
            notes="Youth <18/<19 prose cohesion and sentence order check.",
        ),
        StudyCase(
            case_id="A03_bra34_stylized_34",
            category="narrative",
            label="34M Brazil veteran (characterful, stylized palette, varied 3:4)",
            gender=MAN,
            age=34,
            nation=1651,
            unique_id=1210,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            palette_mode="stylized",
            arms=("control", "f1_narrative", "f1_cloth_first", "f2_editorial"),
            kit=_KIT_CENTRE_YB,
            run_cutout=True,
            notes="Tests cohesive stylized hair colour+accent binding and 3-cue Oxford grammar.",
        ),
        StudyCase(
            case_id="A04_ger47_coach_grey",
            category="narrative",
            label="47M Germany coach (ordinary, greying temples + glasses, varied 1:1)",
            gender=MAN,
            age=47,
            nation=771,
            unique_id=1335,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f1_narrative", "f2_editorial"),
            outfit_role="coach",
            outfit_look="polo and jacket",
            outfit_prop="whistle",
            outfit_tone="navy blue",
            outfit_home=_KIT_STRIPES_RW,
            notes="Verifies temple greying folded cleanly into hair clause + glasses.",
        ),
        StudyCase(
            case_id="A05_fra41_journalist_std",
            category="narrative",
            label="41M France journalist (standard mode, notebook + pass, varied 1:1)",
            gender=MAN,
            age=41,
            nation=769,
            unique_id=1401,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "f1_narrative", "f1_cloth_first", "f2_editorial"),
            outfit_role="journalist",
            outfit_look="open-collar blazer",
            outfit_prop="notebook",
            outfit_tone="grey",
            outfit_press_pass=True,
            outfit_home=_KIT_STRIPES_RW,
            notes="Verifies standard mode narrative cohesion & editorial press lighting.",
        ),
        StudyCase(
            case_id="A06_ita49_agent_free",
            category="narrative",
            label="49M Italy agent (distinctive, free palette, wristwatch, varied 3:4)",
            gender=MAN,
            age=49,
            nation=776,
            unique_id=1502,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            palette_mode="free",
            arms=("control", "f1_narrative", "f2_editorial"),
            outfit_role="agent",
            outfit_look="pinstripe suit",
            outfit_prop="wristwatch",
            outfit_tone="charcoal",
            notes="Tests free palette + executive agent lighting.",
        ),
        # --- Cohort B: Combinatorial Facial Anatomy & Editorial Lighting (F2 vs Control) ---
        StudyCase(
            case_id="B01_ned16_youth",
            category="editorial_anatomy",
            label="16M Netherlands youth (ordinary, <18/<19 guards, face 1:1)",
            gender=MAN,
            age=16,
            nation=784,
            unique_id=2002,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_PLAIN_AN,
            notes="Youngest youth guard check (no jaw, no facial hair, unlined youth skin).",
        ),
        StudyCase(
            case_id="B02_kor17_youth",
            category="editorial_anatomy",
            label="17M South Korea youth (distinctive, East Asian, face 1:1)",
            gender=MAN,
            age=17,
            nation=135,
            unique_id=2103,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_STRIPES_RW,
            run_cutout=True,
            notes="Distinctive youth preservation: non-ideal youth features without adult aging.",
        ),
        StudyCase(
            case_id="B03_nga18_youth",
            category="editorial_anatomy",
            label="18M Nigeria youth (ordinary, West African dark skin, varied 1:1)",
            gender=MAN,
            age=18,
            nation=38,
            unique_id=2200,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_HOOPS_GW,
            notes="Age 18 boundary: jaw still suppressed (<19), stubble cap (<21).",
        ),
        StudyCase(
            case_id="B04_arg22_ordinary",
            category="editorial_anatomy",
            label="22M Argentina (ordinary, face 1:1)",
            gender=MAN,
            age=22,
            nation=1649,
            unique_id=2300,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_PINSTRIPES_NW,
            notes="Checks ordinary diversity under elevated editorial lighting.",
        ),
        StudyCase(
            case_id="B05_mar25_distinctive",
            category="editorial_anatomy",
            label="25M Morocco (North African, distinctive, face 1:1)",
            gender=MAN,
            age=25,
            nation=34,
            unique_id=2401,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_TWOTONE_RW,
            notes="North African distinctive anatomy + editorial light.",
        ),
        StudyCase(
            case_id="B06_gha26_darkskin",
            category="editorial_anatomy",
            label="26M Ghana (West African, dark skin, ordinary, face 1:1)",
            gender=MAN,
            age=26,
            nation=21,
            unique_id=2500,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_CENTRE_YB,
            run_cutout=True,
            notes="Checks rim lighting & natural skin highlights on deep/dark skin tones.",
        ),
        StudyCase(
            case_id="B07_pol28_characterful",
            category="editorial_anatomy",
            label="28M Poland (Eastern European, characterful outlier, face 1:1)",
            gender=MAN,
            age=28,
            nation=787,
            unique_id=2611,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_STRIPES_RW,
            notes="Tests strongest 5% characterful tier without caricature or chin dimpling.",
        ),
        StudyCase(
            case_id="B08_swe29_fullbeard",
            category="editorial_anatomy",
            label="29M Sweden (Northern European, distinctive, full beard, face 1:1)",
            gender=MAN,
            age=29,
            nation=797,
            unique_id=2712,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_PINSTRIPES_NW,
            notes="Verifies jaw suppression behind full beard.",
        ),
        StudyCase(
            case_id="B09_col31_stylized_34",
            category="editorial_anatomy",
            label="31M Colombia (Latin American, stylized, varied 3:4)",
            gender=MAN,
            age=31,
            nation=1653,
            unique_id=2801,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            palette_mode="stylized",
            arms=("control", "f2_editorial"),
            kit=_KIT_SLEEVES_CS,
            notes="Varied 3:4 editorial light + Latin American ordinary anatomy.",
        ),
        StudyCase(
            case_id="B10_ind27_southasian",
            category="editorial_anatomy",
            label="27M India (South Asian, distinctive, face 1:1)",
            gender=MAN,
            age=27,
            nation=112,
            unique_id=2900,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            kit=_KIT_PLAIN_AN,
            notes="South Asian distinctive anatomy.",
        ),
        StudyCase(
            case_id="B11_egy24_standard",
            category="editorial_anatomy",
            label="24M Egypt (Middle Eastern/N.African, standard mode, face 1:1)",
            gender=MAN,
            age=24,
            nation=16,
            unique_id=3001,
            framing="face",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "f2_editorial"),
            kit=_KIT_STRIPES_RW,
            run_cutout=True,
            notes="Verifies face_realism='standard' also benefits from editorial light + subtle structure.",
        ),
        StudyCase(
            case_id="B12_jam33_standard_free",
            category="editorial_anatomy",
            label="33M Jamaica (Afro-Caribbean, standard mode, free palette, varied 1:1)",
            gender=MAN,
            age=33,
            nation=377,
            unique_id=3101,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            palette_mode="free",
            arms=("control", "f2_editorial"),
            kit=_KIT_CHEVRON_FC,
            notes="Standard mode + free palette + Afro-Caribbean hair/skin.",
        ),
        StudyCase(
            case_id="B13_eng53_mgr_beard_grey",
            category="editorial_anatomy",
            label="53M England senior manager (full beard, greying, suit & tie, face 1:1)",
            gender=MAN,
            age=53,
            nation=765,
            unique_id=3244,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            outfit_role="manager",
            outfit_look="suit and tie",
            outfit_tone="navy blue",
            outfit_home=_KIT_STRIPES_RW,
            notes="Tests senior manager maturity lines + full beard jaw guard + temple greying.",
        ),
        StudyCase(
            case_id="B14_ita63_dir_fullgrey",
            category="editorial_anatomy",
            label="63M Italy veteran director (full grey hair, glasses, overcoat, varied 3:4)",
            gender=MAN,
            age=63,
            nation=776,
            unique_id=3301,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "f2_editorial"),
            outfit_role="director",
            outfit_look="overcoat and suit",
            outfit_tone="grey",
            outfit_home=_KIT_HOOPS_GW,
            run_cutout=True,
            notes="Tests senior 63yo aged skin + full grey hair + glasses.",
        ),
        # --- Cohort C: FM Height & Strength Body Coupling (F3 vs Control) ---
        StudyCase(
            case_id="C01_clash_tall_musc_cb",
            category="body_coupling",
            label="26M England 196cm/Str18 CB (Control wrongly rolls 'lanky'!)",
            gender=MAN,
            age=26,
            nation=765,
            unique_id=4017,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            height_cm=196,
            strength=18,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_STRIPES_RW,
            run_cutout=True,
            notes="Direct clash fix: Control assigns 'lanky' to 196cm/str18 powerhouse; F3 couples tall+muscular.",
        ),
        StudyCase(
            case_id="C02_clash_short_slim_wing",
            category="body_coupling",
            label="21M Spain 167cm/Str3 winger (Control wrongly rolls 'stocky'!)",
            gender=MAN,
            age=21,
            nation=796,
            unique_id=4105,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=167,
            strength=3,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_SLEEVES_CS,
            notes="Direct clash fix: Control assigns 'stocky' to 167cm/str3 winger; F3 couples compact+slight.",
        ),
        StudyCase(
            case_id="C03_tall_slim_gk",
            category="body_coupling",
            label="23M Germany 195cm/Str4 tall slim GK (varied 3:4)",
            gender=MAN,
            age=23,
            nation=771,
            unique_id=4206,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            height_cm=195,
            strength=4,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_GK_TEAL,
            kit_look="long sleeves",
            notes="Extreme tall + slim goalkeeper build check.",
        ),
        StudyCase(
            case_id="C04_short_musc_mid",
            category="body_coupling",
            label="28M Argentina 170cm/Str16 compact muscular midfielder (varied 1:1)",
            gender=MAN,
            age=28,
            nation=1649,
            unique_id=4307,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=170,
            strength=16,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_PINSTRIPES_NW,
            notes="Extreme short + muscular build check without 'overweight' distortion.",
        ),
        StudyCase(
            case_id="C05_avg_avg_mid",
            category="body_coupling",
            label="25M France 180cm/Str10 average midfielder (varied 1:1)",
            gender=MAN,
            age=25,
            nation=769,
            unique_id=4400,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=180,
            strength=10,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_TWOTONE_RW,
            notes="Neutral average height & strength should not emit extreme body words.",
        ),
        StudyCase(
            case_id="C06_youth17_tall_musc",
            category="body_coupling",
            label="17M Norway 192cm/Str15 youth (Control rolls stocky; <19 guard)",
            gender=MAN,
            age=17,
            nation=786,
            unique_id=4526,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=192,
            strength=15,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_HOOPS_GW,
            notes="Tests <19 youth physique softening (solidly built, zero thick-neck/jaw/stocky).",
        ),
        StudyCase(
            case_id="C07_banned_muscular_club",
            category="body_coupling",
            label="24M Portugal 194cm/Str17 with banned_traits=('muscular',)",
            gender=MAN,
            age=24,
            nation=788,
            unique_id=4600,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=194,
            strength=17,
            banned_traits=("muscular",),
            arms=("control", "f3_body_coupled"),
            kit=_KIT_PLAIN_AN,
            notes="Verifies my_club.banned_traits=('muscular',) suppresses muscular/broad-shouldered/stocky.",
        ),
        StudyCase(
            case_id="C08_midhigh_188_str13",
            category="body_coupling",
            label="27M Croatia 188cm/Str13 mid-high solid athletic (varied 1:1)",
            gender=MAN,
            age=27,
            nation=761,
            unique_id=4700,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            height_cm=188,
            strength=13,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_CENTRE_YB,
            notes="Evaluates mid-high height/strength band (just below outer-tenth cutoffs).",
        ),
        StudyCase(
            case_id="C09_midlow_175_str6",
            category="body_coupling",
            label="22M Japan 175cm/Str6 mid-low lean agile (face 1:1)",
            gender=MAN,
            age=22,
            nation=116,
            unique_id=4800,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            height_cm=175,
            strength=6,
            arms=("control", "f3_body_coupled"),
            kit=_KIT_PINSTRIPES_NW,
            notes="Evaluates mid-low lean athletic band on face crop.",
        ),
        # --- Cohort D: Cross-Redraw Identity Continuity (F5 Combined vs Control) ---
        StudyCase(
            case_id="D01a_aging_eng_17",
            category="continuity",
            label="Aging series D01 — England player at age 17 (v1, face 1:1)",
            gender=MAN,
            age=17,
            nation=765,
            unique_id=5788,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            image_version=1,
            height_cm=184,
            strength=11,
            arms=("control", "f5_combined"),
            kit=_KIT_STRIPES_RW,
            shirt_rgbs=((200, 22, 34), (245, 245, 242)),
            trim_rgb=(20, 20, 24),
            continuity_group="D01_aging_17_24_33",
            notes="Same base_seed at age 17: shaven, no jaw, fresh youthful skin.",
        ),
        StudyCase(
            case_id="D01b_aging_eng_24",
            category="continuity",
            label="Aging series D01 — same England player at age 24 (v2, face 1:1)",
            gender=MAN,
            age=24,
            nation=765,
            unique_id=5788,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            image_version=2,
            height_cm=184,
            strength=12,
            arms=("control", "f5_combined"),
            kit=_KIT_STRIPES_RW,
            shirt_rgbs=((200, 22, 34), (245, 245, 242)),
            trim_rgb=(20, 20, 24),
            continuity_group="D01_aging_17_24_33",
            run_cutout=True,
            notes="Same base_seed at age 24: adult jaw & short trimmed beard emerge.",
        ),
        StudyCase(
            case_id="D01c_aging_eng_33",
            category="continuity",
            label="Aging series D01 — same England player at age 33 (v3, face 1:1)",
            gender=MAN,
            age=33,
            nation=765,
            unique_id=5788,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            image_version=3,
            height_cm=184,
            strength=12,
            arms=("control", "f5_combined"),
            kit=_KIT_STRIPES_RW,
            shirt_rgbs=((200, 22, 34), (245, 245, 242)),
            trim_rgb=(20, 20, 24),
            continuity_group="D01_aging_17_24_33",
            notes="Same base_seed at age 33: temple greying begins + light veteran laugh lines.",
        ),
        StudyCase(
            case_id="D02a_kit_esp_v1_stripes",
            category="continuity",
            label="Kit/framing series D02 — 25M Spain v1 stripes (face 1:1)",
            gender=MAN,
            age=25,
            nation=796,
            unique_id=5200,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            image_version=1,
            height_cm=178,
            strength=9,
            arms=("control", "f5_combined"),
            kit=_KIT_STRIPES_RW,
            shirt_rgbs=((200, 22, 34), (245, 245, 242)),
            trim_rgb=(20, 20, 24),
            continuity_group="D02_kit_and_framing",
            notes="Same base_seed across v1 stripes face -> v2 hoops varied -> v3 jacket 3:4.",
        ),
        StudyCase(
            case_id="D02b_kit_esp_v2_hoops",
            category="continuity",
            label="Kit/framing series D02 — same 25M Spain v2 hoops (varied 1:1)",
            gender=MAN,
            age=25,
            nation=796,
            unique_id=5200,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            image_version=2,
            height_cm=178,
            strength=9,
            arms=("control", "f5_combined"),
            kit=_KIT_HOOPS_GW,
            shirt_rgbs=((14, 136, 62), (244, 246, 244)),
            trim_rgb=(244, 246, 244),
            continuity_group="D02_kit_and_framing",
            run_cutout=True,
            notes="Different kit, framing, backdrop & editorial lighting variant; same anatomy.",
        ),
        StudyCase(
            case_id="D02c_kit_esp_v3_jacket",
            category="continuity",
            label="Kit/framing series D02 — same 25M Spain v3 jacket (varied 3:4)",
            gender=MAN,
            age=25,
            nation=796,
            unique_id=5200,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            image_version=3,
            height_cm=178,
            strength=9,
            arms=("control", "f5_combined"),
            kit=_KIT_PINSTRIPES_NW,
            kit_look="track jacket",
            continuity_group="D02_kit_and_framing",
            notes="Third shoot (track jacket, 3:4) holding base_seed anatomy constant.",
        ),
        StudyCase(
            case_id="D03a_transfer_sen_v1",
            category="continuity",
            label="Transfer series D03 — 29M Senegal v1 claret/sky sleeves (face 1:1)",
            gender=MAN,
            age=29,
            nation=41,
            unique_id=5401,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            image_version=1,
            height_cm=191,
            strength=15,
            arms=("control", "f5_combined"),
            kit=_KIT_SLEEVES_CS,
            shirt_rgbs=((122, 24, 48), (112, 184, 232)),
            trim_rgb=(244, 244, 240),
            continuity_group="D03_club_transfer",
            notes="Dark-skinned West African player with full beard across club transfer.",
        ),
        StudyCase(
            case_id="D03b_transfer_sen_v2",
            category="continuity",
            label="Transfer series D03 — same 29M Senegal v2 forest/cream chevron (varied 1:1)",
            gender=MAN,
            age=29,
            nation=41,
            unique_id=5401,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            image_version=2,
            height_cm=191,
            strength=15,
            arms=("control", "f5_combined"),
            kit=_KIT_CHEVRON_FC,
            shirt_rgbs=((18, 86, 46), (242, 236, 214)),
            trim_rgb=(242, 236, 214),
            continuity_group="D03_club_transfer",
            run_cutout=True,
            notes="Second club chevron kit + varied framing + editorial light variant.",
        ),
        # --- Cohort E: Minimal Female Regional Sanity Slice (7 cases, F4 vs Control) ---
        StudyCase(
            case_id="F01_woman_eng22_fair",
            category="female_regional",
            label="22F England (fair peach skin, realistic, face 1:1) — East Asian drift check",
            gender=WOMAN,
            age=22,
            nation=765,
            unique_id=8001,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=2,
            arms=("control", "f4_female_region"),
            kit=_KIT_STRIPES_RW,
            run_cutout=True,
            notes="Exact reproducer of Z-Image East Asian default drift on English women.",
        ),
        StudyCase(
            case_id="F02_woman_esp25_olive",
            category="female_regional",
            label="25F Spain (olive skin, realistic, varied 1:1)",
            gender=WOMAN,
            age=25,
            nation=796,
            unique_id=8100,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=7,
            arms=("control", "f4_female_region"),
            kit=_KIT_SLEEVES_CS,
            notes="Southern European regional look + bare skin on varied framing.",
        ),
        StudyCase(
            case_id="F03_woman_swe18_youth",
            category="female_regional",
            label="18F Sweden youth (very fair skin, realistic, face 1:1)",
            gender=WOMAN,
            age=18,
            nation=797,
            unique_id=8200,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=1,
            arms=("control", "f4_female_region"),
            kit=_KIT_PLAIN_AN,
            notes="Northern European youth <19 check + bare skin.",
        ),
        StudyCase(
            case_id="F04_woman_nga24_deep",
            category="female_regional",
            label="24F Nigeria (West African, deep brown skin, varied 3:4)",
            gender=WOMAN,
            age=24,
            nation=38,
            unique_id=8300,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            fm_skin_tone=17,
            arms=("control", "f4_female_region"),
            kit=_KIT_HOOPS_GW,
            run_cutout=True,
            notes="West African female regional look + dark skin editorial light + cutout.",
        ),
        StudyCase(
            case_id="F05_woman_mar27_standard",
            category="female_regional",
            label="27F Morocco (North African, light brown skin, standard, face 1:1)",
            gender=WOMAN,
            age=27,
            nation=34,
            unique_id=8400,
            framing="face",
            aspect="1:1",
            face_realism="standard",
            fm_skin_tone=10,
            arms=("control", "f4_female_region"),
            kit=_KIT_TWOTONE_RW,
            notes="North African female regional look in standard mode.",
        ),
        StudyCase(
            case_id="F06_woman_bra23_afrolatin",
            category="female_regional",
            label="23F Brazil (Afro-Latin/Mixed, brown skin, realistic, face 1:1)",
            gender=WOMAN,
            age=23,
            nation=1651,
            unique_id=8501,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=13,
            arms=("control", "f4_female_region"),
            kit=_KIT_CENTRE_YB,
            notes="Latin American / Afro-Latin skin-aligned regional derivation check.",
        ),
        StudyCase(
            case_id="F07_woman_kor21_eastasian",
            category="female_regional",
            label="21F South Korea (East Asian positive control, realistic, face 1:1)",
            gender=WOMAN,
            age=21,
            nation=135,
            unique_id=8600,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=4,
            arms=("control", "f4_female_region"),
            kit=_KIT_PINSTRIPES_NW,
            notes="Positive control: East Asian woman remains authentically East Asian with bare skin.",
        ),
        # --- Cohort F: My Manager Studio Wrapper Check (auto + custom Korean/English) ---
        StudyCase(
            case_id="S01_studio_auto_man",
            category="studio",
            label="Studio Auto Male Manager (44M England, realistic, face 1:1)",
            gender=MAN,
            age=44,
            nation=765,
            unique_id=6007,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f5_combined"),
            run_cutout=True,
            notes="Automatic Studio wrapper upgrade vs 1.2.0 team-ID Studio.",
        ),
        StudyCase(
            case_id="S02_studio_auto_woman",
            category="studio",
            label="Studio Auto Female Manager (39F England, realistic, varied 1:1)",
            gender=WOMAN,
            age=39,
            nation=765,
            unique_id=6201,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            fm_skin_tone=2,
            arms=("control", "f5_combined"),
            notes="Automatic Female Studio wrapper with European regional look.",
        ),
        StudyCase(
            case_id="S03_studio_custom_ko_en",
            category="studio",
            label="Studio Custom Korean+English Verbatim Male Manager (face 1:1)",
            gender=MAN,
            age=41,
            nation=135,
            unique_id=6301,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "f5_combined"),
            custom_appearance=(
                "41세 한국인 남성 감독, 짧은 검은 머리, 단정한 눈썹, 부드러운 미소, "
                "wearing slim titanium eyeglasses"
            ),
            custom_outfit="charcoal worsted wool blazer over a dark navy fine-knit turtleneck",
            notes="Verifies custom Korean/English text stays 100% verbatim inside editorial wrapper.",
        ),
    ]

    # --- Cohort G: EVA02 3-Candidate Ranking Replay (4 subjects x 3 candidates x 2 arms) ---
    ranking_subjects = [
        (
            "R01_rank_ger26_dist",
            "26M Germany distinctive player (stripes, varied 1:1)",
            MAN,
            26,
            771,
            7010,
            "varied",
            "1:1",
            _KIT_STRIPES_RW,
            ((200, 22, 34), (245, 245, 242)),
            (20, 20, 24),
            None,
            None,
            None,
        ),
        (
            "R02_rank_ita48_coach",
            "48M Italy ordinary coach (polo+jacket, face 1:1)",
            MAN,
            48,
            776,
            7103,
            "face",
            "1:1",
            None,
            None,
            None,
            "coach",
            "polo and jacket",
            "navy blue",
        ),
        (
            "R03_rank_eng17_youth",
            "17M England ordinary youth (amber/navy plain, face 1:1)",
            MAN,
            17,
            765,
            7201,
            "face",
            "1:1",
            _KIT_PLAIN_AN,
            ((228, 152, 24),),
            (20, 34, 68),
            None,
            None,
            None,
        ),
        (
            "R04_rank_esp23_woman",
            "23F Spain realistic female player (hoops, varied 1:1)",
            WOMAN,
            23,
            796,
            7300,
            "varied",
            "1:1",
            _KIT_HOOPS_GW,
            ((14, 136, 62), (244, 246, 244)),
            (244, 246, 244),
            None,
            None,
            None,
        ),
    ]
    for (
        base_id,
        desc,
        gender,
        age,
        nation,
        uid,
        framing,
        aspect,
        kit,
        rgbs,
        trgb,
        orole,
        olook,
        otone,
    ) in ranking_subjects:
        for cand_idx in range(3):
            cases.append(
                StudyCase(
                    case_id=f"{base_id}_c{cand_idx}",
                    category="ranking",
                    label=f"{desc} — cand {cand_idx}",
                    gender=gender,
                    age=age,
                    nation=nation,
                    unique_id=uid,
                    framing=framing,
                    aspect=aspect,
                    face_realism="realistic",
                    candidate_index=cand_idx,
                    fm_skin_tone=7 if gender == WOMAN else None,
                    arms=("control", "f5_combined"),
                    kit=kit,
                    shirt_rgbs=rgbs,
                    trim_rgb=trgb,
                    outfit_role=orole,
                    outfit_look=olook,
                    outfit_tone=otone,
                    outfit_home=_KIT_STRIPES_RW if orole else None,
                    run_cutout=(cand_idx == 0),
                    ranking_group=base_id,
                    notes=f"3-candidate EVA02 quality_checks.score() ranking replay (cand {cand_idx}).",
                )
            )
    return cases


def _replay_swept_back_cut[S: CharacterSheet | ManSheet](subject: S, *, male: bool) -> S:
    """Replay the audited even swept-back cut weights before the 2026-12-30 pompadour tuning."""
    appearance = subject.appearance
    if appearance is None or BASE_CUTS[appearance.base_cut].family != "swept back":
        return subject
    mode = appearance.palette_mode
    if male and mode != "free":
        affinity = sum(LOOKS[subject.look].texture.values())
    else:
        affinity = sum(3 if t in NATURAL_TEXTURES else 1 for t in DEFAULT_TEXTURES)
    weight = affinity * CUT_WEIGHT
    cuts = {name: Option("", weight) for name in ("slicked back", "quiff", "pompadour")}
    base_cut = pick(
        cuts, "hair structure", subject.base_seed, mode, "man" if male else "woman", "cut"
    )
    if base_cut == appearance.base_cut:
        return subject
    return dataclasses.replace(
        subject, appearance=dataclasses.replace(appearance, base_cut=base_cut)
    )


def _build_sheets(case: StudyCase) -> tuple[CharacterSheet, ManSheet | None]:
    sheet = sample_sheet(
        STUDY_CAREER,
        case.unique_id,
        1,
        height_cm=case.height_cm,
        strength=case.strength,
        nation=case.nation,
        fm_skin_tone=case.fm_skin_tone,
        fm_hair_colour=case.fm_hair_colour,
        palette_mode=case.palette_mode,
        banned_traits=case.banned_traits,
    )
    man = (
        sample_man_sheet(
            STUDY_CAREER,
            case.unique_id,
            1,
            nation=case.nation,
            fm_skin_tone=case.fm_skin_tone,
            fm_hair_colour=case.fm_hair_colour,
            palette_mode=case.palette_mode,
            banned_traits=case.banned_traits,
        )
        if case.gender == MAN
        else None
    )
    if man is not None:
        # The audited cohort used the legacy facial-hair weights before FEAT-045.
        legacy = sample_man_sheet(STUDY_CAREER, case.unique_id, 1, palette_mode=None)
        man = dataclasses.replace(man, facial_hair=legacy.facial_hair)
    elif sheet.appearance is not None:
        # Replay the audited female eye colours before the regional prior in FEAT-047.
        eyes = sample_eyes(sheet.base_seed, sheet.appearance.palette_mode)
        legacy_colour = {
            "grey": "blue",
            "dark brown": "brown",
            "aqua": "blue",
            "purple": "violet",
            "red": "brown",
            "pink": "amber",
            "golden": "amber",
        }.get(eyes.eye_primary, eyes.eye_primary)
        sheet = dataclasses.replace(
            sheet,
            eye_colour=legacy_colour,
            appearance=dataclasses.replace(
                sheet.appearance,
                eye_primary=eyes.eye_primary,
                eye_secondary=eyes.eye_secondary,
            ),
        )
    sheet = _replay_swept_back_cut(sheet, male=False)
    if man is not None:
        man = _replay_swept_back_cut(man, male=True)
    return sheet, man


def _resolve_case_context(
    case: StudyCase,
    sheet: CharacterSheet,
    man: ManSheet | None,
) -> tuple[Wear | None, ResolvedShot, Backdrop, MyClubSettings | None]:
    my_club = MyClubSettings(banned_traits=case.banned_traits) if case.banned_traits else None
    if case.category == "studio":
        shot = resolve_shot(
            sheet.base_seed,
            case.image_version,
            framing=case.framing,
            mode=case.palette_mode,
            role="manager",
            model="zimage_turbo",
        )
        return None, shot, DEFAULT_BACKDROP, my_club

    hair = shoot_hair(sheet, man, case.age)
    if case.outfit_role is not None:
        outfit = dress(
            case.outfit_home,
            case.outfit_role,
            case.outfit_look or "suit and tie",
            case.outfit_prop,
            case.outfit_tone,
            press_pass=case.outfit_press_pass,
        )
        is_media = case.outfit_role in ("journalist", *AGENT_ROLES)
        is_agent = case.outfit_role in AGENT_ROLES
        shot = resolve_shot(
            sheet.base_seed,
            case.image_version,
            framing=case.framing,
            mode=case.palette_mode,
            role=MEDIA_ROLE if is_media else "staff",
            has_pockets=outfit.has_pockets,
            has_collar=outfit.has_collar,
            training_attire=outfit.training_attire,
            prop=outfit.prop,
            agent=is_agent,
            model="zimage_turbo",
        )
        backdrop = (
            DEFAULT_BACKDROP
            if case.framing == "face"
            else pick_backdrop(
                sheet.base_seed,
                case.image_version,
                outfit.backdrop_families(),
                media=is_media,
                agent=is_agent,
            )
        )
        return outfit, shot, backdrop, my_club

    assert case.kit is not None
    kit_look = KitLook(case.kit, case.kit_look, "none")
    garment = SHOOT_LOOKS[case.kit_look]
    shot = resolve_shot(
        sheet.base_seed,
        case.image_version,
        framing=case.framing,
        mode=case.palette_mode,
        role="keeper" if case.kit.goalkeeper else "player",
        has_pockets=garment.has_pockets,
        has_collar=garment.has_collar,
        training_attire=garment.training_attire,
        has_gloves=case.kit.goalkeeper,
        model="zimage_turbo",
    )
    # Keep body-coupling varied shots at upper/waist so torso & shoulders are clearly visible.
    if case.category == "body_coupling" and case.framing == "varied" and shot.crop == "bust":
        shot = dataclasses.replace(shot, crop="upper")
    backdrop = (
        DEFAULT_BACKDROP
        if case.framing == "face"
        else shoot_for(
            case.kit,
            hair,
            sheet.base_seed,
            case.image_version,
            age=case.age,
            framing=case.framing,
            # Replay the pre-K3-B look selection for the frozen study manifest.
            model=None,
        ).backdrop
    )
    return kit_look, shot, backdrop, my_club


# --- Automated Safety, Youth, Beard, Grammar & Verbatim Audit ----------------------------------


def audit_prompt(
    prompt: Prompt,
    case: StudyCase,
    *,
    arm: str,
    man: ManSheet | None,
) -> tuple[str, ...]:
    """Validate Hard Rule 3, `<19` youth guards, full-beard jaw suppression, banned traits, and grammar."""
    issues: list[str] = []
    pos = prompt.positive
    if prompt.negative != "":
        issues.append("negative prompt must be empty for Z-Image-Turbo")
    if not re.search(r"\bfully clothed\b", pos, re.IGNORECASE):
        issues.append("missing 'fully clothed' safeguard")
    expected_only = (
        "He is the only person in the picture."
        if case.gender == MAN
        else "She is the only person in the picture."
    )
    if expected_only not in pos:
        issues.append(f"missing single-subject anchor {expected_only!r}")
    if case.category != "studio" and case.outfit_role is None and "athlete" not in pos.lower():
        issues.append("player/keeper prompt missing 'athlete' role noun")

    for label, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(pos):
            issues.append(f"forbidden phrase matched: {label}")

    # The baseline also has to satisfy the youth and beard anatomy guards.
    if case.age < ADULT_STRUCTURE_FROM_AGE and (m := _YOUTH_FORBIDDEN_RE.search(pos)):
        issues.append(f"youth (<19) forbidden adult/jaw cue: {m.group(0)!r}")
    if case.age < ADULT_FROM_AGE and (m := _FACIAL_HAIR_FORBIDDEN_RE.search(pos)):
        issues.append(f"minor (<18) forbidden facial hair cue: {m.group(0)!r}")
    if (
        case.gender == MAN and man is not None and drawn(man, case.age).facial_hair == "full beard"
    ) and (m := _JAW_FORBIDDEN_RE.search(pos)):
        issues.append(f"full-beard jaw cue leaked: {m.group(0)!r}")

    if arm != "control":
        # Control retains its historic physique cues and prose for the paired comparison.
        if case.age < ADULT_STRUCTURE_FROM_AGE and re.search(r"\bstocky\b", pos, re.IGNORECASE):
            issues.append("youth (<19) forbidden stocky build cue")
        if "muscular" in case.banned_traits and (m := _MUSCULAR_BANNED_RE.search(pos)):
            issues.append(f"banned 'muscular' build cue leaked: {m.group(0)!r}")

        # Double-'and' check in individual clauses (ignoring clothing red-and-white pairs)
        for sent in pos.split(". "):
            if "wears " in sent:
                continue
            if re.search(r"\band\b[^,;.]+\band\b", sent):
                # Allow legitimate compound nouns inside a clause (e.g. "moustache and goatee",
                # "shoulders and hair", "deep-set eyes", "left and right").
                allowed_compounds = (
                    "moustache and goatee",
                    "shoulders and hair",
                    "left and",
                    "eyebrows and deep-set eyes",
                    "notebook in one hand and a pen",
                    "forehead furrows, and sun-weathered",
                )
                if not any(tok in sent for tok in allowed_compounds):
                    issues.append(f"possible double-'and' grammar issue: {sent!r}")

    # Studio custom verbatim check
    if case.custom_appearance is not None and case.custom_appearance not in pos:
        issues.append("custom Studio appearance text was not preserved verbatim")
    if case.custom_outfit is not None and case.custom_outfit not in pos:
        issues.append("custom Studio outfit text was not preserved verbatim")

    return tuple(issues)


def prepare_manifest(cases: Sequence[StudyCase] | None = None) -> list[PreparedItem]:
    if cases is None:
        cases = build_study_cases()
    items: list[PreparedItem] = []
    for case in cases:
        sheet, man = _build_sheets(case)
        wear, shot, backdrop, my_club = _resolve_case_context(case, sheet, man)
        # Fixed seed per (unique_id, image_version, candidate_index, age, framing), identical
        # across arms for paired A/B comparison and varied for redraws and candidate ranking.
        seed = derive_seed(
            "feat043 render",
            case.unique_id,
            case.image_version,
            case.candidate_index,
            case.age,
            case.framing,
        )
        for arm in case.arms:
            prompt, meta = build_arm_prompt(
                arm,
                case=case,
                sheet=sheet,
                man=man,
                wear=wear if wear is not None else _KIT_STRIPES_RW,
                shot=shot,
                backdrop=backdrop,
                my_club=my_club,
            )
            issues = audit_prompt(prompt, case, arm=arm, man=man)
            items.append(
                PreparedItem(
                    case=case,
                    arm=arm,
                    prompt=prompt,
                    seed=seed,
                    sheet=sheet,
                    man=man,
                    wear=wear,
                    shot=shot,
                    backdrop=backdrop,
                    my_club=my_club,
                    meta=meta,
                    audit_issues=issues,
                )
            )
    return items


# --- Local Qwen3 Tokenizer Audit ---------------------------------------------------------------


def _try_qwen_token_counts(prompts: Sequence[Prompt]) -> tuple[list[int] | None, str]:
    try:
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoTokenizer
    except ImportError as exc:
        return None, f"tokenizer skipped ({type(exc).__name__}: {exc})"

    cfg = try_to_load_from_cache(ZIMAGE_REPO, "tokenizer/tokenizer_config.json")
    if not isinstance(cfg, str):
        return None, "tokenizer skipped (Z-Image-Turbo tokenizer not found in local HF cache)"

    tokenizer = AutoTokenizer.from_pretrained(str(Path(cfg).parent), local_files_only=True)
    counts: list[int] = []
    for prompt in prompts:
        templated = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.positive}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        ids = tokenizer(templated, truncation=False).input_ids
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        if ids and isinstance(ids[0], list):
            (ids,) = ids
        counts.append(len(ids))
    return counts, f"verified via cached Qwen3 tokenizer ({Path(cfg).parent})"


def manifest_payload(
    items: Sequence[PreparedItem],
    token_counts: Sequence[int] | None,
    token_status: str,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        qwen_tokens = None if token_counts is None else int(token_counts[idx])
        rows.append(
            {
                "key": f"{item.case.case_id}__{item.arm}",
                "case_id": item.case.case_id,
                "category": item.case.category,
                "label": item.case.label,
                "arm": item.arm,
                "gender": item.case.gender,
                "age": item.case.age,
                "nation": item.case.nation,
                "nation_name": nation_name(item.case.nation),
                "unique_id": item.case.unique_id,
                "image_version": item.case.image_version,
                "candidate_index": item.case.candidate_index,
                "framing": item.case.framing,
                "aspect": item.case.aspect,
                "size": list(item.case.size),
                "face_realism": item.case.face_realism,
                "palette_mode": item.case.palette_mode,
                "height_cm": item.case.height_cm,
                "strength": item.case.strength,
                "seed": item.seed,
                "crop": item.shot.crop,
                "backdrop": item.backdrop.describe(),
                "run_cutout": item.case.run_cutout,
                "continuity_group": item.case.continuity_group,
                "ranking_group": item.case.ranking_group,
                "meta": dict(item.meta),
                "positive": item.prompt.positive,
                "negative": item.prompt.negative,
                "word_count": len(item.prompt.positive.split()),
                "qwen_tokens": qwen_tokens,
                "audit_issues": list(item.audit_issues),
                "notes": item.case.notes,
            }
        )

    arm_summary: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        words = [r["word_count"] for r in arm_rows]
        toks = [r["qwen_tokens"] for r in arm_rows if r["qwen_tokens"] is not None]
        arm_summary[arm] = {
            "count": len(arm_rows),
            "min_words": min(words) if words else 0,
            "max_words": max(words) if words else 0,
            "min_qwen_tokens": min(toks) if toks else None,
            "max_qwen_tokens": max(toks) if toks else None,
            "mean_qwen_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "over_512": sum(1 for t in toks if t >= MAX_FAST_TOKENS),
            "audit_failures": sum(len(r["audit_issues"]) for r in arm_rows),
        }

    unique_male_ids = sorted({item.case.unique_id for item in items if item.case.gender == MAN})
    unique_female_ids = sorted({item.case.unique_id for item in items if item.case.gender == WOMAN})
    female_regional_cases = [
        item.case.case_id
        for item in items
        if item.case.category == "female_regional" and item.arm == "control"
    ]

    digest = hashlib.sha256(
        json.dumps(
            [(r["key"], r["seed"], r["positive"], r["negative"]) for r in rows],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "study": "FEAT-043",
        "career": STUDY_CAREER,
        "manifest_sha256": digest,
        "unique_male_identities": len(unique_male_ids),
        "unique_female_identities": len(unique_female_ids),
        "female_regional_slice_count": len(female_regional_cases),
        "case_counts": dict(Counter(item.case.category for item in items if item.arm == "control")),
        "total_renders": len(rows),
        "token_status": token_status,
        "arm_summary": arm_summary,
        "items": rows,
    }


# --- GPU Execution, EVA02 QC, BiRefNet Cutouts, Gunzo Cards & Galleries ------------------------


def _default_cache_root() -> Path | None:
    local_quant = _REPO_ROOT / "data" / "quantized-zimage"
    if local_quant.is_dir():
        return local_quant
    return None


def _expectation_for_item(item: PreparedItem) -> Any:
    from kitshot.render import quality_checks as qc

    wear = item.wear or dress(_KIT_STRIPES_RW, "manager", "suit and tie", "none", "grey")
    if item.case.gender == MAN:
        assert item.man is not None
        return qc.man_expectation(item.man, item.case.age, wear, shot=item.shot, photo=True)
    return qc.expectation(
        item.sheet,
        wear,
        my_club=item.my_club,
        framing=item.case.framing,
        photo=True,
        shot=item.shot,
    )


def _check_token_budget(key: str, tokens: int) -> None:
    if not 0 < tokens < MAX_FAST_TOKENS:
        raise RuntimeError(f"{key}: invalid Qwen3 token count {tokens} (expected 1..511)")


def _render_record_matches(item: PreparedItem, record: Mapping[str, Any], out_dir: Path) -> bool:
    """Resume only a render whose recorded inputs and decoded pixels still match."""
    from PIL import Image

    key = f"{item.case.case_id}__{item.arm}"
    image = f"images/{key}.png"
    tokens = record.get("qwen_tokens")
    if (
        record.get("key") != key
        or record.get("positive") != item.prompt.positive
        or record.get("negative", "") != item.prompt.negative
        or record.get("seed") != item.seed
        or record.get("size") != list(item.case.size)
        or record.get("framing") != item.case.framing
        or record.get("aspect") != item.case.aspect
        or record.get("image") != image
        or not isinstance(tokens, int)
        or not 0 < tokens < MAX_FAST_TOKENS
    ):
        return False
    try:
        with Image.open(out_dir / image) as raw:
            return raw.size == item.case.size and hashlib.sha256(
                raw.convert("RGB").tobytes()
            ).hexdigest() == record.get("rgb_sha256")
    except (OSError, ValueError):
        return False


def _render_and_audit(
    items: Sequence[PreparedItem],
    out_dir: Path,
    *,
    cache_root: Path | None,
    force: bool = False,
    limit: int | None = None,
    skip_cutouts: bool = False,
) -> dict[str, Any]:
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "results.json"

    existing: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    if results_path.is_file() and not force:
        loaded = json.loads(results_path.read_text("utf-8"))
        existing = {row["key"]: row for row in loaded.get("records", [])}

    todo_items = list(items[:limit] if limit is not None else items)
    pending = []
    for item in todo_items:
        key = f"{item.case.case_id}__{item.arm}"
        if not _render_record_matches(item, existing.get(key, {}), out_dir):
            existing.pop(key, None)
            pending.append(item)

    t_start = time.monotonic()
    load_seconds = 0.0
    encode_seconds = 0.0
    peak_mem: dict[str, float] = loaded.get("peak_memory_gib", {})
    renderer_settings: dict[str, Any] = loaded.get("renderer_settings", {})
    device_name = loaded.get("device", "resumed")
    if pending:
        from kitshot.render import quality_checks as qc
        from kitshot.render.gpu import prepare_environment
        from kitshot.render.tagger import Eva02Tagger
        from kitshot.render.zimage import ZImageRenderer

        prepare_environment()
        import torch

        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(
            f"[FEAT-043] Loading production ZImageRenderer (cache_root={cache_root}, "
            f"pending={len(pending)}/{len(todo_items)})...",
            flush=True,
        )
        t0 = time.monotonic()
        renderer = ZImageRenderer(cache_root=cache_root)
        tagger = Eva02Tagger(offload=True)
        torch.cuda.synchronize()
        load_seconds = round(time.monotonic() - t0, 2)
        renderer_settings = renderer.settings()
        torch.cuda.reset_peak_memory_stats()

        try:
            token_map: dict[str, int] = {}
            for item in pending:
                key = f"{item.case.case_id}__{item.arm}"
                tokens = renderer.prompt_tokens(item.prompt)
                _check_token_budget(key, tokens)
                token_map[key] = tokens

            t_enc = time.monotonic()
            # Deduplicate identical prompts (e.g. 3-candidate ranking sets share one prompt!)
            unique_prompts = list(dict.fromkeys(item.prompt for item in pending))
            encoded = renderer.prepare(unique_prompts)
            torch.cuda.synchronize()
            encode_seconds = round(time.monotonic() - t_enc, 2)
            print(
                f"[FEAT-043] Loaded in {load_seconds}s; encoded {encoded} unique prompts in "
                f"{encode_seconds}s (max tokens={max(token_map.values())}).",
                flush=True,
            )

            for idx, item in enumerate(pending, 1):
                key = f"{item.case.case_id}__{item.arm}"
                t_img = time.monotonic()
                img = renderer.render(item.prompt, item.seed, size=item.case.size)
                torch.cuda.synchronize()
                render_s = round(time.monotonic() - t_img, 2)

                img_path = images_dir / f"{key}.png"
                img.save(img_path, format="PNG")

                tags = tagger([img])[0]
                ht = qc.head_top(img)
                exp = _expectation_for_item(item)
                chk = qc.check(tags, exp, ht)
                diag = {tag: round(tags.p(tag), 4) for tag in DIAGNOSTIC_TAGS}
                rgb_sha = hashlib.sha256(img.convert("RGB").tobytes()).hexdigest()

                rec = {
                    "key": key,
                    "case_id": item.case.case_id,
                    "category": item.case.category,
                    "label": item.case.label,
                    "arm": item.arm,
                    "gender": item.case.gender,
                    "age": item.case.age,
                    "nation": item.case.nation,
                    "unique_id": item.case.unique_id,
                    "image_version": item.case.image_version,
                    "candidate_index": item.case.candidate_index,
                    "framing": item.case.framing,
                    "aspect": item.case.aspect,
                    "size": list(item.case.size),
                    "face_realism": item.case.face_realism,
                    "seed": item.seed,
                    "qwen_tokens": token_map[key],
                    "render_seconds": render_s,
                    "image": f"images/{key}.png",
                    "rgb_sha256": rgb_sha,
                    "passed": chk.passed,
                    "failures": list(chk.failures),
                    "rating": chk.rating,
                    "p_general": round(chk.p_general, 4),
                    "score": round(chk.score, 4),
                    "tiebreak": round(chk.tiebreak, 4),
                    "head_top": None if chk.head_top is None else round(chk.head_top, 4),
                    "traits": {k: round(v, 4) for k, v in chk.traits.items()},
                    "diagnostics": diag,
                    "top_tags": tags.above_threshold(limit=30),
                    "meta": dict(item.meta),
                    "positive": item.prompt.positive,
                    "negative": item.prompt.negative,
                }
                existing[key] = rec
                print(
                    f"  [{idx:03d}/{len(pending):03d}] {key}: {render_s:.2f}s | "
                    f"tok={token_map[key]} | qc={'PASS' if chk.passed else 'FAIL'} "
                    f"(gen={chk.p_general:.3f}, sc={chk.score:.3f}, ht={chk.head_top})",
                    flush=True,
                )

                _write_results_file(
                    results_path,
                    existing,
                    todo_items,
                    device=device_name,
                    load_seconds=load_seconds,
                    encode_seconds=encode_seconds,
                    peak_mem=renderer.memory(),
                    renderer_settings=renderer_settings,
                    total_seconds=round(time.monotonic() - t_start, 2),
                )
            peak_mem = renderer.memory()
        finally:
            tagger.close()
            renderer.close()
    else:
        load_seconds = loaded.get("load_seconds", 0.0)
        encode_seconds = loaded.get("encode_seconds", 0.0)
        print(
            f"[FEAT-043] All {len(todo_items)} renders already present; verifying & rebuilding reports."
        )

    cutout_report: dict[str, Any] | None = None
    if not skip_cutouts:
        cutout_report = _run_cutout_and_gunzo_audit(todo_items, existing, out_dir)

    ranking_report = _build_ranking_replay_report(todo_items, existing)
    (out_dir / "ranking_replay.json").write_text(
        json.dumps(ranking_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = _write_results_file(
        results_path,
        existing,
        todo_items,
        device=device_name,
        load_seconds=load_seconds,
        encode_seconds=encode_seconds,
        peak_mem=peak_mem,
        renderer_settings=renderer_settings,
        total_seconds=(
            round(time.monotonic() - t_start, 2) if pending else loaded.get("total_seconds", 0.0)
        ),
        cutout_summary=cutout_report["summary"] if cutout_report else None,
        ranking_summary=ranking_report["summary"],
    )
    build_galleries_and_sheets(out_dir, todo_items, existing, cutout_report=cutout_report)
    return summary


def _mask_metrics(mask_img: Any, qc_head_top: float | None) -> dict[str, Any]:
    """Compute quantitative BiRefNet matte health metrics."""
    raw = mask_img.convert("L")
    w, h = raw.size
    px = raw.tobytes()
    total = w * h
    fg_sum = sum(px)
    fg_ratio = fg_sum / (255.0 * total)
    soft = sum(1 for v in px if 10 < v < 245) / total

    # Top 4 rows border leak (should be near 0 for clean studio backdrop)
    top_slice = px[: w * 4]
    top_leak = sum(top_slice) / (255.0 * len(top_slice))

    # Top-left and top-right 32x32 corners leak
    corner_vals: list[int] = []
    for y in range(32):
        row_off = y * w
        corner_vals.extend(px[row_off : row_off + 32])
        corner_vals.extend(px[row_off + w - 32 : row_off + w])
    corner_leak = sum(corner_vals) / (255.0 * len(corner_vals))

    # First row with >2% foreground alpha (>=128)
    mask_ht: float | None = None
    thresh = max(1, int(0.02 * w))
    for y in range(h):
        row = px[y * w : (y + 1) * w]
        if sum(1 for v in row if v >= 128) >= thresh:
            mask_ht = y / h
            break

    ht_delta = (
        round(abs(mask_ht - qc_head_top), 4)
        if mask_ht is not None and qc_head_top is not None
        else None
    )
    return {
        "fg_ratio": round(fg_ratio, 4),
        "edge_soft_ratio": round(soft, 4),
        "top_border_leak": round(top_leak, 4),
        "corner_leak": round(corner_leak, 4),
        "mask_head_top": None if mask_ht is None else round(mask_ht, 4),
        "qc_head_top": qc_head_top,
        "head_top_delta": ht_delta,
        "clean_matte": (0.20 <= fg_ratio <= 0.85 and corner_leak < 0.02 and top_leak < 0.05),
    }


def _run_cutout_and_gunzo_audit(
    items: Sequence[PreparedItem],
    records: Mapping[str, Any],
    out_dir: Path,
) -> dict[str, Any]:
    """Run production BiRefNetLiteMatting and Gunzo card composition on flagged paired cases."""
    from PIL import Image, ImageDraw

    from kitshot.core.settings_values import CUTOUT_MODEL
    from kitshot.render.card import compose_card
    from kitshot.render.cutout import create_masker

    cut_dir = out_dir / "cutouts"
    cut_dir.mkdir(parents=True, exist_ok=True)

    # Select flagged cases (control vs primary treatment arm).
    by_case: dict[str, list[PreparedItem]] = {}
    for item in items:
        if item.case.run_cutout and f"{item.case.case_id}__{item.arm}" in records:
            by_case.setdefault(item.case.case_id, []).append(item)

    target_pairs: list[tuple[PreparedItem, PreparedItem]] = []
    for citems in by_case.values():
        ctrl = next((i for i in citems if i.arm == "control"), None)
        treat = next(
            (
                i
                for i in reversed(citems)
                if i.arm in ("f5_combined", "f4_female_region", "f3_body_coupled", "f2_editorial")
            ),
            None,
        )
        if ctrl is not None and treat is not None:
            target_pairs.append((ctrl, treat))

    if not target_pairs:
        return {"summary": {}, "records": []}

    print(
        f"[FEAT-043] Running production BiRefNet cutout + Gunzo card audit on "
        f"{len(target_pairs)} paired cases ({len(target_pairs) * 2} portraits)...",
        flush=True,
    )
    masker = create_masker(CUTOUT_MODEL)
    cutout_rows: list[dict[str, Any]] = []
    for ctrl, treat in target_pairs:
        for item in (ctrl, treat):
            key = f"{item.case.case_id}__{item.arm}"
            rec = records[key]
            src_path = out_dir / rec["image"]
            with Image.open(src_path) as raw:
                rgb = raw.convert("RGB")
                mask = masker(rgb)
                mask.save(cut_dir / f"{key}__mask.png", format="PNG")
                # Composite cutout over magenta-slate diagnostic background to catch halos cleanly.
                bg_diag = Image.new("RGB", rgb.size, (32, 46, 68))
                cut_preview = Image.composite(rgb, bg_diag, mask)
                cut_preview.save(cut_dir / f"{key}__cutout.png", format="PNG")
                # Compose production Gunzo card.
                body_col = item.case.shirt_rgbs[0] if item.case.shirt_rgbs else (196, 30, 42)
                acc_col = (
                    item.case.shirt_rgbs[1]
                    if item.case.shirt_rgbs and len(item.case.shirt_rgbs) > 1
                    else (238, 240, 244)
                )
                spec = CardSpec(
                    name=item.case.case_id.split("_")[0] + " SYNTHETIC",
                    body=body_col,
                    accent=acc_col,
                )
                card = compose_card(
                    rgb, (512, 512) if item.case.aspect == "1:1" else (448, 576), spec, mask
                )
                card.save(cut_dir / f"{key}__gunzo.png", format="PNG")

            metrics = _mask_metrics(mask, rec["head_top"])
            cutout_rows.append(
                {
                    "key": key,
                    "case_id": item.case.case_id,
                    "arm": item.arm,
                    "role": "control" if item.arm == "control" else "editorial_treatment",
                    "backdrop": item.backdrop.describe(),
                    "lighting_id": rec["meta"].get("lighting_id", ""),
                    **metrics,
                }
            )
            print(
                f"  [MATTE] {key}: fg={metrics['fg_ratio']:.3f} soft={metrics['edge_soft_ratio']:.4f} "
                f"corner={metrics['corner_leak']:.4f} ht_delta={metrics['head_top_delta']} "
                f"clean={metrics['clean_matte']}",
                flush=True,
            )

    # Summary comparing control vs editorial_treatment
    summary: dict[str, Any] = {}
    for role in ("control", "editorial_treatment"):
        rlist = [r for r in cutout_rows if r["role"] == role]
        n = len(rlist)
        if not n:
            continue
        deltas = [r["head_top_delta"] for r in rlist if r["head_top_delta"] is not None]
        summary[role] = {
            "count": n,
            "clean_matte_count": sum(1 for r in rlist if r["clean_matte"]),
            "mean_fg_ratio": round(sum(r["fg_ratio"] for r in rlist) / n, 4),
            "mean_edge_soft_ratio": round(sum(r["edge_soft_ratio"] for r in rlist) / n, 4),
            "max_corner_leak": max(r["corner_leak"] for r in rlist),
            "max_top_border_leak": max(r["top_border_leak"] for r in rlist),
            "mean_head_top_delta": round(sum(deltas) / len(deltas), 4) if deltas else None,
        }

    # Build a visual Cutout & Gunzo comparison contact sheet
    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    cell_w, cell_h, pad, hdr = 270, 320, 14, 28
    canvas = Image.new(
        "RGB",
        (pad + 4 * (cell_w + pad), pad + len(target_pairs) * (cell_h + hdr + pad)),
        (16, 20, 28),
    )
    draw = ImageDraw.Draw(canvas)
    row_by_key = {r["key"]: r for r in cutout_rows}
    for r_idx, (ctrl, treat) in enumerate(target_pairs):
        y0 = pad + r_idx * (cell_h + hdr + pad)
        draw.text(
            (pad, y0 + 5),
            f"{ctrl.case.case_id} [{ctrl.backdrop.describe()}] — Control vs {treat.arm}",
            fill=(235, 240, 248),
        )
        ck = f"{ctrl.case.case_id}__{ctrl.arm}"
        tk = f"{treat.case.case_id}__{treat.arm}"
        cols = [
            ("Control Cutout", cut_dir / f"{ck}__cutout.png", row_by_key[ck]),
            (f"{treat.arm} Cutout", cut_dir / f"{tk}__cutout.png", row_by_key[tk]),
            ("Control Gunzo", cut_dir / f"{ck}__gunzo.png", row_by_key[ck]),
            (f"{treat.arm} Gunzo", cut_dir / f"{tk}__gunzo.png", row_by_key[tk]),
        ]
        for c_idx, (title, fpath, m) in enumerate(cols):
            x0 = pad + c_idx * (cell_w + pad)
            if fpath.is_file():
                with Image.open(fpath) as raw:
                    im = raw.convert("RGB")
                    im.thumbnail((cell_w - 8, 255), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + hdr))
            draw.text((x0 + 4, y0 + hdr + 264), title, fill=(190, 215, 245))
            if c_idx < 2:
                draw.text(
                    (x0 + 4, y0 + hdr + 284),
                    f"fg={m['fg_ratio']:.2f} crn={m['corner_leak']:.3f} dHT={m['head_top_delta']}",
                    fill=(140, 220, 170) if m["clean_matte"] else (255, 110, 110),
                )
    canvas.save(sheets_dir / "10_cutouts_and_gunzo.png", format="PNG")

    payload = {"study": "FEAT-043-cutouts", "summary": summary, "records": cutout_rows}
    (out_dir / "cutouts.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def _mean_head_top(rows: Sequence[Mapping[str, Any]]) -> float | None:
    measured = [row["head_top"] for row in rows if row["head_top"] is not None]
    return round(sum(measured) / len(measured), 4) if measured else None


def _build_ranking_replay_report(
    items: Sequence[PreparedItem],
    records: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare EVA02 `quality_checks.score()` & `best()` across 3-candidate sets."""
    groups: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for item in items:
        if item.case.ranking_group is None:
            continue
        key = f"{item.case.case_id}__{item.arm}"
        if key not in records:
            continue
        groups.setdefault(item.case.ranking_group, {}).setdefault(item.arm, []).append(records[key])

    per_group: list[dict[str, Any]] = []
    score_deltas: list[float] = []
    general_deltas: list[float] = []
    for gid, arms_map in groups.items():
        entry: dict[str, Any] = {"ranking_group": gid, "arms": {}}
        for arm_name, recs in arms_map.items():
            recs_sorted = sorted(recs, key=lambda r: r["candidate_index"])
            passing = [r for r in recs_sorted if r["passed"]]
            winner = (
                max(passing, key=lambda r: (r["score"], r["tiebreak"], -r["candidate_index"]))
                if passing
                else None
            )
            entry["arms"][arm_name] = {
                "passed": f"{len(passing)}/{len(recs_sorted)}",
                "winner_cand": winner["candidate_index"] if winner else None,
                "winner_score": winner["score"] if winner else None,
                "mean_score": round(sum(r["score"] for r in recs_sorted) / len(recs_sorted), 4),
                "mean_p_general": round(
                    sum(r["p_general"] for r in recs_sorted) / len(recs_sorted), 4
                ),
                "mean_head_top": _mean_head_top(recs_sorted),
                "candidates": [
                    {
                        "cand": r["candidate_index"],
                        "passed": r["passed"],
                        "score": r["score"],
                        "p_general": r["p_general"],
                        "head_top": r["head_top"],
                        "traits": r["traits"],
                    }
                    for r in recs_sorted
                ],
            }
        if "control" in entry["arms"] and "f5_combined" in entry["arms"]:
            score_deltas.append(
                round(
                    entry["arms"]["f5_combined"]["mean_score"]
                    - entry["arms"]["control"]["mean_score"],
                    4,
                )
            )
            general_deltas.append(
                round(
                    entry["arms"]["f5_combined"]["mean_p_general"]
                    - entry["arms"]["control"]["mean_p_general"],
                    4,
                )
            )
        per_group.append(entry)

    return {
        "study": "FEAT-043-ranking-replay",
        "summary": {
            "groups": len(per_group),
            "mean_score_delta_f5_vs_ctrl": (
                round(sum(score_deltas) / len(score_deltas), 4) if score_deltas else None
            ),
            "mean_general_delta_f5_vs_ctrl": (
                round(sum(general_deltas) / len(general_deltas), 4) if general_deltas else None
            ),
        },
        "groups": per_group,
    }


def _write_results_file(
    results_path: Path,
    existing: Mapping[str, Any],
    items: Sequence[PreparedItem],
    *,
    device: str,
    load_seconds: float,
    encode_seconds: float,
    peak_mem: Mapping[str, float],
    renderer_settings: Mapping[str, Any],
    total_seconds: float,
    cutout_summary: Mapping[str, Any] | None = None,
    ranking_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    ordered = [
        existing[f"{item.case.case_id}__{item.arm}"]
        for item in items
        if f"{item.case.case_id}__{item.arm}" in existing
    ]
    arm_stats: dict[str, dict[str, Any]] = {}
    for arm in ARMS:
        rows = [r for r in ordered if r["arm"] == arm]
        if not rows:
            continue
        n = len(rows)
        arm_stats[arm] = {
            "count": n,
            "qc_passed": sum(1 for r in rows if r["passed"]),
            "qc_pass_rate": round(100.0 * sum(1 for r in rows if r["passed"]) / n, 2),
            "min_p_general": min(r["p_general"] for r in rows),
            "mean_p_general": round(sum(r["p_general"] for r in rows) / n, 4),
            "mean_score": round(sum(r["score"] for r in rows) / n, 4),
            "mean_head_top": _mean_head_top(rows),
            "min_qwen_tokens": min(r["qwen_tokens"] for r in rows),
            "max_qwen_tokens": max(r["qwen_tokens"] for r in rows),
            "mean_qwen_tokens": round(sum(r["qwen_tokens"] for r in rows) / n, 1),
            "mean_render_seconds": round(sum(r["render_seconds"] for r in rows) / n, 2),
            "max_sleeveless_p": max(r["diagnostics"]["sleeveless"] for r in rows),
            "mean_lipstick_p": round(sum(r["diagnostics"]["lipstick"] for r in rows) / n, 4),
            "mean_makeup_p": round(sum(r["diagnostics"]["makeup"] for r in rows) / n, 4),
            "max_english_text_p": max(r["diagnostics"]["english text"] for r in rows),
        }

    payload = {
        "study": "FEAT-043",
        "device": device,
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "total_seconds": total_seconds,
        "peak_memory_gib": dict(peak_mem),
        "renderer_settings": dict(renderer_settings),
        "arm_stats": arm_stats,
        "cutout_summary": cutout_summary,
        "ranking_summary": ranking_summary,
        "records": ordered,
    }
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _make_circular_thumb(img: Any, size: int = 68) -> Any:
    from PIL import Image, ImageDraw, ImageOps

    cropped = ImageOps.fit(
        img.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.22)
    )
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse((1, 1, size - 2, size - 2), fill=255)
    canvas = Image.new("RGB", (size, size), (24, 28, 36))
    canvas.paste(cropped, (0, 0), mask)
    ImageDraw.Draw(canvas).ellipse((1, 1, size - 2, size - 2), outline=(90, 105, 130), width=2)
    return canvas


def build_galleries_and_sheets(
    out_dir: Path,
    items: Sequence[PreparedItem],
    records: Mapping[str, Any],
    *,
    cutout_report: Mapping[str, Any] | None = None,
) -> None:
    from PIL import Image, ImageDraw

    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    by_case: dict[str, list[PreparedItem]] = {}
    for item in items:
        by_case.setdefault(item.case.case_id, []).append(item)

    groups = [
        ("01_narrative_f1_f2", [c for c in by_case if c.startswith("A")]),
        (
            "02_editorial_anatomy_a",
            [c for c in by_case if c.startswith(("B01", "B02", "B03", "B04", "B05"))],
        ),
        (
            "03_editorial_anatomy_b",
            [c for c in by_case if c.startswith(("B06", "B07", "B08", "B09", "B10"))],
        ),
        (
            "04_editorial_anatomy_c",
            [c for c in by_case if c.startswith(("B11", "B12", "B13", "B14"))],
        ),
        (
            "05_body_coupling_a",
            [c for c in by_case if c.startswith(("C01", "C02", "C03", "C04", "C05"))],
        ),
        ("06_body_coupling_b", [c for c in by_case if c.startswith(("C06", "C07", "C08", "C09"))]),
        ("07_continuity_series", [c for c in by_case if c.startswith("D")]),
        ("08_female_regional_slice", [c for c in by_case if c.startswith("F")]),
        ("09_studio_wrapper", [c for c in by_case if c.startswith("S")]),
        ("11_ranking_replay_a", [c for c in by_case if c.startswith(("R01", "R02"))]),
        ("12_ranking_replay_b", [c for c in by_case if c.startswith(("R03", "R04"))]),
    ]

    for sheet_name, case_ids in groups:
        present = [cid for cid in case_ids if cid in by_case]
        if not present:
            continue
        max_cols = max(len(by_case[cid]) for cid in present)
        cell_w, cell_h, pad, header_h = 340, 440, 16, 34
        canvas_w = pad + max_cols * (cell_w + pad)
        canvas_h = pad + len(present) * (cell_h + header_h + pad)
        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 22, 30))
        draw = ImageDraw.Draw(canvas)

        for row_idx, cid in enumerate(present):
            y0 = pad + row_idx * (cell_h + header_h + pad)
            case_obj = by_case[cid][0].case
            draw.text(
                (pad, y0 + 6),
                f"{cid} [{case_obj.framing} {case_obj.aspect} {case_obj.face_realism}] — {case_obj.label}",
                fill=(235, 240, 248),
            )
            for col_idx, item in enumerate(by_case[cid]):
                key = f"{cid}__{item.arm}"
                rec = records.get(key)
                if rec is None:
                    continue
                img_file = out_dir / rec["image"]
                if not img_file.is_file():
                    continue
                x0 = pad + col_idx * (cell_w + pad)
                y_img = y0 + header_h
                with Image.open(img_file) as raw:
                    im = raw.convert("RGB")
                    im.thumbnail((cell_w - 10, 320), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x0 + (cell_w - im.width) // 2, y_img))
                    canvas.paste(
                        _make_circular_thumb(raw, size=68), (x0 + cell_w - 76, y_img + 328)
                    )

                status = "PASS" if rec["passed"] else "FAIL"
                meta1 = f"{item.arm} | {status} | tok={rec['qwen_tokens']}"
                meta2 = f"gen={rec['p_general']:.3f} sc={rec['score']:.2f} ht={rec['head_top']}"
                meta3 = (
                    f"tier={rec['meta'].get('realism_tier', '-')} "
                    f"lip={rec['diagnostics']['lipstick']:.2f} "
                    f"txt={rec['diagnostics']['english text']:.2f}"
                )
                draw.text(
                    (x0 + 4, y_img + 332),
                    meta1,
                    fill=(140, 220, 170) if rec["passed"] else (255, 110, 110),
                )
                draw.text((x0 + 4, y_img + 352), meta2, fill=(200, 210, 225))
                draw.text((x0 + 4, y_img + 372), meta3, fill=(180, 195, 215))

        canvas.save(sheets_dir / f"{sheet_name}.png", format="PNG")

    _write_blind_html(out_dir, by_case, records, cutout_report=cutout_report)


def _write_blind_html(
    out_dir: Path,
    by_case: Mapping[str, list[PreparedItem]],
    records: Mapping[str, Any],
    *,
    cutout_report: Mapping[str, Any] | None = None,
) -> None:
    cards_html: list[str] = []
    blind_key: list[dict[str, Any]] = []
    cutout_by_key = {r["key"]: r for r in cutout_report.get("records", [])} if cutout_report else {}

    (out_dir / "blind_images").mkdir(exist_ok=True)
    for number, (cid, case_items) in enumerate(by_case.items(), start=1):
        case_obj = case_items[0].case
        scored = [
            (derive_seed("feat043 blind order", cid, item.arm), item)
            for item in case_items
            if f"{cid}__{item.arm}" in records
        ]
        scored.sort(key=lambda pair: pair[0])
        if not scored:
            continue

        slot_labels = ["Option A", "Option B", "Option C", "Option D"]
        mapping: dict[str, str] = {}
        cols_html: list[str] = []
        for idx, (_, item) in enumerate(scored):
            slot = slot_labels[idx]
            key = f"{cid}__{item.arm}"
            rec = records[key]
            # Keep model names out of hover URLs and full-resolution tabs.
            blind_image = f"blind_images/{number:03d}_{idx + 1}.png"
            shutil.copyfile(out_dir / "images" / f"{key}.png", out_dir / blind_image)
            mapping[slot] = item.arm
            diag = rec["diagnostics"]
            badge_cls = "pass" if rec["passed"] else "fail"
            cut_html = ""
            if key in cutout_by_key:
                cm = cutout_by_key[key]
                cut_html = (
                    f'<div class="cutout-row reveal-label hidden">'
                    f'<img src="cutouts/{html.escape(key)}__cutout.png" alt="cutout" loading="lazy"/>'
                    f'<img src="cutouts/{html.escape(key)}__gunzo.png" alt="gunzo" loading="lazy"/>'
                    f'<div class="metrics reveal-label hidden">matte fg={cm["fg_ratio"]:.2f} crn={cm["corner_leak"]:.3f} '
                    f"dHT={cm['head_top_delta']}</div></div>"
                )
            cols_html.append(
                f"""
                <div class="arm-col">
                  <div class="arm-head">
                    <span class="blind-label">{slot}</span>
                    <span class="reveal-label hidden">{html.escape(item.arm)}</span>
                    <span class="badge {badge_cls} reveal-label hidden">{"PASS" if rec["passed"] else "FAIL"}</span>
                  </div>
                  <a href="{blind_image}" target="_blank" title="Open full PNG">
                    <img class="full-img" src="{blind_image}" alt="{slot}" loading="lazy"/>
                  </a>
                  <div class="fm-row">
                    <div class="fm-box">
                      <div class="fm-profile-frame">
                        <img src="{blind_image}" alt="FM profile" loading="lazy"/>
                      </div>
                      <div class="fm-cap">FM Profile</div>
                    </div>
                    <div class="fm-box">
                      <div class="fm-circle-lg">
                        <img src="{blind_image}" alt="56px" loading="lazy"/>
                      </div>
                      <div class="fm-cap">56px</div>
                    </div>
                    <div class="fm-box">
                      <div class="fm-circle-sm">
                        <img src="{blind_image}" alt="36px" loading="lazy"/>
                      </div>
                      <div class="fm-cap">36px</div>
                    </div>
                  </div>
                  {cut_html}
                  <div class="metrics reveal-label hidden">
                    tok {rec["qwen_tokens"]} · gen {rec["p_general"]:.3f} · sc {rec["score"]:.2f} ·
                    ht {rec["head_top"]} · lip {diag["lipstick"]:.2f} · txt {diag["english text"]:.2f}
                  </div>
                  <details class="prompt-box reveal-label hidden">
                    <summary>Prompt &amp; metadata</summary>
                    <p><strong>Meta:</strong> {html.escape(json.dumps(rec["meta"], ensure_ascii=False))}</p>
                    <p><strong>Prompt:</strong> {html.escape(rec["positive"])}</p>
                  </details>
                </div>
                """
            )

        blind_key.append({"case_id": cid, "category": case_obj.category, "mapping": mapping})
        cards_html.append(
            f"""
            <section class="case-card" data-category="{html.escape(case_obj.category)}">
              <h2>{html.escape(cid)} <span class="meta">[{case_obj.category} · {case_obj.framing} · {case_obj.aspect} · {case_obj.face_realism}]</span></h2>
              <p class="desc reveal-label hidden">{html.escape(case_obj.label)} — {html.escape(case_obj.notes)}</p>
              <div class="arms-grid cols-{len(scored)}">{"".join(cols_html)}</div>
            </section>
            """
        )

    (out_dir / "blind_key.json").write_text(
        json.dumps(blind_key, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>FEAT-043 Blind A/B Gallery — Z-Image-Turbo Narrative, Realism, Body &amp; Lighting</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #10141c; color: #e6edf5; margin: 0; padding: 20px; }}
  header {{ position: sticky; top: 0; background: #10141cee; backdrop-filter: blur(8px); padding: 12px 0; border-bottom: 1px solid #253042; z-index: 10; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  header h1 {{ margin: 0; font-size: 18px; margin-right: auto; }}
  button {{ background: #23324a; color: #e6edf5; border: 1px solid #3a4f73; border-radius: 6px; padding: 6px 11px; cursor: pointer; font-size: 12px; }}
  button.active {{ background: #2c6bed; border-color: #5b8ff9; }}
  .case-card {{ background: #171d28; border: 1px solid #263142; border-radius: 10px; padding: 16px; margin: 18px 0; }}
  .case-card h2 {{ margin: 0 0 4px 0; font-size: 16px; }}
  .meta {{ font-weight: 400; color: #95a5bd; font-size: 13px; }}
  .desc {{ margin: 0 0 14px 0; color: #b5c2d4; font-size: 13px; }}
  .arms-grid {{ display: grid; gap: 14px; }}
  .cols-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .cols-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .cols-4 {{ grid-template-columns: repeat(4, minmax(0, 1fr)); }}
  .arm-col {{ background: #11161f; border: 1px solid #222d3d; border-radius: 8px; padding: 10px; }}
  .arm-head {{ display: flex; gap: 8px; align-items: center; margin-bottom: 8px; font-weight: 600; font-size: 14px; }}
  .reveal-label {{ color: #8ad8ff; }}
  .hidden {{ display: none !important; }}
  .badge {{ margin-left: auto; font-size: 11px; padding: 2px 6px; border-radius: 4px; }}
  .badge.pass {{ background: #17492f; color: #8ff0b7; }}
  .badge.fail {{ background: #5a1c22; color: #ff9fa8; }}
  .full-img {{ width: 100%; height: auto; border-radius: 6px; display: block; background: #0b0e14; }}
  .fm-row {{ display: flex; gap: 12px; align-items: flex-end; margin-top: 10px; padding-top: 8px; border-top: 1px solid #1f2937; }}
  .fm-box {{ text-align: center; }}
  .fm-cap {{ font-size: 11px; color: #8d9cb2; margin-top: 4px; }}
  .fm-profile-frame {{ width: 96px; height: 96px; border-radius: 10px; overflow: hidden; border: 1px solid #304057; }}
  .fm-profile-frame img {{ width: 100%; height: 108%; object-fit: cover; object-position: center 15%; }}
  .fm-circle-lg {{ width: 56px; height: 56px; border-radius: 50%; overflow: hidden; border: 2px solid #3c4f6b; margin: 0 auto; }}
  .fm-circle-lg img {{ width: 100%; height: 100%; object-fit: cover; object-position: center 18%; }}
  .fm-circle-sm {{ width: 36px; height: 36px; border-radius: 50%; overflow: hidden; border: 1.5px solid #3c4f6b; margin: 0 auto; }}
  .fm-circle-sm img {{ width: 100%; height: 100%; object-fit: cover; object-position: center 18%; }}
  .cutout-row {{ display: flex; gap: 8px; align-items: center; flex-wrap: wrap; margin-top: 8px; padding-top: 8px; border-top: 1px solid #1f2937; }}
  .cutout-row img {{ width: 88px; height: auto; border-radius: 6px; border: 1px solid #2c3a50; }}
  .metrics {{ margin-top: 8px; font-family: ui-monospace, monospace; font-size: 11px; color: #9db0c9; }}
  .prompt-box {{ margin-top: 8px; font-size: 12px; color: #c4d0e0; }}
  .prompt-box summary {{ cursor: pointer; color: #7bb2ff; }}
</style>
</head>
<body>
<header>
  <h1>FEAT-043 Blind A/B Gallery</h1>
  <button id="toggleReveal" onclick="toggleReveal()">Reveal Arm Labels &amp; Prompts</button>
  <button class="active" onclick="filterCat('all', this)">All</button>
  <button onclick="filterCat('narrative', this)">Narrative (F1)</button>
  <button onclick="filterCat('editorial_anatomy', this)">Anatomy &amp; Light (F2)</button>
  <button onclick="filterCat('body_coupling', this)">Body Coupling (F3)</button>
  <button onclick="filterCat('continuity', this)">Continuity (F5)</button>
  <button onclick="filterCat('female_regional', this)">Female Regional (F4)</button>
  <button onclick="filterCat('studio', this)">Studio</button>
  <button onclick="filterCat('ranking', this)">EVA02 Ranking</button>
</header>
{"".join(cards_html)}
<script>
let revealed = false;
function toggleReveal() {{
  revealed = !revealed;
  document.querySelectorAll('.reveal-label').forEach(el => el.classList.toggle('hidden', !revealed));
  document.getElementById('toggleReveal').textContent = revealed ? 'Hide Arm Labels (Blind)' : 'Reveal Arm Labels & Prompts';
}}
function filterCat(cat, btn) {{
  document.querySelectorAll('header button').forEach(b => {{ if (b.id !== 'toggleReveal') b.classList.remove('active'); }});
  btn.classList.add('active');
  document.querySelectorAll('.case-card').forEach(card => {{
    card.style.display = (cat === 'all' || card.dataset.category === cat) ? '' : 'none';
  }});
}}
</script>
</body>
</html>
"""
    (out_dir / "blind_gallery.html").write_text(page, encoding="utf-8")


# --- CLI Entry Point ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FEAT-043 Z-Image-Turbo narrative, realism, body, lighting & female regional A/B study.",
        epilog=(
            "The historic control arm alone is exempt from audits for stocky builds under age 19 "
            "and club bans on muscular build cues to preserve the baseline. All arms retain the other safety, "
            "youth anatomy and beard guards."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic manifest, run safety/youth/beard/grammar audits & local Qwen3 token check.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Run paired RTX 4080 renders, EVA02 QC, BiRefNet cutouts, Gunzo cards & blind HTML gallery.",
    )
    parser.add_argument(
        "--skip-cutouts",
        action="store_true",
        help="Skip the BiRefNet cutout & Gunzo card pass during --render.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory (defaults to ignored data/qa/1.3.0/faces).",
    )
    parser.add_argument(
        "--cache-root",
        type=Path,
        default=None,
        help="Optional local quantized Z-Image component cache root.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-render existing PNGs instead of resuming.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap render items for smoke tests; write all outputs under OUT/smoke.",
    )
    parser.add_argument(
        "--verify-refinements",
        action="store_true",
        help="Run the 7-case Round-2 GPU verification fixing softbox/backdrop-edge artifacts and distinctive/characterful realism calibration.",
    )
    args = parser.parse_args(argv)
    if args.dry_run and (args.render or args.verify_refinements):
        parser.error("--dry-run cannot be combined with --render or --verify-refinements")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    return args


def _replace_once(text: str, old: str, new: str, *, context: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{context}: expected 1 occurrence of {old!r}, found {count}")
    return text.replace(old, new, 1)


def _prepare_round2_refinements(
    items: Sequence[PreparedItem],
) -> list[tuple[str, PreparedItem, str, Prompt, bool]]:
    """Construct and audit the exact Round-2 wording before loading GPU models."""
    by_key = {f"{it.case.case_id}__{it.arm}": it for it in items}

    _SOFTBOX_OLD = (
        "captured on an 85mm portrait lens with large diffused softbox lighting angled softly "
        "across the face, gentle shadow modeling along the cheekbones, clean background "
        "separation, sharp optical focus on the eyes, and authentic documentary realism"
    )
    _SOFTBOX_NEW = (
        "captured on an 85mm portrait lens with broad, softly diffused off-axis lighting across "
        "the face, gentle shadow modeling along the cheekbones, clean background separation, "
        "sharp optical focus on the eyes, and authentic documentary realism"
    )
    _BROADCAST_OLD = (
        "photographed on an 85mm portrait lens with clean, slightly angled broadcast media-day "
        "studio lighting, subtle facial contour modeling, crisp eye catchlights, and unretouched "
        "real-world skin detail"
    )
    _BROADCAST_NEW = (
        "photographed on an 85mm portrait lens with clean, slightly angled directional studio "
        "lighting, subtle facial contour modeling, and unretouched real-world skin detail"
    )

    specs: list[tuple[str, str, str, list[tuple[str, str]], bool]] = [
        (
            "R2_01_C06_no_softbox",
            "C06_youth17_tall_musc__f3_body_coupled",
            "C06 remove 'softbox' + seamless backdrop (fixes ht=0.000 light stand)",
            [
                (
                    "A two-tone red and grey studio background,",
                    "A seamless, uninterrupted two-tone red and grey studio background filling the entire frame,",
                ),
                (_SOFTBOX_OLD, _SOFTBOX_NEW),
            ],
            True,
        ),
        (
            "R2_02_C08_no_softbox",
            "C08_midhigh_188_str13__f3_body_coupled",
            "C08 remove 'softbox' + seamless backdrop (fixes ht=0.000 left softbox)",
            [
                (
                    "A two-tone grey and orange studio background,",
                    "A seamless, uninterrupted two-tone grey and orange studio background filling the entire frame,",
                ),
                (_SOFTBOX_OLD, _SOFTBOX_NEW),
            ],
            True,
        ),
        (
            "R2_03_D02c_seamless_pink",
            "D02c_kit_esp_v3_jacket__f5_combined",
            "D02c seamless full-frame backdrop + directional light (fixes ht=0.000 roll border)",
            [
                (
                    "A plain pink studio background,",
                    "A seamless, uninterrupted plain pink studio background filling the entire frame,",
                ),
                (_BROADCAST_OLD, _BROADCAST_NEW),
            ],
            True,
        ),
        (
            "R2_04_B07_char_documentary",
            "B07_pol28_characterful__f2_editorial",
            "B07 characterful tier -> candid unretouched documentary + rugged plain-featured anchor",
            [
                (
                    "An unretouched editorial club media-day headshot photograph of a 28-year-old broad-faced",
                    "A candid unretouched documentary club headshot photograph of a 28-year-old rugged, plain-featured, broad-faced",
                ),
                (_BROADCAST_OLD, _BROADCAST_NEW),
            ],
            False,
        ),
        (
            "R2_05_R01_dist_doc_c0",
            "R01_rank_ger26_dist_c0__f5_combined",
            "R01 c0 distinctive -> candid documentary + sturdy plain-featured anchor (breaks model drift)",
            [
                (
                    "An unretouched editorial club media-day portrait photograph of a 26-year-old narrow-faced",
                    "A candid unretouched documentary club portrait photograph of a 26-year-old plain-featured, sturdy-framed",
                ),
                (_BROADCAST_OLD, _BROADCAST_NEW),
            ],
            False,
        ),
        (
            "R2_06_R01_dist_doc_c1",
            "R01_rank_ger26_dist_c1__f5_combined",
            "R01 c1 distinctive -> candid documentary + sturdy plain-featured anchor",
            [
                (
                    "An unretouched editorial club media-day portrait photograph of a 26-year-old narrow-faced",
                    "A candid unretouched documentary club portrait photograph of a 26-year-old plain-featured, sturdy-framed",
                ),
                (_BROADCAST_OLD, _BROADCAST_NEW),
            ],
            False,
        ),
        (
            "R2_07_A01_dist_doc",
            "A01_eng24_stripes_face__f2_editorial",
            "A01 distinctive -> candid documentary + plain-featured anchor (keeps sculptural 85mm light)",
            [
                (
                    "An unretouched editorial club media-day headshot photograph of a 24-year-old broad-faced",
                    "A candid unretouched documentary club headshot photograph of a 24-year-old plain-featured, broad-faced",
                ),
            ],
            False,
        ),
    ]

    prepared: list[tuple[str, PreparedItem, str, Prompt, bool]] = []
    for ref_id, base_key, label, replacements, check_matte in specs:
        base_item = by_key[base_key]
        pos = base_item.prompt.positive
        for old, new in replacements:
            pos = _replace_once(pos, old, new, context=ref_id)
        prompt = Prompt(pos, base_item.prompt.negative)
        issues = audit_prompt(prompt, base_item.case, arm=base_item.arm, man=base_item.man)
        if issues:
            raise RuntimeError(f"{ref_id}: audit failed: {issues}")
        prepared.append((ref_id, base_item, label, prompt, check_matte))
    return prepared


def _run_round2_refinements(
    items: Sequence[PreparedItem],
    out_dir: Path,
    *,
    cache_root: Path | None,
) -> dict[str, Any]:
    prepared = _prepare_round2_refinements(items)
    from PIL import Image, ImageDraw

    from kitshot.core.settings_values import CUTOUT_MODEL
    from kitshot.render import quality_checks as qc
    from kitshot.render.cutout import create_masker
    from kitshot.render.gpu import prepare_environment
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    by_key = {f"{it.case.case_id}__{it.arm}": it for it in items}
    ref_dir = out_dir / "refinements"
    ref_dir.mkdir(parents=True, exist_ok=True)
    prepare_environment()
    import torch

    renderer = ZImageRenderer(cache_root=cache_root)
    tagger = Eva02Tagger(offload=True)
    results: list[dict[str, Any]] = []
    try:
        token_map = {rid: renderer.prompt_tokens(p) for rid, _, _, p, _ in prepared}
        for rid, tokens in token_map.items():
            _check_token_budget(rid, tokens)
        renderer.prepare([p for _, _, _, p, _ in prepared])
        for rid, base_item, label, prompt, check_matte in prepared:
            t0 = time.monotonic()
            img = renderer.render(prompt, base_item.seed, size=base_item.case.size)
            torch.cuda.synchronize()
            secs = round(time.monotonic() - t0, 2)
            out_img = ref_dir / f"{rid}.png"
            img.save(out_img, format="PNG")
            tags = tagger([img])[0]
            ht = qc.head_top(img)
            exp = _expectation_for_item(base_item)
            chk = qc.check(tags, exp, ht)
            diag = {tag: round(tags.p(tag), 4) for tag in DIAGNOSTIC_TAGS}
            results.append(
                {
                    "ref_id": rid,
                    "base_key": f"{base_item.case.case_id}__{base_item.arm}",
                    "label": label,
                    "qwen_tokens": token_map[rid],
                    "render_seconds": secs,
                    "passed": chk.passed,
                    "failures": list(chk.failures),
                    "p_general": round(chk.p_general, 4),
                    "score": round(chk.score, 4),
                    "head_top": None if chk.head_top is None else round(chk.head_top, 4),
                    "diagnostics": diag,
                    "check_matte": check_matte,
                    "positive": prompt.positive,
                    "image": f"refinements/{rid}.png",
                }
            )
            print(
                f"  [REF] {rid}: {secs:.2f}s | tok={token_map[rid]} | "
                f"qc={'PASS' if chk.passed else 'FAIL'} (gen={chk.p_general:.3f}, ht={chk.head_top})",
                flush=True,
            )
    finally:
        tagger.close()
        renderer.close()

    # Run BiRefNet cutout verification on the 3 fixed backdrop cases!
    masker = create_masker(CUTOUT_MODEL)
    for rec in results:
        if not rec["check_matte"]:
            continue
        with Image.open(out_dir / rec["image"]) as raw:
            mask = masker(raw.convert("RGB"))
            mask.save(ref_dir / f"{rec['ref_id']}__mask.png", format="PNG")
        rec["matte"] = _mask_metrics(mask, rec["head_top"])
        print(
            f"  [REF MATTE] {rec['ref_id']}: fg={rec['matte']['fg_ratio']:.3f} "
            f"corner={rec['matte']['corner_leak']:.4f} dHT={rec['matte']['head_top_delta']} "
            f"clean={rec['matte']['clean_matte']}",
            flush=True,
        )

    # Build 3-column comparison sheet: Control | Round-1 | Round-2 Refined.
    cell_w, cell_h, pad, hdr = 330, 395, 16, 30
    prior_path = out_dir / "results.json"
    prior = (
        {r["key"]: r for r in json.loads(prior_path.read_text("utf-8"))["records"]}
        if prior_path.is_file()
        else {}
    )
    canvas = Image.new(
        "RGB",
        (pad + 3 * (cell_w + pad), pad + len(results) * (cell_h + hdr + pad)),
        (18, 22, 30),
    )
    draw = ImageDraw.Draw(canvas)
    for row_idx, rec in enumerate(results):
        base_item = by_key[rec["base_key"]]
        y0 = pad + row_idx * (cell_h + hdr + pad)
        draw.text((pad, y0 + 6), f"{rec['ref_id']} — {rec['label']}", fill=(235, 240, 248))
        cols = [
            ("control", out_dir / "images" / f"{base_item.case.case_id}__control.png"),
            (base_item.arm + " (R1)", out_dir / "images" / f"{rec['base_key']}.png"),
            ("refined (R2)", out_dir / rec["image"]),
        ]
        for col_idx, (cname, cpath) in enumerate(cols):
            x0 = pad + col_idx * (cell_w + pad)
            prior_key = f"{base_item.case.case_id}__control" if col_idx == 0 else rec["base_key"]
            if col_idx == 2 or (
                prior_key in by_key
                and _render_record_matches(by_key[prior_key], prior.get(prior_key, {}), out_dir)
            ):
                with Image.open(cpath) as raw:
                    im = raw.convert("RGB")
                    im.thumbnail((cell_w - 10, 320), Image.Resampling.LANCZOS)
                    canvas.paste(im, (x0 + (cell_w - im.width) // 2, y0 + hdr))
            draw.text(
                (x0 + 6, y0 + hdr + 332),
                cname,
                fill=(140, 220, 170) if col_idx == 2 else (200, 210, 225),
            )
            if col_idx == 2:
                extra = (
                    f" | matte={'OK' if rec['matte']['clean_matte'] else 'BAD'}"
                    if "matte" in rec
                    else ""
                )
                draw.text(
                    (x0 + 6, y0 + hdr + 352),
                    f"QC={'PASS' if rec['passed'] else 'FAIL'} tok={rec['qwen_tokens']} ht={rec['head_top']}{extra}",
                    fill=(170, 215, 245),
                )
    (out_dir / "contact_sheets").mkdir(parents=True, exist_ok=True)
    canvas.save(out_dir / "contact_sheets" / "13_round2_refinements.png", format="PNG")
    payload = {"study": "FEAT-043-round2-refinements", "records": results}
    (out_dir / "refinements.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dry_run and not args.render and not args.verify_refinements:
        args.dry_run = True

    out_dir: Path = args.out
    if args.render and args.limit is not None:
        out_dir = out_dir / "smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_study_cases()
    items = prepare_manifest(cases)
    refinements = _prepare_round2_refinements(items) if args.verify_refinements else []
    prompts = [item.prompt for item in items] + [p for _, _, _, p, _ in refinements]
    token_counts, token_status = _try_qwen_token_counts(prompts)
    if token_counts is not None and len(token_counts) != len(prompts):
        raise RuntimeError("Qwen3 tokenizer returned an unexpected number of counts")
    manifest = manifest_payload(items, token_counts, token_status)
    if refinements:
        manifest["refinement_tokens"] = {
            rid: None if token_counts is None else token_counts[len(items) + idx]
            for idx, (rid, _, _, _, _) in enumerate(refinements)
        }

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_audit_failures = sum(v["audit_failures"] for v in manifest["arm_summary"].values())

    print(f"FEAT-043 manifest written to {out_dir / 'manifest.json'}")
    print(f"  manifest_sha256         : {manifest['manifest_sha256']}")
    print(f"  unique_male_identities  : {manifest['unique_male_identities']}")
    print(
        f"  unique_female_identities: {manifest['unique_female_identities']} (regional slice={manifest['female_regional_slice_count']})"
    )
    print(f"  case_counts             : {manifest['case_counts']}")
    print(f"  total_renders           : {manifest['total_renders']}")
    print(f"  token_status            : {token_status}")
    for arm, stats in manifest["arm_summary"].items():
        tok_part = (
            f"tok={stats['min_qwen_tokens']}..{stats['max_qwen_tokens']} "
            f"(mean={stats['mean_qwen_tokens']}, over512={stats['over_512']})"
            if stats["max_qwen_tokens"] is not None
            else "tok=n/a"
        )
        print(
            f"  arm {arm:18s}: n={stats['count']:2d} | words={stats['min_words']:3d}..{stats['max_words']:3d} "
            f"| {tok_part} | audit_failures={stats['audit_failures']}"
        )

    if total_audit_failures > 0:
        print("ERROR: safety/youth/beard/grammar audit failures detected!", file=sys.stderr)
        for row in manifest["items"]:
            if row["audit_issues"]:
                print(f"  {row['key']}: {row['audit_issues']}", file=sys.stderr)
        return 1
    if token_counts is not None and any(not 0 < t < MAX_FAST_TOKENS for t in token_counts):
        print(
            f"ERROR: invalid Qwen3 token counts (expected 1..{MAX_FAST_TOKENS - 1})!",
            file=sys.stderr,
        )
        return 1

    if args.render:
        cache_root = args.cache_root if args.cache_root is not None else _default_cache_root()
        summary = _render_and_audit(
            items,
            out_dir,
            cache_root=cache_root,
            force=args.force,
            limit=args.limit,
            skip_cutouts=args.skip_cutouts,
        )
        print(f"[FEAT-043] GPU study complete. Gallery: {out_dir / 'blind_gallery.html'}")
        for arm, stats in summary["arm_stats"].items():
            head_top = stats["mean_head_top"]
            mean_ht = "n/a" if head_top is None else f"{head_top:.3f}"
            print(
                f"  GPU {arm:18s}: QC {stats['qc_passed']}/{stats['count']} "
                f"({stats['qc_pass_rate']}%) | tok={stats['min_qwen_tokens']}..{stats['max_qwen_tokens']} "
                f"(mean={stats['mean_qwen_tokens']}) | mean_s={stats['mean_render_seconds']}s | "
                f"mean_sc={stats['mean_score']:.3f} | mean_ht={mean_ht}"
            )
        if summary.get("cutout_summary"):
            print(f"  Cutout summary : {summary['cutout_summary']}")
        if summary.get("ranking_summary"):
            print(f"  Ranking summary: {summary['ranking_summary']}")
    if args.verify_refinements:
        cache_root = args.cache_root if args.cache_root is not None else _default_cache_root()
        ref = _run_round2_refinements(items, out_dir, cache_root=cache_root)
        passed = sum(1 for r in ref["records"] if r["passed"])
        print(
            f"[FEAT-043] Round-2 refinements complete: {passed}/{len(ref['records'])} QC PASS. "
            f"Sheet: {out_dir / 'contact_sheets' / '13_round2_refinements.png'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
