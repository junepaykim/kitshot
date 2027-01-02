"""FEAT-042 research spike: controlled Z-Image-Turbo kit, RGB shade, wardrobe and crest A/B study.

Builds a 100% deterministic synthetic manifest (no live saves, Personal data, or FM publication)
and compares Kitshot 1.2.0 Control prompts against four isolated experimental arms on production
`ZImageRenderer` (`Tongyi-MAI/Z-Image-Turbo` NF4 + Qwen3-4B INT8, CFG = 0, 9 steps):

    control            Exact Kitshot 1.2.0 `portrait_prompt("zimage_turbo", ...)` baseline
    k1_jersey_rgb      Match-jersey construction + FEAT-041 RGB fine shades + new SHIRT_STYLES
                       (16, 28, 22) + patterned goalkeeper jersey
    k2_woven_crest     K1 + subtle text-free woven geometric chest-crest patch (evaluation only)
    k3_looks_balance   Higher match-jersey share vs training jackets in `shoot.LOOKS`
                       (10,000-player seasonal simulation + paired visual winter/summer cohort)
    k4_wardrobe_props  Enriched Qwen3 staff/journalist/agent fabric & tailoring + natural
                       posture-integrated props without RealVisXL Chunk-1 hoisting

Usage:
    # Offline manifest generation, safety/trigger checks, shoot.LOOKS simulation & token audit
    uv run --no-sync python scripts/spikes/zimage_kit_study.py --dry-run

    # GPU A/B render + EVA02 QC + blind & reveal HTML galleries + contact sheets (offline)
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scripts/spikes/zimage_kit_study.py --render

All outputs stay under ignored `data/qa/1.3.0/kits/` (or `--out`). Never touches production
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
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

# Allow running directly as a script from the repository root or from Windows Python over UNC.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SRC_ROOT = _REPO_ROOT / "src"
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))

from kitshot.core.hair_catalog import BASE_CUTS, CUT_WEIGHT, DEFAULT_TEXTURES, NATURAL_TEXTURES
from kitshot.core.kit_values import (
    RGB,
    SHIRT_STYLES,
    GameShirt,
    Kit,
    colour_name,
    fine_shade_name,
    game_home_kit,
    game_kits,
    join_and,
)
from kitshot.core.man_prompt import (
    clothes_sentence,
)
from kitshot.core.man_traits import LOOKS as MAN_LOOKS
from kitshot.core.man_traits import ManSheet, sample_man_sheet
from kitshot.core.prompt import Prompt, Wear
from kitshot.core.records import AGENT_ROLES
from kitshot.core.settings_values import MAN, WOMAN
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    LOOKS,
    MEDIA_ROLE,
    SEASON_FACTOR,
    SEASON_LOOKS,
    STYLES,
    Backdrop,
    KitLook,
    ResolvedShot,
    pick_backdrop,
    resolve_shot,
    season_of,
    shoot_for,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import (
    CharacterSheet,
    Option,
    derive_seed,
    pick,
    sample_eyes,
    sample_sheet,
)
from kitshot.core.wardrobe import Outfit, accent_colour, dress

STUDY_CAREER = "feat042-synthetic-kit-study-v1"
DEFAULT_OUT = _REPO_ROOT / "data" / "qa" / "1.3.0" / "kits"
ZIMAGE_REPO = "Tongyi-MAI/Z-Image-Turbo"
MAX_FAST_TOKENS = 512

ARMS = (
    "control",
    "k1_jersey_rgb",
    "k2_woven_crest",
    "k3_looks_balance",
    "k4_wardrobe_props",
)

# Forbidden trigger words and verified 2026-12-25 artifact phrases.
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("football", re.compile(r"\bfootball\w*\b", re.IGNORECASE)),
    ("soccer player", re.compile(r"\bsoccer[\s-]+players?\b", re.IGNORECASE)),
    ("weak receding chin", re.compile(r"\bweak\s+receding\s+chin\b", re.IGNORECASE)),
    ("blotchy skin", re.compile(r"\bblotchy\s+skin\b", re.IGNORECASE)),
    ("acne scars", re.compile(r"\bacne\s+scars\b", re.IGNORECASE)),
    ("overweight", re.compile(r"\boverweight\b", re.IGNORECASE)),
)

# Diagnostic EVA02 tags logged for kit, sleeve, text, crest, tailoring and prop audits.
DIAGNOSTIC_TAGS: tuple[str, ...] = (
    "1boy",
    "1girl",
    "solo",
    "realistic",
    "shirt",
    "short sleeves",
    "long sleeves",
    "sleeveless",
    "tank top",
    "collar",
    "collared shirt",
    "striped",
    "vertical stripes",
    "horizontal stripes",
    "jacket",
    "track jacket",
    "open jacket",
    "suit",
    "formal",
    "necktie",
    "scarf",
    "gloves",
    "holding phone",
    "phone",
    "smartphone",
    "wristwatch",
    "briefcase",
    "holding notebook",
    "holding microphone",
    "lanyard",
    "whistle",
    "english text",
    "text",
    "logo",
    "close-up",
    "upper body",
)

# --- Experimental Arm Prompt Builders (Isolated from Production) -------------------------------


def _a(phrase: str) -> str:
    return f"{'an' if phrase[:1].lower() in 'aeiou' else 'a'} {phrase}"


def _shade_list(kit: Kit, shirt_rgbs: Sequence[RGB] | None) -> list[str]:
    if shirt_rgbs and len(shirt_rgbs) == len(kit.shirt):
        return [
            fine_shade_name(rgb, colour) for rgb, colour in zip(shirt_rgbs, kit.shirt, strict=True)
        ]
    return [fine_shade_name(None, colour) for colour in kit.shirt]


def _trim_shade(kit: Kit, trim_rgb: RGB | None) -> str | None:
    if not kit.trim:
        return None
    return fine_shade_name(trim_rgb, kit.trim)


def _crest_clause() -> str:
    """Restrained, text-free woven chest-crest patch cue (Arm K2 only)."""
    return (
        ", with a small minimalist embroidered geometric shield emblem stitched on the left chest"
        " and an otherwise clean unbranded front"
    )


def k1_shirt_sentence(
    kit: Kit,
    *,
    sleeves: str = "short-sleeved",
    collar_style: str = "ribbed crew neck",
    shirt_rgbs: Sequence[RGB] | None = None,
    trim_rgb: RGB | None = None,
    with_crest: bool = False,
) -> str:
    """Build Qwen3-native match-jersey construction with RGB fine shades and clear geometry."""
    shades = _shade_list(kit, shirt_rgbs)
    trim = _trim_shade(kit, trim_rgb)
    garment = "goalkeeper match jersey" if kit.goalkeeper else "athletic match jersey"
    fabric = "in breathable textured technical knit fabric"
    cuff = "sleeve cuffs"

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
                f"{_a(f'{sleeves} {shades[0]} {garment}')} {fabric} with contrasting "
                f"{shades[1]} raglan sleeves and finished {shades[1]} {cuff}"
            )
        case "two-tone":
            base = (
                f"{_a(f'{sleeves} {garment}')} {fabric} split cleanly into "
                f"{shades[0]} and {shades[1]} two-tone halves across the torso"
            )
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

    if trim:
        neckline = f", featuring a {collar_style} and {cuff} trimmed in {trim}"
    else:
        neckline = f", featuring a neat {collar_style} and finished {cuff}"
    crest = _crest_clause() if with_crest else ""
    return f"{base}{neckline}{crest}"


def k1_jacket_sentence(
    kit: Kit,
    *,
    shirt_rgbs: Sequence[RGB] | None = None,
    trim_rgb: RGB | None = None,
    open_front: bool = False,
    high_collar: bool = False,
    with_crest: bool = False,
) -> str:
    shades = _shade_list(kit, shirt_rgbs)
    trim = _trim_shade(kit, trim_rgb)
    opener = "an unzipped" if open_front else "a zipped-up"
    if kit.pattern == "sleeves":
        body = (
            f"{opener} {shades[0]} matte technical warm-up track jacket with contrasting "
            f"{shades[1]} sleeves"
        )
    else:
        body = f"{opener} {join_and(shades)} matte technical warm-up track jacket"
    collar = "fastened up to a high funnel collar" if high_collar else "with a neat stand collar"
    if trim:
        collar += f" and subtle {trim} piping"
    crest = _crest_clause() if with_crest and not open_front else ""
    return f"{body} {collar}{crest}"


def k1_clothes_sentence(
    wear: Kit | KitLook,
    shot: ResolvedShot,
    *,
    shirt_rgbs: Sequence[RGB] | None = None,
    trim_rgb: RGB | None = None,
    with_crest: bool = False,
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
            garment = k1_shirt_sentence(
                kit,
                sleeves="short-sleeved",
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
        case "long sleeves":
            garment = k1_shirt_sentence(
                kit,
                sleeves="long-sleeved",
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
        case "layered sleeves":
            inner_shirt = k1_shirt_sentence(
                kit,
                sleeves="short-sleeved",
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
            garment = f"{inner_shirt} worn over a fitted long-sleeved athletic compression layer"
        case "collared shirt":
            sleeves = "long-sleeved" if kit.goalkeeper else "short-sleeved"
            garment = k1_shirt_sentence(
                kit,
                sleeves=sleeves,
                collar_style="folded knit polo collar",
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
        case "track jacket":
            garment = k1_jacket_sentence(
                kit,
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
        case "open jacket":
            jacket = k1_jacket_sentence(
                kit,
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                open_front=True,
                with_crest=False,
            )
            inner = k1_shirt_sentence(
                kit,
                sleeves="long-sleeved" if kit.goalkeeper else "short-sleeved",
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                with_crest=with_crest,
            )
            garment = f"{jacket} worn open over {inner}"
        case "high collar":
            garment = k1_jacket_sentence(
                kit,
                shirt_rgbs=shirt_rgbs,
                trim_rgb=trim_rgb,
                high_collar=True,
                with_crest=with_crest,
            )
        case _:
            raise ValueError(f"Unknown look {look_name!r}")

    legacy_words = wear.words(crop=shot.crop, gesture=shot.gesture).split(", ")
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


# --- Arm K4: Enriched Staff, Journalist & Agent Tailoring + Natural Prop Integration ----------

K4_OUTFIT_SENTENCES: dict[str, str] = {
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


def k4_outfit_sentence(
    outfit: Outfit,
    shot: ResolvedShot,
    *,
    woman: bool = False,
    club_rgb: RGB | None = None,
    accent_rgb: RGB | None = None,
) -> str:
    """Enriched Qwen3 staff/journalist/agent fabric and tailoring sentence."""
    poss = "her" if woman else "his"
    home = outfit.home
    colours: dict[str, str] = {}
    if home is not None:
        club_key = home.shirt[0]
        accent_key = accent_colour(home)
        colours = {
            "club": fine_shade_name(club_rgb, club_key),
            "accent": fine_shade_name(accent_rgb, accent_key),
        }
    template = K4_OUTFIT_SENTENCES[outfit.look]
    text = template.format(tone=outfit.tone or "", **colours)

    worn: list[str] = []
    if outfit.press_pass:
        worn.append(_K4_WORN_PROPS["lanyard"].format(poss=poss))
    if (
        outfit.role not in AGENT_ROLES
        and outfit.prop in _K4_WORN_PROPS
        and outfit.prop_visible(shot.crop)
    ):
        worn.append(_K4_WORN_PROPS[outfit.prop].format(poss=poss))
    return f"{text}, with {join_and(worn)}" if worn else text


def k4_integrated_prop_sentence(prop: str, *, woman: bool = False, agent: bool = False) -> str:
    """Posture-integrated natural prop description (replaces RealVisXL Chunk-1 hoisting)."""
    subj = "She" if woman else "He"
    poss = "her" if woman else "his"
    match prop:
        case "smartphone":
            return (
                f"In a relaxed upright posture, {subj.lower()} holds a sleek dark smartphone "
                "naturally in one hand near waist-to-chest height."
            )
        case "portfolio":
            return (
                f"Standing comfortably upright, {subj.lower()} holds a slim dark leather document "
                f"portfolio tucked naturally under one arm against {poss} side."
            )
        case "wristwatch":
            return (
                f"{poss.capitalize()} arms rest loosely folded across the lower chest, the "
                "tailored sleeve cuff naturally revealing a refined metallic wristwatch."
            )
        case "notebook":
            return (
                f"In a poised upright press stance, {subj.lower()} holds an open reporter's "
                "spiral notebook in one hand and a pen in the other."
            )
        case "microphone":
            return (
                f"In a composed broadcast stance, {subj.lower()} holds a matte-black handheld "
                "interview microphone naturally at upper-chest height."
            )
        case _:
            return ""


# --- Arm K3: `shoot.LOOKS` Seasonal Distribution Simulation -----------------------------------

K3_PROFILES: dict[str, dict[str, Any]] = {
    "control_120": {
        "label": "Control (Kitshot 1.2.0)",
        "outfield": {name: look.outfield for name, look in LOOKS.items()},
        "keeper": {name: look.keeper for name, look in LOOKS.items()},
        "jacket_style_weight": STYLES["jacket"].weight,
        "winter_boost": set(SEASON_LOOKS["winter"]),
    },
    "k3a_moderate_match": {
        "label": "K3-A (Moderate Match-First, ~85% match / ~15% open-leaning jacket)",
        "outfield": {
            "short sleeves": 8,
            "long sleeves": 3,
            "layered sleeves": 2,
            "collared shirt": 2,
            "track jacket": 1,
            "open jacket": 1,
            "high collar": 1,
        },
        "keeper": {
            "short sleeves": 2,
            "long sleeves": 8,
            "layered sleeves": 1,
            "collared shirt": 2,
            "track jacket": 1,
            "open jacket": 1,
            "high collar": 0,
        },
        "jacket_style_weight": 1,
        "winter_boost": {"long sleeves", "layered sleeves", "open jacket"},
    },
    "k3b_strong_match": {
        "label": "K3-B (Strong Match-First, ~90% match / ~10% jacket)",
        "outfield": {
            "short sleeves": 10,
            "long sleeves": 4,
            "layered sleeves": 2,
            "collared shirt": 2,
            "track jacket": 1,
            "open jacket": 1,
            "high collar": 0,
        },
        "keeper": {
            "short sleeves": 2,
            "long sleeves": 10,
            "layered sleeves": 1,
            "collared shirt": 2,
            "track jacket": 0,
            "open jacket": 1,
            "high collar": 0,
        },
        "jacket_style_weight": 1,
        "winter_boost": {"long sleeves", "layered sleeves"},
    },
}


def simulate_shoot_looks(n_players: int = 10_000) -> dict[str, Any]:
    """Deterministically simulate shoot.LOOKS match-shirt vs jacket shares across seasons."""
    seasons = {
        "winter": date(2027, 1, 15),
        "spring_autumn": date(2027, 4, 15),
        "summer": date(2027, 7, 15),
    }
    report: dict[str, Any] = {"n_players": n_players, "profiles": {}}
    for profile_key, cfg in K3_PROFILES.items():
        style_options = {
            name: Option("", cfg["jacket_style_weight"] if name == "jacket" else style.weight)
            for name, style in STYLES.items()
        }
        profile_out: dict[str, Any] = {"label": cfg["label"], "outfield": {}, "keeper": {}}
        for role_key, is_gk in (("outfield", False), ("keeper", True)):
            base_weights = cfg["keeper"] if is_gk else cfg["outfield"]
            for season_name, gdate in seasons.items():
                season = season_of(gdate)
                seasonal = (
                    cfg["winter_boost"] if season == "winter" else SEASON_LOOKS.get(season, set())
                )
                counts: Counter[str] = Counter()
                for idx in range(n_players):
                    base_seed = derive_seed("k3 sim", role_key, idx)
                    fav = pick(style_options, "style", base_seed)
                    favoured = STYLES[fav].looks
                    weights: dict[str, Option] = {}
                    for look_name, w in base_weights.items():
                        eff = w
                        if look_name in favoured:
                            eff *= 3
                        if look_name in seasonal:
                            eff *= SEASON_FACTOR
                        if eff > 0:
                            weights[look_name] = Option("", eff)
                    chosen = pick(weights, "shoot", base_seed, 1, "look")
                    counts[chosen] += 1
                match_count = sum(counts[k] for k in counts if not LOOKS[k].jacket)
                open_jacket = counts["open jacket"]
                zipped_jacket = counts["track jacket"] + counts["high collar"]
                profile_out[role_key][season_name] = {
                    "match_shirt_pct": round(100.0 * match_count / n_players, 2),
                    "open_jacket_pct": round(100.0 * open_jacket / n_players, 2),
                    "zipped_jacket_pct": round(100.0 * zipped_jacket / n_players, 2),
                    "pattern_visible_pct": round(
                        100.0 * (match_count + open_jacket) / n_players, 2
                    ),
                    "breakdown": {k: round(100.0 * counts[k] / n_players, 2) for k in LOOKS},
                }
        report["profiles"][profile_key] = profile_out
    return report


# --- Synthetic Benchmark Manifest Definition ---------------------------------------------------


@dataclass(frozen=True)
class StudyCase:
    case_id: str
    category: str  # "male_kit" | "k3_looks" | "male_wardrobe" | "female_sanity"
    label: str
    gender: str
    age: int
    nation: int
    unique_id: int
    framing: str
    aspect: str  # "1:1" | "3:4"
    face_realism: str
    arms: tuple[str, ...]
    # Player/GK kit fields
    control_kit: Kit | None = None
    k1_kit: Kit | None = None
    shirt_rgbs: tuple[RGB, ...] | None = None
    trim_rgb: RGB | None = None
    control_look: str = "short sleeves"
    k3_look: str | None = None
    k3_season: str | None = None
    # Staff/media/agent wardrobe fields
    outfit_role: str | None = None
    outfit_look: str | None = None
    outfit_prop: str = "none"
    outfit_tone: str | None = None
    outfit_press_pass: bool = False
    outfit_home: Kit | None = None
    club_rgb: RGB | None = None
    accent_rgb: RGB | None = None
    notes: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return (1024, 1024) if self.aspect == "1:1" else (896, 1152)


def _game_kit_pair(
    style: int, slot1: RGB, slot2: RGB, slot3: RGB, *, goalkeeper: bool = False
) -> tuple[Kit, Kit, tuple[RGB, ...], RGB | None]:
    """Return (control_120_kit, feat041_kit, k1_shirt_rgbs, k1_trim_rgb) for a synthetic GameShirt."""
    gs = GameShirt(style=style, colours=(slot1, slot2, slot3))
    # 1.2.0 treated styles 16, 28 and 22 as unknown (body + slot 1).
    # Feeding the new style through both paths changes even the K13 backdrop.
    k1_kit = game_home_kit(gs)
    _, slots = SHIRT_STYLES[style]
    rgbs = (slot2, *(gs.colours[slot - 1] for slot in slots))
    if tuple(map(colour_name, rgbs)) != k1_kit.shirt:
        raise ValueError(f"Unexpected study colour slots for style {style}")
    if goalkeeper:
        control = game_kits(
            GameShirt(1, ((255, 255, 255), (200, 16, 46), (255, 255, 255))), gs
        ).goalkeeper
        trim = colour_name(slot3) if colour_name(slot3) not in k1_kit.shirt else None
        k1_kit = dataclasses.replace(k1_kit, goalkeeper=True, trim=trim, gloves="black")
        return control, k1_kit, rgbs, (slot3 if trim else None)

    control = game_home_kit(GameShirt(0, gs.colours))
    return control, k1_kit, rgbs, None


def build_study_cases() -> list[StudyCase]:
    """Build the complete deterministic synthetic manifest for FEAT-042."""
    cases: list[StudyCase] = []

    # ---- 1. Male Club Kits (15 cases, >= 12 required) ----
    # Covers every pattern family, RGB fine shades, 3 newly mapped FEAT-041 styles,
    # patterned goalkeeper kit, face & varied framings, and 1:1 & 3:4 aspects.
    k11_ctrl, k11_k1, k11_rgbs, k11_trim = _game_kit_pair(
        16, (217, 30, 42), (245, 245, 245), (24, 40, 72)
    )
    k12_ctrl, k12_k1, k12_rgbs, k12_trim = _game_kit_pair(
        28, (245, 245, 245), (214, 31, 44), (24, 24, 24)
    )
    k13_ctrl, k13_k1, k13_rgbs, k13_trim = _game_kit_pair(
        22, (184, 24, 44), (24, 24, 24), (226, 158, 28)
    )
    k14_ctrl, k14_k1, k14_rgbs, k14_trim = _game_kit_pair(
        29, (242, 210, 27), (14, 124, 123), (20, 24, 28), goalkeeper=True
    )

    male_kits: list[StudyCase] = [
        StudyCase(
            case_id="K01_stripes_crimson_white",
            category="male_kit",
            label="Vertical stripes (Crimson + Bright White, Jet Black trim)",
            gender=MAN,
            age=24,
            nation=765,  # England
            unique_id=942001,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("red", "white"), "stripes", trim="black", shorts="black"),
            k1_kit=Kit(("red", "white"), "stripes", trim="black", shorts="black"),
            shirt_rgbs=((200, 16, 46), (245, 245, 245)),
            trim_rgb=(24, 24, 24),
            control_look="short sleeves",
            notes="Classic vertical stripes, varied 1:1, realistic mode.",
        ),
        StudyCase(
            case_id="K02_hoops_emerald_white",
            category="male_kit",
            label="Horizontal hoops (Emerald Green + Bright White)",
            gender=MAN,
            age=26,
            nation=790,  # Scotland
            unique_id=942002,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("green", "white"), "hoops", trim="green", shorts="white"),
            k1_kit=Kit(("green", "white"), "hoops", trim="green", shorts="white"),
            shirt_rgbs=((11, 132, 87), (247, 247, 247)),
            trim_rgb=(11, 132, 87),
            control_look="short sleeves",
            notes="Horizontal hoops, varied 3:4, checks zero rugby-collar drift.",
        ),
        StudyCase(
            case_id="K03_pinstripes_royal_white",
            category="male_kit",
            label="Pinstripes (Royal Blue + Bright White)",
            gender=MAN,
            age=23,
            nation=769,  # France
            unique_id=942003,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("blue", "white"), "pinstripes", trim="white"),
            k1_kit=Kit(("blue", "white"), "pinstripes", trim="white"),
            shirt_rgbs=((24, 72, 168), (244, 244, 244)),
            trim_rgb=(244, 244, 244),
            control_look="short sleeves",
            notes="BUG-042 noted low-contrast pinstripes; tests crisper Qwen3 pinstripe cues.",
        ),
        StudyCase(
            case_id="K04_sleeves_crimson_white",
            category="male_kit",
            label="Contrasting raglan sleeves (Crimson body + Bright White sleeves, Navy trim)",
            gender=MAN,
            age=25,
            nation=796,  # Spain
            unique_id=942004,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("red", "white"), "sleeves", trim="navy", shorts="white"),
            k1_kit=Kit(("red", "white"), "sleeves", trim="navy", shorts="white"),
            shirt_rgbs=((185, 28, 46), (247, 247, 247)),
            trim_rgb=(26, 42, 82),
            control_look="short sleeves",
            notes="Contrasting sleeves + navy trim.",
        ),
        StudyCase(
            case_id="K05_centre_stripe_navy_sky",
            category="male_kit",
            label="Centre stripe + layered sleeves (Midnight Navy + Sky Blue)",
            gender=MAN,
            age=21,
            nation=776,  # Italy
            unique_id=942005,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("navy", "sky"), "centre-stripe", trim="sky"),
            k1_kit=Kit(("navy", "sky"), "centre-stripe", trim="sky"),
            shirt_rgbs=((24, 40, 72), (107, 194, 232)),
            trim_rgb=(107, 194, 232),
            control_look="layered sleeves",
            notes="Tests centre-stripe + layered compression sleeve construction.",
        ),
        StudyCase(
            case_id="K06_sash_ivory_claret",
            category="male_kit",
            label="Diagonal sash (Ivory White + Claret Burgundy & Midnight Navy)",
            gender=MAN,
            age=27,
            nation=1649,  # Argentina
            unique_id=942006,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("white", "claret", "navy"), "sash", trim="claret"),
            k1_kit=Kit(("white", "claret", "navy"), "sash", trim="claret"),
            shirt_rgbs=((247, 243, 227), (107, 29, 54), (27, 43, 75)),
            trim_rgb=(107, 29, 54),
            control_look="short sleeves",
            notes="3-colour diagonal sash; also tests K2 crest overlap with sash.",
        ),
        StudyCase(
            case_id="K07_band_navy_amber",
            category="male_kit",
            label="Chest band (Midnight Navy + Amber Gold & Bright White)",
            gender=MAN,
            age=28,
            nation=1651,  # Brazil
            unique_id=942007,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("navy", "amber", "white"), "band", trim="amber"),
            k1_kit=Kit(("navy", "amber", "white"), "band", trim="amber"),
            shirt_rgbs=((24, 40, 72), (230, 159, 28), (245, 245, 245)),
            trim_rgb=(230, 159, 28),
            control_look="short sleeves",
            notes="Control turns amber into coarse 'orange'; K1 uses 'amber gold'.",
        ),
        StudyCase(
            case_id="K08_chevron_claret_sky",
            category="male_kit",
            label="Chest chevron on face crop (Claret Burgundy + Sky Blue)",
            gender=MAN,
            age=22,
            nation=771,  # Germany
            unique_id=942008,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("claret", "sky"), "chevron", trim="sky"),
            k1_kit=Kit(("claret", "sky"), "chevron", trim="sky"),
            shirt_rgbs=((99, 33, 66), (112, 188, 230)),
            trim_rgb=(112, 188, 230),
            control_look="short sleeves",
            notes="Face crop headshot; tests claret/sky RGB shades and neckline visibility.",
        ),
        StudyCase(
            case_id="K09_plain_trim_amber_navy",
            category="male_kit",
            label="Plain + collared shirt (Amber Gold + Midnight Navy trim)",
            gender=MAN,
            age=29,
            nation=34,  # Nigeria
            unique_id=942009,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("amber",), "plain", trim="navy"),
            k1_kit=Kit(("amber",), "plain", trim="navy"),
            shirt_rgbs=((229, 160, 29),),
            trim_rgb=(27, 42, 74),
            control_look="collared shirt",
            notes="Control emits 'orange'; K1 emits 'amber gold' with folded knit polo collar.",
        ),
        StudyCase(
            case_id="K10_plain_trim_forest_cream",
            category="male_kit",
            label="Plain + trim on face crop (Forest Green + Cream trim)",
            gender=MAN,
            age=19,
            nation=116,  # Japan
            unique_id=942010,
            framing="face",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("green",), "plain", trim="white"),
            k1_kit=Kit(("green",), "plain", trim="white"),
            shirt_rgbs=((20, 90, 50),),
            trim_rgb=(243, 232, 200),
            control_look="long sleeves",
            notes="Face crop 3:4; tests deep forest green + cream vs coarse green + white.",
        ),
        StudyCase(
            case_id="K11_feat041_style16_centre",
            category="male_kit",
            label="FEAT-041 style 16 (wide central panel -> centre-stripe, White + Crimson)",
            gender=MAN,
            age=25,
            nation=784,  # Netherlands
            unique_id=942011,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=k11_ctrl,
            k1_kit=k11_k1,
            shirt_rgbs=k11_rgbs,
            trim_rgb=k11_trim,
            control_look="short sleeves",
            notes="Control resolves style 16 as layout-free 'mixed'; K1 resolves centre-stripe.",
        ),
        StudyCase(
            case_id="K12_feat041_style28_twotone",
            category="male_kit",
            label="FEAT-041 style 28 (halves -> two-tone, Crimson + Bright White)",
            gender=MAN,
            age=24,
            nation=798,  # Sweden
            unique_id=942012,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=k12_ctrl,
            k1_kit=k12_k1,
            shirt_rgbs=k12_rgbs,
            trim_rgb=k12_trim,
            control_look="short sleeves",
            notes="Control resolves style 28 as 'mixed'; K1 resolves clean two-tone halves.",
        ),
        StudyCase(
            case_id="K13_feat041_style22_3col_stripes",
            category="male_kit",
            label="FEAT-041 style 22 (3-colour stripes: Jet Black, Crimson & Amber Gold)",
            gender=MAN,
            age=23,
            nation=135,  # South Korea
            unique_id=942013,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=k13_ctrl,
            k1_kit=k13_k1,
            shirt_rgbs=k13_rgbs,
            trim_rgb=k13_trim,
            control_look="short sleeves",
            notes="Control resolves style 22 as 2-colour 'mixed'; K1 unlocks 3-colour stripes.",
        ),
        StudyCase(
            case_id="K14_gk_patterned_teal_yellow",
            category="male_kit",
            label="Patterned Goalkeeper (FEAT-041 style 29 chevron: Teal + Bright Yellow + Black trim)",
            gender=MAN,
            age=30,
            nation=1653,  # Colombia
            unique_id=942014,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=k14_ctrl,
            k1_kit=k14_k1,
            shirt_rgbs=k14_rgbs,
            trim_rgb=k14_trim,
            control_look="long sleeves",
            notes="Control discards GK pattern/trim; K1 keeps teal chevron.",
        ),
        StudyCase(
            case_id="K15_checks_crimson_white_face",
            category="male_kit",
            label="Checkerboard on face crop (Crimson + Bright White, Midnight Navy trim)",
            gender=MAN,
            age=26,
            nation=763,  # Croatia / European
            unique_id=942015,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("red", "white"), "checks", trim="navy"),
            k1_kit=Kit(("red", "white"), "checks", trim="navy"),
            shirt_rgbs=((200, 16, 46), (245, 245, 245)),
            trim_rgb=(24, 40, 72),
            control_look="short sleeves",
            notes="Checkerboard pattern + face crop + crest crop edge test.",
        ),
    ]
    cases.extend(male_kits)

    # ---- 2. Arm K3: `shoot.LOOKS` Match-Shirt vs Jacket Balance (8 paired winter/summer cases) ----
    # Pairs current jacket/high-collar looks against match-jersey or open-jacket alternatives
    # on iconic patterned clubs across face & varied crops and 1:1 & 3:4 aspects.
    k3_cases: list[StudyCase] = [
        StudyCase(
            case_id="L01_winter_stripes_track_vs_long",
            category="k3_looks",
            label="Winter shoot (varied 1:1): Zipped Track Jacket -> Long-Sleeved Striped Match Jersey",
            gender=MAN,
            age=24,
            nation=765,
            unique_id=942101,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("red", "white"), "stripes", trim="black"),
            k1_kit=Kit(("red", "white"), "stripes", trim="black"),
            shirt_rgbs=((200, 16, 46), (245, 245, 245)),
            trim_rgb=(24, 24, 24),
            control_look="track jacket",
            k3_look="long sleeves",
            k3_season="winter",
            notes="Compares pattern loss in winter zipped jacket vs long-sleeved match jersey.",
        ),
        StudyCase(
            case_id="L02_winter_hoops_highcollar_vs_layered",
            category="k3_looks",
            label="Winter shoot (face 1:1): High-Collar Jacket -> Layered-Sleeve Hooped Match Jersey",
            gender=MAN,
            age=25,
            nation=790,
            unique_id=942102,
            framing="face",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("green", "white"), "hoops", trim="green"),
            k1_kit=Kit(("green", "white"), "hoops", trim="green"),
            shirt_rgbs=((11, 132, 87), (247, 247, 247)),
            trim_rgb=(11, 132, 87),
            control_look="high collar",
            k3_look="layered sleeves",
            k3_season="winter",
            notes="Face crop in winter: high collar hides hoops completely vs layered match jersey.",
        ),
        StudyCase(
            case_id="L03_winter_sash_track_vs_open",
            category="k3_looks",
            label="Winter shoot (varied 3:4): Zipped Track Jacket -> Open Jacket over Sashed Jersey",
            gender=MAN,
            age=23,
            nation=1649,
            unique_id=942103,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("white", "claret"), "sash", trim="claret"),
            k1_kit=Kit(("white", "claret"), "sash", trim="claret"),
            shirt_rgbs=((247, 243, 227), (107, 29, 54)),
            trim_rgb=(107, 29, 54),
            control_look="track jacket",
            k3_look="open jacket",
            k3_season="winter",
            notes="Tests K3-A compromise: keeping winter jacket variety while revealing the sash.",
        ),
        StudyCase(
            case_id="L04_winter_sleeves_open_vs_long",
            category="k3_looks",
            label="Winter shoot (varied 1:1): Open Jacket (1.2.0) -> Long-Sleeved Raglan Match Jersey",
            gender=MAN,
            age=27,
            nation=796,
            unique_id=942104,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("claret", "sky"), "sleeves", trim="sky"),
            k1_kit=Kit(("claret", "sky"), "sleeves", trim="sky"),
            shirt_rgbs=((99, 33, 66), (112, 188, 230)),
            trim_rgb=(112, 188, 230),
            control_look="open jacket",
            k3_look="long sleeves",
            k3_season="winter",
            notes="Compares open jacket over contrasting-sleeves shirt vs direct match jersey.",
        ),
        StudyCase(
            case_id="L05_spring_pinstripes_highcollar_vs_collared",
            category="k3_looks",
            label="Spring shoot (varied 3:4): High-Collar Jacket -> Collared Pinstripe Match Jersey",
            gender=MAN,
            age=22,
            nation=769,
            unique_id=942105,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("navy", "white"), "pinstripes", trim="white"),
            k1_kit=Kit(("navy", "white"), "pinstripes", trim="white"),
            shirt_rgbs=((24, 40, 72), (245, 245, 245)),
            trim_rgb=(245, 245, 245),
            control_look="high collar",
            k3_look="collared shirt",
            k3_season="spring",
            notes="Compares zipped funnel neck vs collared pinstripe match jersey.",
        ),
        StudyCase(
            case_id="L06_summer_band_track_vs_short",
            category="k3_looks",
            label="Summer shoot (varied 1:1): Track Jacket (jacket fav) -> Short-Sleeved Band Jersey",
            gender=MAN,
            age=26,
            nation=1651,
            unique_id=942106,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("navy", "amber"), "band", trim="amber"),
            k1_kit=Kit(("navy", "amber"), "band", trim="amber"),
            shirt_rgbs=((24, 40, 72), (230, 159, 28)),
            trim_rgb=(230, 159, 28),
            control_look="track jacket",
            k3_look="short sleeves",
            k3_season="summer",
            notes="Summer jacket favourite vs short-sleeved chest-band jersey.",
        ),
        StudyCase(
            case_id="L07_summer_chevron_open_vs_short",
            category="k3_looks",
            label="Summer shoot (face 3:4): Open Jacket (1.2.0) -> Short-Sleeved Chevron Match Jersey",
            gender=MAN,
            age=21,
            nation=771,
            unique_id=942107,
            framing="face",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "k3_looks_balance"),
            control_kit=Kit(("blue", "white"), "chevron", trim="white"),
            k1_kit=Kit(("blue", "white"), "chevron", trim="white"),
            shirt_rgbs=((24, 72, 168), (245, 245, 245)),
            trim_rgb=(245, 245, 245),
            control_look="open jacket",
            k3_look="short sleeves",
            k3_season="summer",
            notes="Face crop 3:4 comparing open jacket clutter vs clean chevron jersey.",
        ),
        StudyCase(
            case_id="L08_winter_gk_track_vs_long",
            category="k3_looks",
            label="Winter GK shoot (varied 1:1): Zipped GK Track Jacket -> Patterned GK Match Jersey",
            gender=MAN,
            age=31,
            nation=776,
            unique_id=942108,
            framing="varied",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k3_looks_balance"),
            control_kit=k14_ctrl,
            k1_kit=k14_k1,
            shirt_rgbs=k14_rgbs,
            trim_rgb=k14_trim,
            control_look="track jacket",
            k3_look="long sleeves",
            k3_season="winter",
            notes="Goalkeeper in winter track jacket vs long-sleeved patterned GK jersey + gloves.",
        ),
    ]
    cases.extend(k3_cases)

    # ---- 3. Male Staff, Journalist & Agent Outfits (7 cases, >= 6 required) ----
    claret_home = Kit(("claret", "sky"), "sleeves", trim="sky")
    royal_home = Kit(("blue", "white"), "stripes", trim="navy")
    emerald_home = Kit(("green", "white"), "hoops", trim="green")

    wardrobe_cases: list[StudyCase] = [
        StudyCase(
            case_id="W01_manager_suit_tie",
            category="male_wardrobe",
            label="Manager: Navy Worsted Suit + Claret Silk Tie (varied 1:1)",
            gender=MAN,
            age=52,
            nation=765,
            unique_id=942201,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="manager",
            outfit_look="suit and tie",
            outfit_prop="none",
            outfit_tone="navy blue",
            outfit_home=claret_home,
            club_rgb=(99, 33, 66),
            accent_rgb=(99, 33, 66),
            notes="Tests worsted wool tailoring + claret burgundy silk tie vs coarse dark red.",
        ),
        StudyCase(
            case_id="W02_coach_polo_jacket_whistle",
            category="male_wardrobe",
            label="Coach: Open Technical Jacket + Royal Blue Piqué Polo + Whistle (varied 3:4)",
            gender=MAN,
            age=41,
            nation=796,
            unique_id=942202,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="coach",
            outfit_look="polo and jacket",
            outfit_prop="whistle",
            outfit_tone="navy blue",
            outfit_home=royal_home,
            club_rgb=(24, 72, 168),
            accent_rgb=(24, 72, 168),
            notes="Tests athletic coach knit/jacket texture + natural whistle cord.",
        ),
        StudyCase(
            case_id="W03_director_overcoat_scarf",
            category="male_wardrobe",
            label="Director: Charcoal Wool Overcoat + Emerald Scarf (face 1:1)",
            gender=MAN,
            age=58,
            nation=776,
            unique_id=942203,
            framing="face",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="director",
            outfit_look="overcoat and suit",
            outfit_prop="none",
            outfit_tone="grey",
            outfit_home=emerald_home,
            club_rgb=(11, 132, 87),
            accent_rgb=(11, 132, 87),
            notes="Tests face-crop tailoring texture (wool overcoat, emerald woven scarf).",
        ),
        StudyCase(
            case_id="W04_journalist_blazer_notebook",
            category="male_wardrobe",
            label="Journalist: Wool-Blend Blazer + Press Pass + Notebook & Pen (varied 3:4)",
            gender=MAN,
            age=37,
            nation=771,
            unique_id=942204,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="journalist",
            outfit_look="open-collar blazer",
            outfit_prop="notebook",
            outfit_tone="navy blue",
            outfit_press_pass=True,
            outfit_home=royal_home,
            notes="Tests journalist press-room tailoring, laminated lanyard, and active notebook.",
        ),
        StudyCase(
            case_id="W05_agent_doublebreasted_smartphone",
            category="male_wardrobe",
            label="Agent (Group A): Double-Breasted Suit + Smartphone (no Chunk-1 hoist, varied 1:1)",
            gender=MAN,
            age=44,
            nation=769,
            unique_id=942205,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="agent",
            outfit_look="double-breasted suit",
            outfit_prop="smartphone",
            outfit_tone="charcoal",
            notes="Removes Chunk-1 hoisting ('holds a smartphone at chest height'); integrates naturally.",
        ),
        StudyCase(
            case_id="W06_agent_suede_portfolio",
            category="male_wardrobe",
            label="Intermediary (Group B): Brushed Suede Jacket + Leather Portfolio (varied 3:4)",
            gender=MAN,
            age=34,
            nation=784,
            unique_id=942206,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="intermediary",
            outfit_look="luxury suede jacket",
            outfit_prop="portfolio",
            outfit_tone="dark brown",
            notes="Tests suede/cashmere texture + portfolio tucked naturally under arm vs chest hoist.",
        ),
        StudyCase(
            case_id="W07_agent_pinstripe_wristwatch",
            category="male_wardrobe",
            label="Agent (Group A): Chalk-Pinstripe Suit + Wristwatch (varied 1:1)",
            gender=MAN,
            age=47,
            nation=1649,
            unique_id=942207,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="agent",
            outfit_look="pinstripe suit",
            outfit_prop="wristwatch",
            outfit_tone="navy blue",
            notes="Replaces stiff 'wristwatch is clearly visible at chest height' with cuff-revealed watch.",
        ),
    ]
    cases.extend(wardrobe_cases)

    # ---- 4. Minimal Female Sanity Slice (5 cases, within 4-6 requirement) ----
    f03_ctrl, f03_k1, f03_rgbs, f03_trim = _game_kit_pair(
        29, (242, 210, 27), (11, 132, 87), (20, 24, 28), goalkeeper=True
    )
    female_cases: list[StudyCase] = [
        StudyCase(
            case_id="F01_woman_stripes_crimson",
            category="female_sanity",
            label="Female Athlete: Crimson & Bright White Vertical Stripes (varied 1:1)",
            gender=WOMAN,
            age=24,
            nation=765,
            unique_id=942301,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("red", "white"), "stripes", trim="black"),
            k1_kit=Kit(("red", "white"), "stripes", trim="black"),
            shirt_rgbs=((200, 16, 46), (245, 245, 245)),
            trim_rgb=(24, 24, 24),
            control_look="short sleeves",
            notes="Minimal female kit compliance sanity check (Hard Rule 3 + zero sleeveless drift).",
        ),
        StudyCase(
            case_id="F02_woman_claret_sky_sleeves",
            category="female_sanity",
            label="Female Athlete: Claret Burgundy + Sky Blue Raglan Sleeves (face 1:1)",
            gender=WOMAN,
            age=22,
            nation=796,
            unique_id=942302,
            framing="face",
            aspect="1:1",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb", "k2_woven_crest"),
            control_kit=Kit(("claret", "sky"), "sleeves", trim="sky"),
            k1_kit=Kit(("claret", "sky"), "sleeves", trim="sky"),
            shirt_rgbs=((99, 33, 66), (112, 188, 230)),
            trim_rgb=(112, 188, 230),
            control_look="short sleeves",
            notes="Female face-crop jersey neckline + claret/sky RGB shades + crest check.",
        ),
        StudyCase(
            case_id="F03_woman_gk_patterned",
            category="female_sanity",
            label="Female Goalkeeper: Patterned Emerald Green + Bright Yellow Chevron (varied 3:4)",
            gender=WOMAN,
            age=27,
            nation=771,
            unique_id=942303,
            framing="varied",
            aspect="3:4",
            face_realism="standard",
            arms=("control", "k1_jersey_rgb"),
            control_kit=f03_ctrl,
            k1_kit=f03_k1,
            shirt_rgbs=f03_rgbs,
            trim_rgb=f03_trim,
            control_look="long sleeves",
            notes="Female GK jersey pattern + gloves + Hard Rule 3 sanity check.",
        ),
        StudyCase(
            case_id="F04_woman_journalist_mic",
            category="female_sanity",
            label="Female Journalist: Gabardine Trench Coat + Press Pass + Microphone (varied 3:4)",
            gender=WOMAN,
            age=33,
            nation=769,
            unique_id=942304,
            framing="varied",
            aspect="3:4",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="journalist",
            outfit_look="press trench coat",
            outfit_prop="microphone",
            outfit_tone="black",
            outfit_press_pass=True,
            outfit_home=royal_home,
            notes="Female journalist tailoring + press pass + natural broadcast microphone stance.",
        ),
        StudyCase(
            case_id="F05_woman_agent_portfolio",
            category="female_sanity",
            label="Female Agent: Monochrome Turtleneck Suit + Leather Portfolio (varied 1:1)",
            gender=WOMAN,
            age=38,
            nation=776,
            unique_id=942305,
            framing="varied",
            aspect="1:1",
            face_realism="realistic",
            arms=("control", "k4_wardrobe_props"),
            outfit_role="agent",
            outfit_look="monochrome turtleneck suit",
            outfit_prop="portfolio",
            outfit_tone="black",
            notes="Female agent tailoring + non-hoisted portfolio posture integration.",
        ),
    ]
    cases.extend(female_cases)
    return cases


# --- Prompt Synthesis & Isolation Verification -------------------------------------------------


@dataclass(frozen=True)
class PreparedItem:
    case: StudyCase
    arm: str
    prompt: Prompt
    seed: int
    sheet: CharacterSheet
    man: ManSheet | None
    wear: Wear
    shot: ResolvedShot
    backdrop: Backdrop
    control_clothes: str
    arm_clothes: str
    audit_issues: tuple[str, ...]


def _replay_swept_back_cut[S: CharacterSheet | ManSheet](subject: S, *, male: bool) -> S:
    """Replay the audited even swept-back cut weights before the 2026-12-30 pompadour tuning."""
    appearance = subject.appearance
    if appearance is None or BASE_CUTS[appearance.base_cut].family != "swept back":
        return subject
    mode = appearance.palette_mode
    if male and mode != "free":
        affinity = sum(MAN_LOOKS[subject.look].texture.values())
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
        palette_mode="faithful",
        nation=case.nation,
    )
    man = (
        sample_man_sheet(
            STUDY_CAREER,
            case.unique_id,
            1,
            nation=case.nation,
            palette_mode="faithful",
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
    case: StudyCase, sheet: CharacterSheet, man: ManSheet | None
) -> tuple[Wear, ResolvedShot, Backdrop]:
    hair = shoot_hair(sheet, man, case.age)
    if case.outfit_role is not None:
        assert case.outfit_look is not None
        outfit = dress(
            case.outfit_home,
            case.outfit_role,
            case.outfit_look,
            case.outfit_prop,
            case.outfit_tone,
            press_pass=case.outfit_press_pass,
        )
        is_media = case.outfit_role in ("journalist", *AGENT_ROLES)
        is_agent = case.outfit_role in AGENT_ROLES
        shot = resolve_shot(
            sheet.base_seed,
            1,
            framing=case.framing,
            mode="faithful",
            role=MEDIA_ROLE if is_media else "staff",
            has_pockets=outfit.has_pockets,
            has_collar=outfit.has_collar,
            training_attire=outfit.training_attire,
            prop=outfit.prop,
            agent=is_agent,
            model="zimage_turbo",
        )
        if case.framing == "face":
            backdrop = DEFAULT_BACKDROP
        else:
            backdrop = pick_backdrop(
                sheet.base_seed,
                1,
                outfit.backdrop_families(),
                media=is_media,
                agent=is_agent,
            )
        return outfit, shot, backdrop

    assert case.control_kit is not None
    kit_look = KitLook(case.control_kit, case.control_look, "none")
    garment = LOOKS[case.control_look]
    shot = resolve_shot(
        sheet.base_seed,
        1,
        framing=case.framing,
        mode="faithful",
        role="keeper" if case.control_kit.goalkeeper else "player",
        has_pockets=garment.has_pockets,
        has_collar=garment.has_collar,
        training_attire=garment.training_attire,
        has_gloves=case.control_kit.goalkeeper,
        model="zimage_turbo",
    )
    # Use a steady upper/waist crop for varied kit cases so torso patterns are cleanly evaluated.
    if case.framing == "varied" and shot.crop == "bust":
        shot = dataclasses.replace(shot, crop="upper")
    # Ensure K3 jacket vs match-jersey comparisons never hold hands-in-pockets on a match shirt.
    if case.category == "k3_looks" and shot.gesture == "pockets":
        shot = dataclasses.replace(shot, gesture="none")
    backdrop = (
        DEFAULT_BACKDROP
        if case.framing == "face"
        else shoot_for(
            case.control_kit,
            hair,
            sheet.base_seed,
            1,
            age=case.age,
            framing=case.framing,
            # Replay the pre-K3-B look selection for the frozen study manifest.
            model=None,
        ).backdrop
    )
    return kit_look, shot, backdrop


def _replace_once(text: str, old: str, new: str, *, context: str) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f"{context}: expected 1 occurrence of {old!r}, found {count}")
    return text.replace(old, new, 1)


def audit_prompt(prompt: Prompt, case: StudyCase) -> tuple[str, ...]:
    """Check all Hard Rule 3 and Z-Image-Turbo trigger/safety invariants."""
    issues: list[str] = []
    pos = prompt.positive
    if prompt.negative != "":
        issues.append("negative prompt must be empty for Z-Image-Turbo")
    pronoun = "He" if case.gender == MAN else "She"
    if not re.search(rf"\b{pronoun} wears [^.]+, fully clothed\.", pos):
        issues.append("missing 'fully clothed' safeguard")
    expected_only = f"{pronoun} is the only person in the picture."
    if pos.count(expected_only) != 1:
        issues.append(f"missing single-subject anchor {expected_only!r}")
    if case.outfit_role is None and not re.search(r"\bathlete\b", pos, re.IGNORECASE):
        issues.append("player/keeper prompt missing 'athlete' role noun")
    for label, pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(pos):
            issues.append(f"forbidden trigger/artifact phrase matched: {label}")
    return tuple(issues)


def prepare_manifest(cases: Sequence[StudyCase] | None = None) -> list[PreparedItem]:
    """Build all deterministic `(case, arm)` prompts with strict isolation against Control."""
    if cases is None:
        cases = build_study_cases()
    items: list[PreparedItem] = []

    for case in cases:
        sheet, man = _build_sheets(case)
        wear, shot, backdrop = _resolve_case_context(case, sheet, man)
        woman = case.gender == WOMAN
        pronoun = "She" if woman else "He"
        seed = derive_seed("feat042 render", case.case_id, sheet.base_seed)

        # The frozen RealVis sentence builder is the shared 1.2.0 control.
        control_prompt = portrait_prompt(
            "realvis",
            case.gender,
            sheet=sheet,
            man=man,
            wording="W07",
            age=case.age,
            wear=wear,
            pose=shot,
            backdrop=backdrop,
            framing=case.framing,
            image_version=1,
            shot=shot,
            face_realism=case.face_realism,
        )
        assert control_prompt is not None
        control_prompt = Prompt(control_prompt.positive, "")
        control_clothes = clothes_sentence(wear, shot, woman=woman)
        control_wear_clause = f"{pronoun} wears {control_clothes}, fully clothed."
        if control_prompt.positive.count(control_wear_clause) != 1:
            raise RuntimeError(
                f"{case.case_id}: control wear clause mismatch: {control_wear_clause!r}"
            )

        for arm in case.arms:
            if arm == "control":
                prompt = control_prompt
                arm_clothes = control_clothes
                arm_wear = wear
            elif arm in ("k1_jersey_rgb", "k2_woven_crest"):
                assert case.k1_kit is not None
                arm_wear = KitLook(case.k1_kit, case.control_look, "none")
                arm_clothes = k1_clothes_sentence(
                    arm_wear,
                    shot,
                    shirt_rgbs=case.shirt_rgbs,
                    trim_rgb=case.trim_rgb,
                    with_crest=(arm == "k2_woven_crest"),
                )
                new_pos = _replace_once(
                    control_prompt.positive,
                    control_wear_clause,
                    f"{pronoun} wears {arm_clothes}, fully clothed.",
                    context=f"{case.case_id}/{arm}",
                )
                prompt = Prompt(new_pos, "")
            elif arm == "k3_looks_balance":
                assert case.k1_kit is not None and case.k3_look is not None
                arm_wear = KitLook(case.k1_kit, case.k3_look, "none")
                arm_clothes = k1_clothes_sentence(
                    arm_wear,
                    shot,
                    shirt_rgbs=case.shirt_rgbs,
                    trim_rgb=case.trim_rgb,
                    with_crest=False,
                )
                new_pos = _replace_once(
                    control_prompt.positive,
                    control_wear_clause,
                    f"{pronoun} wears {arm_clothes}, fully clothed.",
                    context=f"{case.case_id}/{arm}",
                )
                prompt = Prompt(new_pos, "")
            elif arm == "k4_wardrobe_props":
                assert isinstance(wear, Outfit)
                arm_wear = wear
                arm_clothes = k4_outfit_sentence(
                    wear,
                    shot,
                    woman=woman,
                    club_rgb=case.club_rgb,
                    accent_rgb=case.accent_rgb,
                )
                new_pos = _replace_once(
                    control_prompt.positive,
                    control_wear_clause,
                    f"{pronoun} wears {arm_clothes}, fully clothed.",
                    context=f"{case.case_id}/{arm}",
                )
                is_agent = wear.role in AGENT_ROLES
                if is_agent and shot.prop != "none":
                    hoisted = shot.prop_sentence_words("she" if woman else "he", agent=True)
                    new_pos = _replace_once(
                        new_pos,
                        f" {hoisted}",
                        "",
                        context=f"{case.case_id}/{arm} remove hoist",
                    )
                    integrated = k4_integrated_prop_sentence(shot.prop, woman=woman, agent=True)
                    if shot.prop == "wristwatch":
                        # Replace the synthetic crossed-arms line with cuff-revealed watch posture.
                        old_gesture = "The forearms are folded at chest height."
                        new_pos = _replace_once(
                            new_pos,
                            old_gesture,
                            integrated,
                            context=f"{case.case_id}/{arm} replace watch gesture",
                        )
                    else:
                        # Insert natural posture-integrated prop right before studio backdrop.
                        bg_prefix = (
                            "A plain "
                            if backdrop.kind == "plain"
                            else "A two-tone "
                            if backdrop.kind == "two-tone"
                            else f"A {' and '.join(backdrop.colours)} gradient"
                        )
                        new_pos = _replace_once(
                            new_pos,
                            f" {bg_prefix}",
                            f" {integrated} {bg_prefix}",
                            context=f"{case.case_id}/{arm} integrate agent prop",
                        )
                elif not is_agent and shot.prop in ("notebook", "microphone"):
                    old_prop = shot.prop_sentence_words("she" if woman else "he", agent=False)
                    integrated = k4_integrated_prop_sentence(shot.prop, woman=woman, agent=False)
                    new_pos = _replace_once(
                        new_pos,
                        old_prop,
                        integrated,
                        context=f"{case.case_id}/{arm} replace media prop",
                    )
                prompt = Prompt(new_pos, "")
            else:
                raise ValueError(f"Unknown arm {arm!r}")

            issues = audit_prompt(prompt, case)
            items.append(
                PreparedItem(
                    case=case,
                    arm=arm,
                    prompt=prompt,
                    seed=seed,
                    sheet=sheet,
                    man=man,
                    wear=arm_wear,
                    shot=shot,
                    backdrop=backdrop,
                    control_clothes=control_clothes,
                    arm_clothes=arm_clothes,
                    audit_issues=issues,
                )
            )
    return items


# --- Optional Local Qwen3 Tokenizer Audit ------------------------------------------------------


def _try_qwen_token_counts(prompts: Sequence[Prompt]) -> tuple[list[int] | None, str]:
    """Count exact Qwen3 chat-templated tokens when transformers + local cache are available."""
    try:
        from huggingface_hub import try_to_load_from_cache
        from transformers import AutoTokenizer
    except ImportError as exc:
        return None, f"tokenizer skipped ({type(exc).__name__})"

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
    return counts, "verified via cached Qwen3 tokenizer"


# --- Manifest Serialization & Dry-Run Report ---------------------------------------------------


def manifest_payload(
    items: Sequence[PreparedItem],
    token_counts: Sequence[int] | None,
    token_status: str,
    looks_sim: Mapping[str, Any],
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
                "framing": item.case.framing,
                "aspect": item.case.aspect,
                "size": list(item.case.size),
                "face_realism": item.case.face_realism,
                "seed": item.seed,
                "crop": item.shot.crop,
                "gesture": item.shot.gesture,
                "prop": item.shot.prop,
                "backdrop": item.backdrop.describe(),
                "control_clothes": item.control_clothes,
                "arm_clothes": item.arm_clothes,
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
            "over_512": sum(1 for t in toks if t >= MAX_FAST_TOKENS),
            "audit_failures": sum(len(r["audit_issues"]) for r in arm_rows),
        }

    digest = hashlib.sha256(
        json.dumps(
            [(r["key"], r["seed"], r["size"], r["positive"], r["negative"]) for r in rows],
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    return {
        "study": "FEAT-042",
        "career": STUDY_CAREER,
        "manifest_sha256": digest,
        "case_counts": dict(Counter(item.case.category for item in items if item.arm == "control")),
        "total_renders": len(rows),
        "token_status": token_status,
        "arm_summary": arm_summary,
        "looks_simulation": looks_sim,
        "items": rows,
    }


# --- GPU Execution, EVA02 QC, Contact Sheets & Blind HTML Galleries ----------------------------


def _default_cache_root() -> Path | None:
    local_quant = _REPO_ROOT / "data" / "quantized-zimage"
    if local_quant.is_dir():
        return local_quant
    return None


def _resume_record_matches(item: PreparedItem, record: Mapping[str, Any], images_dir: Path) -> bool:
    """Only resume an audited image belonging to the current render inputs."""
    from PIL import Image

    key = f"{item.case.case_id}__{item.arm}"
    if (
        record.get("positive") != item.prompt.positive
        or record.get("negative", "") != item.prompt.negative
        or record.get("seed") != item.seed
        or record.get("size") != list(item.case.size)
        or record.get("image") != f"images/{key}.png"
        or not isinstance(record.get("qwen_tokens"), int)
        or not 0 < record["qwen_tokens"] < MAX_FAST_TOKENS
    ):
        return False
    try:
        with Image.open(images_dir / f"{key}.png") as img:
            return img.size == item.case.size and hashlib.sha256(
                img.convert("RGB").tobytes()
            ).hexdigest() == record.get("rgb_sha256")
    except (OSError, ValueError):
        return False


def _checked_token_counts(renderer: Any, prompts: Mapping[str, Prompt]) -> dict[str, int]:
    counts = {}
    for key, prompt in prompts.items():
        tokens = renderer.prompt_tokens(prompt)
        if tokens >= MAX_FAST_TOKENS:
            raise RuntimeError(f"{key}: Qwen3 prompt is {tokens} tokens (>= {MAX_FAST_TOKENS})")
        counts[key] = tokens
    return counts


def _render_and_audit(
    items: Sequence[PreparedItem],
    out_dir: Path,
    *,
    cache_root: Path | None,
    force: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run paired offline RTX 4080 renders on production ZImageRenderer + Eva02Tagger QC."""
    from kitshot.render import quality_checks as qc
    from kitshot.render.gpu import prepare_environment
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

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
        if not _resume_record_matches(item, existing.get(key, {}), images_dir):
            existing.pop(key, None)
            pending.append(item)

    t_start = time.monotonic()
    load_seconds = 0.0
    encode_seconds = 0.0
    peak_mem: dict[str, float] = {}
    renderer_settings: dict[str, Any] = {}
    device_name = loaded.get("device", "unknown")

    if pending:
        prepare_environment()
        import torch

        device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        print(
            f"[FEAT-042] Loading production ZImageRenderer ("
            f"pending={len(pending)}/{len(todo_items)})...",
            flush=True,
        )
        t0 = time.monotonic()
        renderer = ZImageRenderer(cache_root=cache_root)
        tagger = None
        torch.cuda.synchronize()
        load_seconds = round(time.monotonic() - t0, 2)
        renderer_settings = renderer.settings()
        torch.cuda.reset_peak_memory_stats()

        try:
            # Verify exact Qwen3 token counts for every pending prompt before rendering.
            token_map = _checked_token_counts(
                renderer, {f"{item.case.case_id}__{item.arm}": item.prompt for item in pending}
            )

            tagger = Eva02Tagger(offload=True)
            t_enc = time.monotonic()
            encoded = renderer.prepare([item.prompt for item in pending])
            torch.cuda.synchronize()
            encode_seconds = round(time.monotonic() - t_enc, 2)
            print(
                f"[FEAT-042] Loaded in {load_seconds}s; encoded {encoded} prompts in "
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
                if item.case.gender == MAN:
                    assert item.man is not None
                    exp = qc.man_expectation(
                        item.man, item.case.age, item.wear, shot=item.shot, photo=True
                    )
                else:
                    exp = qc.expectation(
                        item.sheet,
                        item.wear,
                        framing=item.case.framing,
                        photo=True,
                        shot=item.shot,
                    )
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
                    "head_top": None if chk.head_top is None else round(chk.head_top, 4),
                    "traits": {k: round(v, 4) for k, v in chk.traits.items()},
                    "diagnostics": diag,
                    "top_tags": tags.above_threshold(limit=30),
                    "control_clothes": item.control_clothes,
                    "arm_clothes": item.arm_clothes,
                    "positive": item.prompt.positive,
                    "negative": item.prompt.negative,
                }
                existing[key] = rec
                print(
                    f"  [{idx:02d}/{len(pending):02d}] {key}: {render_s:.2f}s | "
                    f"tok={token_map[key]} | qc={'PASS' if chk.passed else 'FAIL'} "
                    f"(gen={chk.p_general:.3f}, ht={chk.head_top}, "
                    f"slv={diag['sleeveless']:.2f}, txt={diag['english text']:.2f}, "
                    f"logo={diag['logo']:.2f})",
                    flush=True,
                )

                # Save incremental progress so runs are resumable.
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
            if tagger is not None:
                tagger.close()
            renderer.close()
    else:
        print(f"[FEAT-042] All {len(todo_items)} renders already present; rebuilding reports.")
        load_seconds = loaded.get("load_seconds", 0.0)
        encode_seconds = loaded.get("encode_seconds", 0.0)
        peak_mem = loaded.get("peak_memory_gib", {})
        renderer_settings = loaded.get("renderer_settings", {})

    summary = _write_results_file(
        results_path,
        existing,
        todo_items,
        device=device_name,
        load_seconds=load_seconds,
        encode_seconds=encode_seconds,
        peak_mem=peak_mem,
        renderer_settings=renderer_settings,
        total_seconds=round(time.monotonic() - t_start, 2),
    )
    build_galleries_and_sheets(out_dir, todo_items, existing)
    return summary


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
        head_tops = [r["head_top"] for r in rows if r["head_top"] is not None]
        arm_stats[arm] = {
            "count": n,
            "qc_passed": sum(1 for r in rows if r["passed"]),
            "qc_pass_rate": round(100.0 * sum(1 for r in rows if r["passed"]) / n, 2),
            "min_p_general": min(r["p_general"] for r in rows),
            "mean_p_general": round(sum(r["p_general"] for r in rows) / n, 4),
            "mean_head_top": round(sum(head_tops) / len(head_tops), 4) if head_tops else None,
            "max_qwen_tokens": max(r["qwen_tokens"] for r in rows),
            "mean_qwen_tokens": round(sum(r["qwen_tokens"] for r in rows) / n, 1),
            "mean_render_seconds": round(sum(r["render_seconds"] for r in rows) / n, 2),
            "max_sleeveless_p": max(r["diagnostics"]["sleeveless"] for r in rows),
            "max_tank_top_p": max(r["diagnostics"]["tank top"] for r in rows),
            "mean_english_text_p": round(
                sum(r["diagnostics"]["english text"] for r in rows) / n, 4
            ),
            "max_english_text_p": max(r["diagnostics"]["english text"] for r in rows),
            "mean_logo_p": round(sum(r["diagnostics"]["logo"] for r in rows) / n, 4),
            "max_logo_p": max(r["diagnostics"]["logo"] for r in rows),
        }

    payload = {
        "study": "FEAT-042",
        "device": device,
        "load_seconds": load_seconds,
        "encode_seconds": encode_seconds,
        "total_seconds": total_seconds,
        "peak_memory_gib": dict(peak_mem),
        "renderer_settings": dict(renderer_settings),
        "arm_stats": arm_stats,
        "records": ordered,
    }
    temporary = results_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(results_path)
    return payload


def _make_circular_thumb(img: Any, size: int = 84) -> Any:
    """Create a circular FM squad-list thumbnail preview with subtle border."""
    from PIL import Image, ImageDraw, ImageOps

    # FM squad circle crops slightly upward toward the face.
    cropped = ImageOps.fit(
        img.convert("RGB"), (size, size), method=Image.Resampling.LANCZOS, centering=(0.5, 0.22)
    )
    mask = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(mask)
    draw.ellipse((1, 1, size - 2, size - 2), fill=255)
    canvas = Image.new("RGB", (size, size), (24, 28, 36))
    canvas.paste(cropped, (0, 0), mask)
    ring = ImageDraw.Draw(canvas)
    ring.ellipse((1, 1, size - 2, size - 2), outline=(90, 105, 130), width=2)
    return canvas


def build_galleries_and_sheets(
    out_dir: Path,
    items: Sequence[PreparedItem],
    records: Mapping[str, Any],
) -> None:
    """Generate contact-sheet PNGs (for inspection) and blind/reveal HTML galleries."""
    from PIL import Image, ImageDraw

    sheets_dir = out_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # Group items by case_id preserving manifest order.
    by_case: dict[str, list[PreparedItem]] = {}
    for item in items:
        by_case.setdefault(item.case.case_id, []).append(item)

    # 1. Build contact-sheet PNG strips per group (4-5 cases per sheet) for visual inspection.
    groups = [
        (
            "01_male_kits_a",
            [c for c in by_case if c.startswith(("K01", "K02", "K03", "K04", "K05"))],
        ),
        (
            "02_male_kits_b",
            [c for c in by_case if c.startswith(("K06", "K07", "K08", "K09", "K10"))],
        ),
        (
            "03_male_kits_c",
            [c for c in by_case if c.startswith(("K11", "K12", "K13", "K14", "K15"))],
        ),
        ("04_k3_looks_a", [c for c in by_case if c.startswith(("L01", "L02", "L03", "L04"))]),
        ("05_k3_looks_b", [c for c in by_case if c.startswith(("L05", "L06", "L07", "L08"))]),
        ("06_wardrobe_a", [c for c in by_case if c.startswith(("W01", "W02", "W03", "W04"))]),
        ("07_wardrobe_b", [c for c in by_case if c.startswith(("W05", "W06", "W07"))]),
        ("08_female_sanity", [c for c in by_case if c.startswith("F")]),
    ]

    for sheet_name, case_ids in groups:
        present = [cid for cid in case_ids if cid in by_case]
        if not present:
            continue
        max_cols = max(len(by_case[cid]) for cid in present)
        cell_w, cell_h = 340, 440
        pad = 16
        header_h = 34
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
                    ix = x0 + (cell_w - im.width) // 2
                    canvas.paste(im, (ix, y_img))
                    circ = _make_circular_thumb(raw, size=68)
                    canvas.paste(circ, (x0 + cell_w - 76, y_img + 328))

                status = "PASS" if rec["passed"] else "FAIL"
                meta1 = f"{item.arm} | {status} | tok={rec['qwen_tokens']}"
                ht = "n/a" if rec["head_top"] is None else f"{rec['head_top']:.3f}"
                meta2 = (
                    f"gen={rec['p_general']:.3f} ht={ht} slv={rec['diagnostics']['sleeveless']:.2f}"
                )
                meta3 = (
                    f"txt={rec['diagnostics']['english text']:.2f} "
                    f"logo={rec['diagnostics']['logo']:.2f} "
                    f"strip={rec['diagnostics']['striped']:.2f}"
                )
                draw.text(
                    (x0 + 4, y_img + 332),
                    meta1,
                    fill=(140, 220, 170) if rec["passed"] else (255, 110, 110),
                )
                draw.text((x0 + 4, y_img + 352), meta2, fill=(200, 210, 225))
                draw.text((x0 + 4, y_img + 372), meta3, fill=(180, 195, 215))

        canvas.save(sheets_dir / f"{sheet_name}.png", format="PNG")

    # 2. Build paired blind comparison HTML gallery + unblinded full gallery.
    _write_blind_html(out_dir, by_case, records)


def _write_blind_html(
    out_dir: Path,
    by_case: Mapping[str, list[PreparedItem]],
    records: Mapping[str, Any],
) -> None:
    """Write blind side-by-side HTML gallery with full-size, FM profile, and FM circular views."""
    cards_html: list[str] = []
    blind_key: list[dict[str, Any]] = []
    blind_dir = out_dir / "blind_images"
    blind_dir.mkdir(exist_ok=True)

    for cid, case_items in by_case.items():
        case_obj = case_items[0].case
        # Deterministic blind permutation per case so labels stay hidden until Reveal is clicked.
        scored = [
            (derive_seed("feat042 blind order", cid, item.arm), item)
            for item in case_items
            if f"{cid}__{item.arm}" in records
        ]
        scored.sort(key=lambda pair: pair[0])
        if not scored:
            continue

        slot_labels = ["Option A", "Option B", "Option C"]
        mapping: dict[str, str] = {}
        cols_html: list[str] = []
        for idx, (_, item) in enumerate(scored):
            slot = slot_labels[idx]
            key = f"{cid}__{item.arm}"
            rec = records[key]
            mapping[slot] = item.arm
            blind_image = f"blind_images/{cid[:3]}_{idx + 1}.png"
            shutil.copyfile(out_dir / rec["image"], out_dir / blind_image)
            diag = rec["diagnostics"]
            badge_cls = "pass" if rec["passed"] else "fail"
            ht = "n/a" if rec["head_top"] is None else f"{rec['head_top']:.3f}"
            cols_html.append(
                f"""
                <div class="arm-col">
                  <div class="arm-head">
                    <span class="blind-label">{slot}</span>
                    <span class="reveal-label hidden">{html.escape(item.arm)}</span>
                    <span class="badge {badge_cls} reveal-label hidden">{"PASS" if rec["passed"] else "FAIL"}</span>
                  </div>
                  <a href="{html.escape(blind_image)}" target="_blank" title="Open full 1024/896 PNG">
                    <img class="full-img" src="{html.escape(blind_image)}" alt="{slot}" loading="lazy"/>
                  </a>
                  <div class="fm-row">
                    <div class="fm-box">
                      <div class="fm-profile-frame">
                        <img src="{html.escape(blind_image)}" alt="FM profile preview" loading="lazy"/>
                      </div>
                      <div class="fm-cap">FM Profile Slot</div>
                    </div>
                    <div class="fm-box">
                      <div class="fm-circle-lg">
                        <img src="{html.escape(blind_image)}" alt="FM circle 56px" loading="lazy"/>
                      </div>
                      <div class="fm-cap">56px</div>
                    </div>
                    <div class="fm-box">
                      <div class="fm-circle-sm">
                        <img src="{html.escape(blind_image)}" alt="FM circle 36px" loading="lazy"/>
                      </div>
                      <div class="fm-cap">36px Squad</div>
                    </div>
                  </div>
                  <div class="metrics reveal-label hidden">
                    tok {rec["qwen_tokens"]} · gen {rec["p_general"]:.3f} · ht {ht} ·
                    slv {diag["sleeveless"]:.2f} · txt {diag["english text"]:.2f} · logo {diag["logo"]:.2f}
                  </div>
                  <details class="prompt-box reveal-label hidden">
                    <summary>Prompt &amp; clothes diff</summary>
                    <p><strong>Clothes:</strong> {html.escape(rec["arm_clothes"])}</p>
                    <p><strong>Full prompt:</strong> {html.escape(rec["positive"])}</p>
                  </details>
                </div>
                """
            )

        blind_key.append({"case_id": cid, "category": case_obj.category, "mapping": mapping})
        cards_html.append(
            f"""
            <section class="case-card" data-category="{html.escape(case_obj.category)}">
              <h2>{html.escape(cid[:3])} <span class="meta">[{case_obj.category} · {case_obj.framing} · {case_obj.aspect} · {case_obj.face_realism}]</span></h2>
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
<title>FEAT-042 Blind A/B Gallery — Z-Image-Turbo Kit, Wardrobe &amp; Crest Study</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #10141c; color: #e6edf5; margin: 0; padding: 20px; }}
  header {{ position: sticky; top: 0; background: #10141cee; backdrop-filter: blur(8px); padding: 12px 0; border-bottom: 1px solid #253042; z-index: 10; display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }}
  header h1 {{ margin: 0; font-size: 18px; margin-right: auto; }}
  button {{ background: #23324a; color: #e6edf5; border: 1px solid #3a4f73; border-radius: 6px; padding: 6px 12px; cursor: pointer; font-size: 13px; }}
  button.active {{ background: #2c6bed; border-color: #5b8ff9; }}
  .case-card {{ background: #171d28; border: 1px solid #263142; border-radius: 10px; padding: 16px; margin: 18px 0; }}
  .case-card h2 {{ margin: 0 0 4px 0; font-size: 16px; }}
  .meta {{ font-weight: 400; color: #95a5bd; font-size: 13px; }}
  .desc {{ margin: 0 0 14px 0; color: #b5c2d4; font-size: 13px; }}
  .arms-grid {{ display: grid; gap: 14px; }}
  .cols-2 {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  .cols-3 {{ grid-template-columns: repeat(3, minmax(0, 1fr)); }}
  .arm-col {{ background: #11161f; border: 1px solid #222d3d; border-radius: 8px; padding: 10px; }}
  .arm-head {{ display: flex; gap: 8px; align-items: center; margin-bottom: 8px; font-weight: 600; font-size: 14px; }}
  .reveal-label {{ color: #8ad8ff; }}
  .hidden {{ display: none !important; }}
  .badge {{ margin-left: auto; font-size: 11px; padding: 2px 6px; border-radius: 4px; }}
  .badge.pass {{ background: #17492f; color: #8ff0b7; }}
  .badge.fail {{ background: #5a1c22; color: #ff9fa8; }}
  .full-img {{ width: 100%; height: auto; border-radius: 6px; display: block; background: #0b0e14; }}
  .fm-row {{ display: flex; gap: 14px; align-items: flex-end; margin-top: 10px; padding-top: 8px; border-top: 1px solid #1f2937; }}
  .fm-box {{ text-align: center; }}
  .fm-cap {{ font-size: 11px; color: #8d9cb2; margin-top: 4px; }}
  .fm-profile-frame {{ width: 112px; height: 112px; border-radius: 12px; overflow: hidden; border: 1px solid #304057; }}
  .fm-profile-frame img {{ width: 100%; height: 108%; object-fit: cover; object-position: center 15%; }}
  .fm-circle-lg {{ width: 56px; height: 56px; border-radius: 50%; overflow: hidden; border: 2px solid #3c4f6b; margin: 0 auto; }}
  .fm-circle-lg img {{ width: 100%; height: 100%; object-fit: cover; object-position: center 18%; }}
  .fm-circle-sm {{ width: 36px; height: 36px; border-radius: 50%; overflow: hidden; border: 1.5px solid #3c4f6b; margin: 0 auto; }}
  .fm-circle-sm img {{ width: 100%; height: 100%; object-fit: cover; object-position: center 18%; }}
  .metrics {{ margin-top: 8px; font-family: ui-monospace, monospace; font-size: 11px; color: #9db0c9; }}
  .prompt-box {{ margin-top: 8px; font-size: 12px; color: #c4d0e0; }}
  .prompt-box summary {{ cursor: pointer; color: #7bb2ff; }}
</style>
</head>
<body>
<header>
  <h1>FEAT-042 Blind A/B Gallery</h1>
  <button id="toggleReveal" onclick="toggleReveal()">Reveal Arm Labels &amp; Prompts</button>
  <button class="active" onclick="filterCat('all', this)">All</button>
  <button onclick="filterCat('male_kit', this)">Male Kits (K1/K2)</button>
  <button onclick="filterCat('k3_looks', this)">shoot.LOOKS (K3)</button>
  <button onclick="filterCat('male_wardrobe', this)">Staff/Agent (K4)</button>
  <button onclick="filterCat('female_sanity', this)">Female Sanity</button>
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
        description="FEAT-042 Z-Image-Turbo kit, RGB shade, wardrobe & crest A/B study harness."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate synthetic manifest, run safety/trigger audits, shoot.LOOKS simulation, and local Qwen3 token check without GPU.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Run paired RTX 4080 renders, EVA02 QC, contact sheets, and blind HTML gallery.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Output directory (defaults to ignored data/qa/1.3.0/kits).",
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
        help="Render a small sample in a separate smoke-N subdirectory.",
    )
    parser.add_argument(
        "--sim-players",
        type=int,
        default=10_000,
        help="Synthetic player count per season for shoot.LOOKS simulation.",
    )
    parser.add_argument(
        "--verify-refinements",
        action="store_true",
        help="Run the 7-case Round-2 GPU verification for K1 (two-tone, raglan sleeves, polo collar) and K4 (agent portfolio/wristwatch placement).",
    )
    args = parser.parse_args(argv)
    if args.dry_run and (args.render or args.verify_refinements):
        parser.error("--dry-run cannot be combined with GPU actions")
    if args.sim_players <= 0:
        parser.error("--sim-players must be positive")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.limit is not None:
        if not args.render or args.verify_refinements:
            parser.error("--limit requires --render without --verify-refinements")
        args.out = args.out / f"smoke-{args.limit}"
    return args


def _run_round2_refinements(
    items: Sequence[PreparedItem],
    out_dir: Path,
    *,
    cache_root: Path | None,
) -> dict[str, Any]:
    """Verify exact Round-2 wording fixes for edge cases uncovered in Round-1 visual audit."""
    from PIL import Image, ImageDraw

    from kitshot.render import quality_checks as qc
    from kitshot.render.gpu import prepare_environment
    from kitshot.render.tagger import Eva02Tagger
    from kitshot.render.zimage import ZImageRenderer

    by_key = {f"{it.case.case_id}__{it.arm}": it for it in items}

    # (ref_id, base_key, label, old_substr, new_substr, extra_replace_pairs)
    specs: list[tuple[str, str, str, list[tuple[str, str]]]] = [
        (
            "R01_K12_twotone_vertical_halves",
            "K12_feat041_style28_twotone__k1_jersey_rgb",
            "K12 two-tone -> explicit vertical left/right halves",
            [
                (
                    "split cleanly into crimson and bright white two-tone halves across the torso",
                    (
                        "split vertically down the exact center into a solid crimson right half "
                        "and a solid bright white left half across the front"
                    ),
                ),
            ],
        ),
        (
            "R02_L04_long_raglan_sleeves",
            "L04_winter_sleeves_open_vs_long__k3_looks_balance",
            "L04 long raglan sleeves -> explicit torso vs sleeve colour separation",
            [
                (
                    (
                        "a long-sleeved claret burgundy athletic match jersey in breathable "
                        "textured technical knit fabric with contrasting sky blue raglan sleeves "
                        "and finished sky blue sleeve cuffs"
                    ),
                    (
                        "a long-sleeved athletic match jersey in breathable textured technical "
                        "knit fabric with a solid claret burgundy torso and contrasting sky blue "
                        "long raglan sleeves with finished cuffs"
                    ),
                ),
            ],
        ),
        (
            "R03_F02_face_raglan_sleeves",
            "F02_woman_claret_sky_sleeves__k1_jersey_rgb",
            "F02 face crop sleeves -> explicit torso vs sleeve colour separation",
            [
                (
                    (
                        "a short-sleeved claret burgundy athletic match jersey in breathable "
                        "textured technical knit fabric with contrasting sky blue raglan sleeves "
                        "and finished sky blue sleeve cuffs"
                    ),
                    (
                        "a short-sleeved athletic match jersey in breathable textured technical "
                        "knit fabric with a solid claret burgundy torso and contrasting sky blue "
                        "raglan sleeves with finished cuffs"
                    ),
                ),
            ],
        ),
        (
            "R04_K09_collared_polo_placket",
            "K09_plain_trim_amber_navy__k1_jersey_rgb",
            "K09 collared shirt -> folded polo collar with buttoned placket",
            [
                (
                    "featuring a folded knit polo collar and sleeve cuffs trimmed in midnight navy",
                    (
                        "featuring a classic turned-down knit polo collar with a short buttoned "
                        "placket and sleeve cuffs trimmed in midnight navy"
                    ),
                ),
            ],
        ),
        (
            "R05_W07_agent_wristwatch_salience",
            "W07_agent_pinstripe_wristwatch__k4_wardrobe_props",
            "W07 agent wristwatch -> natural early folded-arms cuff reveal",
            [
                (
                    "open collar and no tie, fully clothed.",
                    (
                        "open collar and no tie, fully clothed. Standing with his arms folded "
                        "naturally across his chest, his tailored jacket cuff pulls back slightly "
                        "to show a refined metallic wristwatch on his wrist."
                    ),
                ),
                (
                    (
                        " His arms rest loosely folded across the lower chest, the tailored "
                        "sleeve cuff naturally revealing a refined metallic wristwatch."
                    ),
                    "",
                ),
            ],
        ),
        (
            "R06_F05_woman_portfolio_salience",
            "F05_woman_agent_portfolio__k4_wardrobe_props",
            "F05 female agent portfolio -> natural early forearm cradle inside 1:1 crop",
            [
                (
                    "fine-knit black merino turtleneck sweater, fully clothed.",
                    (
                        "fine-knit black merino turtleneck sweater, fully clothed. Standing "
                        "naturally upright, she holds a slim dark leather document portfolio "
                        "cradled neatly against her forearm at mid-chest level."
                    ),
                ),
                (
                    (
                        " Standing comfortably upright, she holds a slim dark leather document "
                        "portfolio tucked naturally under one arm against her side."
                    ),
                    "",
                ),
            ],
        ),
        (
            "R07_W06_agent_portfolio_salience",
            "W06_agent_suede_portfolio__k4_wardrobe_props",
            "W06 male intermediary portfolio -> natural early forearm cradle",
            [
                (
                    "soft fine-gauge cashmere turtleneck sweater, fully clothed.",
                    (
                        "soft fine-gauge cashmere turtleneck sweater, fully clothed. Standing "
                        "naturally upright, he holds a slim dark leather document portfolio "
                        "cradled neatly against his forearm at mid-chest level."
                    ),
                ),
                (
                    (
                        " Standing comfortably upright, he holds a slim dark leather document "
                        "portfolio tucked naturally under one arm against his side."
                    ),
                    "",
                ),
            ],
        ),
    ]

    ref_dir = out_dir / "refinements"
    ref_dir.mkdir(parents=True, exist_ok=True)
    prepared: list[tuple[str, PreparedItem, str, Prompt]] = []
    for ref_id, base_key, label, replacements in specs:
        base_item = by_key[base_key]
        pos = base_item.prompt.positive
        for old, new in replacements:
            pos = _replace_once(pos, old, new, context=ref_id)
        prompt = Prompt(pos, "")
        issues = audit_prompt(prompt, base_item.case)
        if issues:
            raise RuntimeError(f"{ref_id}: audit failed: {issues}")
        prepared.append((ref_id, base_item, label, prompt))

    prepare_environment()
    import torch

    renderer = ZImageRenderer(cache_root=cache_root)
    tagger = None
    results: list[dict[str, Any]] = []
    try:
        token_map = _checked_token_counts(renderer, {rid: p for rid, _, _, p in prepared})
        tagger = Eva02Tagger(offload=True)
        renderer.prepare([p for _, _, _, p in prepared])
        for rid, base_item, label, prompt in prepared:
            t0 = time.monotonic()
            img = renderer.render(prompt, base_item.seed, size=base_item.case.size)
            torch.cuda.synchronize()
            secs = round(time.monotonic() - t0, 2)
            out_img = ref_dir / f"{rid}.png"
            img.save(out_img, format="PNG")
            tags = tagger([img])[0]
            ht = qc.head_top(img)
            if base_item.case.gender == MAN:
                assert base_item.man is not None
                exp = qc.man_expectation(
                    base_item.man,
                    base_item.case.age,
                    base_item.wear,
                    shot=base_item.shot,
                    photo=True,
                )
            else:
                exp = qc.expectation(
                    base_item.sheet,
                    base_item.wear,
                    framing=base_item.case.framing,
                    photo=True,
                    shot=base_item.shot,
                )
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
                    "head_top": None if chk.head_top is None else round(chk.head_top, 4),
                    "diagnostics": diag,
                    "positive": prompt.positive,
                    "negative": prompt.negative,
                    "seed": base_item.seed,
                    "size": list(base_item.case.size),
                    "image": f"refinements/{rid}.png",
                }
            )
            print(
                f"  [REF] {rid}: {secs:.2f}s | tok={token_map[rid]} | "
                f"qc={'PASS' if chk.passed else 'FAIL'} (gen={chk.p_general:.3f}, ht={chk.head_top})",
                flush=True,
            )
    finally:
        if tagger is not None:
            tagger.close()
        renderer.close()

    # Build a 3-column comparison sheet: Control | Round-1 | Round-2 Refined.
    # A standalone refinement run may lack matching Round-1 evidence.
    results_path = out_dir / "results.json"
    round1_records = (
        {row["key"]: row for row in json.loads(results_path.read_text("utf-8"))["records"]}
        if results_path.is_file()
        else {}
    )
    cell_w, cell_h, pad, hdr = 330, 390, 16, 30
    canvas = Image.new(
        "RGB", (pad + 3 * (cell_w + pad), pad + len(results) * (cell_h + hdr + pad)), (18, 22, 30)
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
            if col_idx < 2:
                key = cpath.stem
                if not _resume_record_matches(
                    by_key[key], round1_records.get(key, {}), cpath.parent
                ):
                    cname += " (unavailable)"
                    cpath = None
            if cpath is not None and cpath.is_file():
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
                draw.text(
                    (x0 + 6, y0 + hdr + 352),
                    f"QC={'PASS' if rec['passed'] else 'FAIL'} tok={rec['qwen_tokens']} gen={rec['p_general']:.3f}",
                    fill=(170, 215, 245),
                )
    (out_dir / "contact_sheets").mkdir(parents=True, exist_ok=True)
    canvas.save(out_dir / "contact_sheets" / "09_round2_refinements.png", format="PNG")
    payload = {"study": "FEAT-042-round2-refinements", "records": results}
    (out_dir / "refinements.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.dry_run and not args.render and not args.verify_refinements:
        args.dry_run = True

    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = build_study_cases()
    items = prepare_manifest(cases)
    looks_sim = simulate_shoot_looks(n_players=args.sim_players)
    token_counts, token_status = _try_qwen_token_counts([item.prompt for item in items])
    manifest = manifest_payload(items, token_counts, token_status, looks_sim)

    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    total_audit_failures = sum(v["audit_failures"] for v in manifest["arm_summary"].values())
    total_over_512 = sum(v["over_512"] for v in manifest["arm_summary"].values())

    print(f"FEAT-042 manifest written to {out_dir / 'manifest.json'}")
    print(f"  manifest_sha256 : {manifest['manifest_sha256']}")
    print(f"  case_counts     : {manifest['case_counts']}")
    print(f"  total_renders   : {manifest['total_renders']}")
    print(f"  token_status    : {token_status}")
    for arm, stats in manifest["arm_summary"].items():
        tok_part = (
            f"tok={stats['min_qwen_tokens']}..{stats['max_qwen_tokens']} (over512={stats['over_512']})"
            if stats["max_qwen_tokens"] is not None
            else "tok=n/a"
        )
        print(
            f"  arm {arm:18s}: n={stats['count']:2d} | words={stats['min_words']}..{stats['max_words']} "
            f"| {tok_part} | audit_failures={stats['audit_failures']}"
        )

    if total_audit_failures > 0:
        print("ERROR: safety/trigger audit failures detected!", file=sys.stderr)
        for row in manifest["items"]:
            if row["audit_issues"]:
                print(f"  {row['key']}: {row['audit_issues']}", file=sys.stderr)
        return 1
    if total_over_512 > 0:
        print(
            f"ERROR: {total_over_512} prompts reached >= {MAX_FAST_TOKENS} Qwen3 tokens!",
            file=sys.stderr,
        )
        return 1

    if args.render:
        cache_root = args.cache_root if args.cache_root is not None else _default_cache_root()
        summary = _render_and_audit(
            items, out_dir, cache_root=cache_root, force=args.force, limit=args.limit
        )
        print(f"[FEAT-042] GPU study complete. Gallery: {out_dir / 'blind_gallery.html'}")
        for arm, stats in summary["arm_stats"].items():
            print(
                f"  GPU {arm:18s}: QC {stats['qc_passed']}/{stats['count']} "
                f"({stats['qc_pass_rate']}%) | max_tok={stats['max_qwen_tokens']} | "
                f"mean_s={stats['mean_render_seconds']}s | max_slv={stats['max_sleeveless_p']:.2f} | "
                f"mean_txt={stats['mean_english_text_p']:.3f} | mean_logo={stats['mean_logo_p']:.3f}"
            )
    if args.verify_refinements:
        cache_root = args.cache_root if args.cache_root is not None else _default_cache_root()
        ref = _run_round2_refinements(items, out_dir, cache_root=cache_root)
        passed = sum(1 for r in ref["records"] if r["passed"])
        print(
            f"[FEAT-042] Round-2 refinements complete: {passed}/{len(ref['records'])} QC PASS. "
            f"Sheet: {out_dir / 'contact_sheets' / '09_round2_refinements.png'}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
