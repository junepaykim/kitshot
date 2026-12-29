"""Z-Image-Turbo 1.3.0 identity, physique and studio wording."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

from kitshot.core.body import DEFAULT_BODY, BodyThresholds, build_class, height_class
from kitshot.core.face_structure import ADULT_STRUCTURE_FROM_AGE, FaceRealism
from kitshot.core.hair_catalog import BASE_CUTS, HairLength
from kitshot.core.man_prompt import backdrop_sentence
from kitshot.core.man_traits import LOOKS, REGIONS, WORLD
from kitshot.core.nations import region_of
from kitshot.core.records import AGENT_ROLES
from kitshot.core.shoot import Backdrop
from kitshot.core.swatch import skin_key
from kitshot.core.traits import Option, derive_seed, pick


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


# FM physique reconciliation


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
    age: int | None,
    realism: FaceRealism,
    height_cm: int | None = None,
    strength: int | None = None,
    sheet_height: str = "average",
    sheet_build: str = "average",
    banned_traits: Collection[str] = (),
    is_player: bool = True,
    body: BodyThresholds = DEFAULT_BODY,
) -> BodyResolution:
    """Reconcile FM height/strength with Z-Image realistic build cues and safety guards."""
    banned = frozenset(banned_traits)
    young = age is not None and age < ADULT_STRUCTURE_FROM_AGE

    # 1. Resolve height band (prefer raw height_cm when available, else sheet class).
    if height_cm is not None:
        h_cls = height_class(height_cm, body)
        if h_cls == "average" and height_cm >= 186:
            h_band = "tall_mid"
        else:
            h_band = h_cls
    else:
        h_band = sheet_height if sheet_height in ("short", "tall") else "average"

    # 2. Resolve strength band (prefer raw strength when available, else sheet class).
    if strength is not None:
        s_cls = build_class(strength, body)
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

    if "slim" in banned and s_band in ("slim", "lean_mid"):
        s_band = "average"

    # 4. Non-players (staff/media/agents) lack FM player height/strength; use subtle seeded frame.
    if not young and not is_player and height_cm is None and strength is None:
        if realism.active and realism.tier in ("distinctive", "characterful"):
            if "muscular" in banned:
                frames = {
                    "average": ("average-built", 50),
                    "lean": ("lean-framed", 35),
                    "broad_face": ("broad-faced", 15),
                }
            else:
                frames = {
                    "average": ("average-built", 40),
                    "lean": ("lean-framed", 30),
                    "sturdy": ("sturdy-built", 30),
                }
            if "slim" in banned:
                del frames["lean"]
            frame_key, phrase = _pick_weighted(frames, "zimage staff frame", base_seed)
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
            ("tall_mid", "average"): ("", "neutral"),
            ("tall_mid", "lean_mid"): ("lean-framed", "slim"),
            ("tall_mid", "slim"): ("slender, narrow-shouldered", "slim"),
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
        if "slim" in banned and phrase == "tall, lean-framed":
            phrase = "tall, athletic-framed"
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
            ("tall_mid", "average"): ("", "neutral"),
            ("tall_mid", "lean_mid"): ("lean-framed", "slim"),
            ("tall_mid", "slim"): ("slender, narrow-shouldered", "slim"),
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
                if "slim" not in banned and derive_seed("zimage avg frame", base_seed) % 2 == 0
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
    if "slim" in banned:
        if phrase in {"tall, lean-framed", "tall, rangy"}:
            phrase = "tall, athletic-framed"
        elif bias == "slim":
            phrase, bias = "average-built", "neutral"
    return BodyResolution(h_band, s_band, phrase, bias)


# Combinatorial facial anatomy, age maturity and editorial lighting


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

# Preserve the original weights and option order while replacing regionally atypical cues.
_EAST_ASIAN_BROW_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "characterful_adult_m": {
        "thick_straight": ("very thick, straight unstyled eyebrows", 55),
        "uneven_sparse": ("uneven, noticeably sparse natural eyebrows", 45),
    },
    "characterful_other": {
        "thick_uneven": ("very thick, uneven natural eyebrows", 55),
        "heavy_asym": ("heavy, asymmetrical unstyled eyebrows", 45),
    },
}

_EAST_ASIAN_NOSE_TABLES: dict[str, dict[str, tuple[str, int]]] = {
    "distinctive_adult": {
        "broad_flat": ("a broad, flat-bridged nose", 22),
        "low_wide": ("a low-bridged, wide nose", 22),
        "bulbous": ("a noticeable bulbous nose tip", 20),
        "crooked": ("a long, slightly crooked nose", 18),
        "wide_nostrils": ("a wide nose with broad nostrils", 18),
    },
    "characterful_adult_m": {
        "wide_low": ("a broad, low-bridged nose with wide nostrils", 50),
        "broad_bulbous": ("a broad, prominent bulbous nose", 50),
    },
    "characterful_other": {
        "short_fleshy": ("a short, rounded nose with a fleshy tip", 50),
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
    age: int | None,
    realism: FaceRealism,
    facial_hair: str = "none",
    body_bias: str = "neutral",
    ears_visible: bool = True,
    look: str | None = None,
) -> AnatomySelection:
    """Select deterministic `base_seed`-stable combinatorial facial anatomy cues."""
    tier = realism.tier if realism.active else "standard"
    young = age is not None and age < ADULT_STRUCTURE_FROM_AGE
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

    # Brows and nose share the tier and age routing, with regional overrides for selected tables.
    if tier in ("standard", "ordinary"):
        brow_table = nose_table = tier
    elif tier == "distinctive":
        brow_table = "distinctive_youth" if young else "distinctive"
        nose_table = "distinctive_youth" if young else "distinctive_adult"
    else:
        brow_table = nose_table = (
            "characterful_adult_m"
            if (male and age is not None and not young)
            else "characterful_other"
        )
    regional = look in ("east asian", "southeast asian")
    b_tbl = _BROW_TABLES[brow_table]
    n_tbl = _NOSE_TABLES[nose_table]
    if regional:
        b_tbl = _EAST_ASIAN_BROW_TABLES.get(brow_table, b_tbl)
        n_tbl = _EAST_ASIAN_NOSE_TABLES.get(nose_table, n_tbl)
    b_key, b_txt = _pick_weighted(b_tbl, "zimage anat brows", base_seed)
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
        # Keep contour and brows anchored; deterministically rotate optional tail cues.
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
    age: int | None, *, poss: str, realistic: bool, skin_desc: str, mark_phrase: str = ""
) -> str:
    """Return `(age)`-appropriate natural skin and maturity sentence (zero premature youth aging)."""
    mark_tail = f", marked by {mark_phrase}" if mark_phrase else ""
    if age is None:
        return f"{poss} natural {skin_desc} skin shows fine pores{mark_tail}."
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
        "diffused_editorial",
        (
            "captured on an 85mm portrait lens with broad, softly diffused off-axis lighting across "
            "the face, gentle shadow modeling along the cheekbones, clean background separation, "
            "sharp optical focus on the eyes, and authentic documentary realism"
        ),
    ),
    (
        "directional_media_day",
        (
            "photographed on an 85mm portrait lens with clean, slightly angled directional studio "
            "lighting, subtle facial contour modeling, and unretouched real-world skin detail"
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


def ears_visible(base_cut: str) -> bool:
    """Whether the drawn cut leaves the ears visible for anatomical cues."""
    cut = BASE_CUTS[base_cut]
    return (
        cut.family in {"ponytail", "bun", "braid", "twintails", "fade", "swept back"}
        or base_cut in {"locs", "cornrows", "mullet", "side part", "afro", "twists"}
        or cut.shape.length < HairLength.EAR
    )


def documentary_descriptor(realism: FaceRealism, *, male: bool, age: int | None) -> str:
    """Round-2 plain-featured anchor, with rugged wording reserved for adult men."""
    if (
        realism.tier == "characterful"
        and male
        and age is not None
        and age >= ADULT_STRUCTURE_FROM_AGE
    ):
        return "rugged, plain-featured"
    if realism.tier in ("distinctive", "characterful"):
        return "plain-featured"
    return ""


def seamless_backdrop_sentence(backdrop: Backdrop) -> str:
    """Fill the entire image with the selected studio background."""
    return (
        "A seamless, uninterrupted "
        + backdrop_sentence(backdrop).removeprefix("A ")
        + " filling the entire frame"
    )
