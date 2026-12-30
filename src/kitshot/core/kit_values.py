"""Fixed kit vocabulary and selection from plain club-colour records."""

from __future__ import annotations

import colorsys
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

type KitSource = Literal["custom", "pack", "table", "game", "catalog", "bundled", "fallback"]
"""Where a kit came from: the user's My Club kit (`custom`, data/custom-kits.json),
an installed 2D home kit pack, config/kits.toml, FM27's own database (`game`),
the kit catalog (a probe report on this PC),
the bundled catalog, or the fallback kit."""

type RGB = tuple[int, int, int]

CROPS = ("face", "bust", "upper", "waist")
HELD_PROPS = frozenset({"notebook", "microphone", "clipboard", "smartphone", "portfolio"})
"""Handheld wardrobe props that occupy the hands for a shot."""
BAG_PROPS = frozenset({"messenger bag", "shoulder bag", "satchel"})
"""Carried on a strap: the bag shows from an upper-body crop down."""

_HIDDEN_PROPS = {
    "face": HELD_PROPS | BAG_PROPS | {"wristwatch"},
    "bust": BAG_PROPS | {"notebook", "clipboard", "portfolio", "wristwatch"},
    "upper": frozenset({"wristwatch"}),
    "waist": frozenset(),
}
_RAISED_HAND = frozenset(
    {
        "chest",
        "chin",
        "cheek",
        "hair_tuck",
        "adjust_glasses",
        "v",
        "thumbs_up",
        "salute",
        "gloves",
        "raised_fist",
        "wave",
        "collar",
    }
)


def validate_crop(crop: str) -> None:
    """Check the crop against the portrait clothing vocabulary."""
    if crop not in CROPS:
        raise ValueError(f"unknown portrait crop {crop!r}")


def prop_visible(prop: str, crop: str, *, agent: bool = False) -> bool:
    """Whether a wardrobe prop fits inside the given crop.

    An agent's standing upper-body composition reaches the waist, including the wrists.
    """
    validate_crop(crop)
    if agent and crop == "upper" and prop == "wristwatch":
        return True
    return prop not in _HIDDEN_PROPS[crop]


def gloves_in_crop(crop: str, gesture: str | None) -> bool:
    """A keeper's gloves fit a chest-up frame only when a hand is raised."""
    return crop in ("upper", "waist") or (crop == "bust" and gesture in _RAISED_HAND)


@dataclass(frozen=True, slots=True)
class Colour:
    words: str
    """Prompt word."""
    shirt_tags: frozenset[str]
    """Tagger tags for a shirt in this colour."""
    families: frozenset[str]
    """Broad colour families, to tell which backdrops would blend with it (shoot.py)."""


def _c(words: str, tags: tuple[str, ...], families: tuple[str, ...]) -> Colour:
    return Colour(words, frozenset(tags), frozenset(families))


COLOURS: dict[str, Colour] = {
    "red": _c("red", ("red shirt",), ("red",)),
    "claret": _c("dark red", ("red shirt",), ("red",)),
    "white": _c("white", ("white shirt",), ("white",)),
    "black": _c("black", ("black shirt",), ("black",)),
    "blue": _c("blue", ("blue shirt",), ("blue",)),
    "sky": _c("light blue", ("blue shirt",), ("blue",)),
    "navy": _c("navy blue", ("blue shirt",), ("blue",)),
    "yellow": _c("yellow", ("yellow shirt",), ("yellow",)),
    "amber": _c("orange", ("orange shirt", "yellow shirt"), ("orange", "yellow")),
    "orange": _c("orange", ("orange shirt",), ("orange",)),
    "green": _c("green", ("green shirt",), ("green",)),
    "purple": _c("purple", ("purple shirt",), ("purple",)),
    "grey": _c("grey", ("grey shirt",), ("grey",)),
    "pink": _c("pink", ("pink shirt",), ("pink",)),
}

# pattern -> how many shirt colours it takes (fewest, most). The first is always the body.
PATTERNS: dict[str, tuple[int, int]] = {
    "plain": (1, 1),
    "stripes": (2, 3),  # vertical; a third colour for three-colour stripes
    "hoops": (2, 2),  # horizontal
    "sleeves": (2, 2),  # body in the first colour, sleeves in the second
    "two-tone": (2, 2),  # halves or quarters
    "mixed": (2, 2),  # two colours, layout not known (the kit catalog's estimates)
    "pinstripes": (2, 2),  # thin vertical lines on the body
    "thin-hoops": (2, 2),  # thin horizontal lines on the body
    "checks": (2, 2),  # a checkerboard
    "centre-stripe": (2, 2),  # one wide vertical stripe down the middle
    "sash": (2, 3),  # a diagonal sash, in one or two colours
    "band": (2, 3),  # a band across the chest, in one or two colours
    "chevron": (2, 2),  # a V across the chest
    "cross": (2, 2),  # a cross on the front
}


def join_and(words: list[str]) -> str:
    """ "a", "a and b", "a, b and c"."""
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} and {words[-1]}"


def colour_run(words: list[str]) -> str:
    """ "a", "a and b", "a and b and c": several colours inside one comma-free tag."""
    return " and ".join(words)


KEEPER_COLOURS = ("green", "yellow", "orange", "purple")
"""A catalog club's goalkeeper wears the first of these unlike every home shirt colour."""


def families(colours: tuple[str, ...]) -> frozenset[str]:
    """The colour families of some kit colours."""
    return frozenset(f for c in colours for f in COLOURS[c].families)


KIT_ERROR_CODES = (
    "invalid",
    "keys",
    "shirt",
    "colour",
    "pattern",
    "count",
    "duplicate",
    "shorts",
)
"""Why a kit was refused, for the pages' wording (`club.kit_error.<code>`)."""


class KitError(ValueError):
    """A kit entry the vocabulary does not cover; `code` is one of KIT_ERROR_CODES."""

    def __init__(self, message: str, code: str = "invalid") -> None:
        super().__init__(message)
        self.code = code


# Region occupied by body_rgb, as seen in the front-facing shirt image.
TwoToneRegion = Literal[
    "left",
    "right",
    "top",
    "bottom",
    "upper-left",
    "upper-right",
    "lower-left",
    "lower-right",
    "quarters-upper-left",
    "quarters-upper-right",
]


@dataclass(frozen=True, slots=True)
class PackShirt:
    """Extracted 2D home-shirt metadata, using RGB and the fixed kit vocabulary.

    Pattern colours exclude the body colour. Optional details are unknown when absent.
    Shoulder stripes use the accent colour when known.
    """

    body_rgb: RGB
    pattern: str = "plain"
    pattern_rgbs: tuple[RGB, ...] = ()
    collar_rgb: RGB | None = None
    collar_shape: Literal["round", "v", "polo"] | None = None
    sleeve_rgb: RGB | None = None
    accent_rgb: RGB | None = None
    directional: bool = False
    shoulder_stripes: bool = False
    two_tone_region: TwoToneRegion | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True)
class Kit:
    shirt: tuple[str, ...]
    pattern: str = "plain"
    shorts: str | None = None
    trim: str | None = None
    """Collar colour."""
    gloves: str | None = None
    goalkeeper: bool = False
    game_shirt: GameShirt | None = field(default=None, compare=False, repr=False)
    """Original FM27 template and RGB slots, available for enriched prompts."""
    pack_shirt: PackShirt | None = field(default=None, repr=False)
    """Extracted home-shirt details, available for enriched prompts."""

    @property
    def game_pattern(self) -> str | None:
        """The source template's pattern, including patterns collapsed in the legacy kit."""
        if self.game_shirt is None:
            return None
        return SHIRT_STYLES.get(self.game_shirt.style, ("mixed", (1,)))[0]

    def words(
        self, *, headshot: bool = False, crop: str | None = None, gesture: str | None = None
    ) -> str:
        """Describe the visible match kit. Legacy callers select a headshot or full kit."""
        if crop is None:
            crop = "face" if headshot else "waist"
        validate_crop(crop)
        if self.goalkeeper:
            top = f"goalkeeper, {self.shirt_words()}, long sleeves"
            extra = self.gloves_words() if gloves_in_crop(crop, gesture) else ""
        else:
            top = f"{self.shirt_words()}, short sleeves"
            extra = self.shorts_words() if crop == "waist" else ""
        return f"{top}, {extra}" if extra else top

    def shirt_words(self, *, include_trim: bool = True) -> str:
        """The shirt alone: colours, pattern and optional trim."""
        c = [COLOURS[x].words for x in self.shirt]
        match self.pattern:
            case "plain":
                parts = [f"{c[0]} shirt"]
            case "stripes":
                parts = ["vertical-striped shirt", *(f"{colour} shirt" for colour in c)]
            case "hoops":
                parts = [f"{c[0]} and {c[1]} horizontal-striped shirt"]
            case "sleeves":
                parts = [f"{c[0]} shirt", f"{c[1]} sleeves"]
            case "two-tone":
                parts = [f"{c[0]} and {c[1]} two-tone shirt"]
            case "mixed":
                parts = [f"{c[0]} and {c[1]} shirt"]
            case "pinstripes":
                parts = ["pinstripe shirt", "pinstripe pattern", f"{c[0]} shirt", f"{c[1]} shirt"]
            case "thin-hoops":
                parts = [f"{c[0]} shirt", f"thin {c[1]} horizontal stripes"]
            case "checks":
                parts = [f"{c[0]} and {c[1]} checkered shirt"]
            case "centre-stripe":
                parts = [f"{c[0]} shirt", f"wide {c[1]} vertical stripe down the middle"]
            case "sash":
                parts = [f"{c[0]} shirt", f"{colour_run(c[1:])} diagonal sash"]
            case "band":
                parts = [f"{c[0]} shirt", f"{colour_run(c[1:])} band across the chest"]
            case "chevron":
                parts = [f"{c[0]} shirt", f"{c[1]} V-shaped band across the chest"]
            case "cross":
                parts = [f"{c[0]} shirt", f"{c[1]} cross on the chest"]
            case _:
                raise KitError(f"unknown pattern {self.pattern!r}")
        if include_trim and self.trim:
            parts.append(f"{COLOURS[self.trim].words} trim")
        return ", ".join(parts)

    def jacket_words(self) -> str:
        """The club track jacket in this kit's shirt colours (and trim)."""
        c = [COLOURS[x].words for x in self.shirt]
        if self.pattern == "sleeves":
            parts = [f"{c[0]} track jacket", f"{c[1]} sleeves"]
        else:  # stripes, hoops and the rest are not asked of a jacket: its colours are enough
            parts = [f"{colour_run(c)} track jacket"]
        if self.trim:
            parts.append(f"{COLOURS[self.trim].words} trim")
        return ", ".join(parts)

    def shorts_words(self) -> str:
        """The shorts, or nothing where they are not known."""
        return f"{COLOURS[self.shorts].words} shorts" if self.shorts else ""

    def gloves_words(self) -> str:
        return f"{COLOURS[self.gloves or 'black'].words} gloves"

    def colours(self) -> tuple[str, ...]:
        """Every colour of the shirt, collar and shorts, without repeats."""
        return tuple(dict.fromkeys(c for c in (*self.shirt, self.trim, self.shorts) if c))

    def shirt_tag_groups(self, garment: str = "shirt") -> tuple[frozenset[str], ...]:
        """One group per shirt colour; any tag in a group shows that colour was drawn.

        `garment` names what the colour is on: "jacket" gives "blue jacket" for "blue shirt".
        """
        groups = tuple(COLOURS[x].shirt_tags for x in dict.fromkeys(self.shirt))
        if garment == "shirt":
            return groups
        return tuple(frozenset(t.replace(" shirt", f" {garment}") for t in g) for g in groups)

    def rank_tags(self) -> dict[str, frozenset[str]]:
        """Ranking only: each shirt colour to the tags that show it was drawn."""
        return {f"shirt colour {i}": g for i, g in enumerate(self.shirt_tag_groups(), 1)}

    def signature(self) -> str:
        """Everything that changes how the kit is drawn, as stable text: stored with each
        picture so a changed My Club kit can tell which pictures show an older design."""
        role = "gk" if self.goalkeeper else "home"
        extra = f"gloves={self.gloves or ''}" if self.goalkeeper else f"shorts={self.shorts or ''}"
        signature = f"{role}|{'+'.join(self.shirt)}|{self.pattern}|trim={self.trim or ''}|{extra}"
        if self.pack_shirt is not None:
            signature += f"|pack={self.pack_shirt!r}"
            if self.pack_shirt.two_tone_region is not None:
                signature += f"|two-tone={self.pack_shirt.two_tone_region}"
        return signature

    def data(self) -> dict[str, Any]:
        """The kit as parse_kit reads it back (data/custom-kits.json)."""
        data: dict[str, Any] = {"shirt": list(self.shirt), "pattern": self.pattern}
        if self.trim:
            data["trim"] = self.trim
        if self.goalkeeper:
            if self.gloves:
                data["gloves"] = self.gloves
        elif self.shorts:
            data["shorts"] = self.shorts
        return data

    def describe(self) -> str:
        shirt = join_and(list(self.shirt))
        text = f"{shirt} {self.pattern}" if self.pattern not in ("plain", "mixed") else shirt
        if self.goalkeeper:
            return f"goalkeeper {text}"
        return f"{text}, {self.shorts} shorts" if self.shorts else text


@dataclass(frozen=True, slots=True)
class ClubKits:
    home: Kit
    goalkeeper: Kit

    def signatures(self) -> tuple[str, str]:
        """The home and goalkeeper kits' signatures (Kit.signature)."""
        return self.home.signature(), self.goalkeeper.signature()

    def data(self) -> dict[str, Any]:
        return {"home": self.home.data(), "goalkeeper": self.goalkeeper.data()}


@dataclass(frozen=True, slots=True)
class KitTable:
    clubs: Mapping[int, ClubKits]
    fallback: ClubKits
    game: Mapping[int, ClubKits] = field(default_factory=dict)
    """Clubs whose home shirt FM27's own database gives, by unique club ID (game_kits)."""
    catalog: Mapping[int, ClubKits] = field(default_factory=dict)
    """Clubs whose colours a probe report on this PC estimated, by unique club ID."""
    bundled: Mapping[int, ClubKits] = field(default_factory=dict)
    """Clubs whose colours the bundled catalog has, by unique club ID."""
    report_first: bool = False
    """The probe report is newer than the bundle, so its estimates come before the bundle's."""
    custom: Mapping[int, ClubKits] = field(default_factory=dict)
    """Clubs whose kits the user set on My Club (data/custom-kits.json): before all else."""
    packs: Mapping[int, Kit] = field(default_factory=dict)
    """Installed 2D pack home kits, by unique club ID."""

    def kit_for(self, club_id: int | None, goalkeeper: bool) -> tuple[Kit, KitSource]:
        """The kit to draw and where it came from: the user's custom kit, a home kit pack,
        the table, FM27's database, the catalog, the bundle or the fallback.

        Staff, goalkeeping coaches included, take the home kit: its colours dress them.
        """
        kits: ClubKits = self.fallback
        source: KitSource = "fallback"
        estimates: list[tuple[Mapping[int, ClubKits], KitSource]] = [
            (self.catalog, "catalog"),
            (self.bundled, "bundled"),
        ]
        if not self.report_first:
            estimates.reverse()
        if club_id is not None:
            if club_id in self.custom:
                custom = self.custom[club_id]
                return (custom.goalkeeper if goalkeeper else custom.home), "custom"
            if not goalkeeper and club_id in self.packs:
                return self.packs[club_id], "pack"
            sources: list[tuple[Mapping[int, ClubKits], KitSource]] = [
                (self.clubs, "table"),
                (self.game, "game"),
            ]
            for found, where in (*sources, *estimates):
                if club_id in found:
                    kits, source = found[club_id], where
                    break
        return (kits.goalkeeper if goalkeeper else kits.home), source

    def signature_for(self, club_id: int | None, goalkeeper: bool) -> str:
        """The signature of the kit kit_for gives."""
        return self.kit_for(club_id, goalkeeper)[0].signature()


def _colour(where: str, value: Any) -> str:
    if not isinstance(value, str) or value not in COLOURS:
        raise KitError(
            f"{where}: unknown colour {value!r}; use one of {', '.join(COLOURS)}", "colour"
        )
    return value


def parse_kit(
    where: str, data: Mapping[str, Any], *, goalkeeper: bool, shorts_required: bool = True
) -> Kit:
    """One kit. config/kits.toml requires the home kit's shorts; a My Club kit
    (`shorts_required=False`) may leave them unknown, as FM27's database does."""
    if not isinstance(data, Mapping):
        raise KitError(f"{where}: a kit is a table of keys", "keys")
    allowed = {"shirt", "pattern", "trim"} | ({"gloves"} if goalkeeper else {"shorts"})
    unknown = set(data) - allowed
    if unknown:
        raise KitError(f"{where}: unknown keys {sorted(unknown)}", "keys")
    shirt = data.get("shirt")
    if not isinstance(shirt, list) or not 1 <= len(shirt) <= 3:
        raise KitError(f"{where}: 'shirt' must list one to three colours", "shirt")
    shirt_t = tuple(_colour(f"{where}.shirt", x) for x in shirt)
    pattern = data.get("pattern", "plain")
    if not isinstance(pattern, str) or pattern not in PATTERNS:
        raise KitError(
            f"{where}: unknown pattern {pattern!r}; use one of {', '.join(PATTERNS)}", "pattern"
        )
    fewest, most = PATTERNS[pattern]
    if not fewest <= len(shirt_t) <= most:
        counts = {1: "one", 2: "two", 3: "three"}
        need = counts[fewest] if fewest == most else f"{counts[fewest]} or {counts[most]}"
        raise KitError(
            f"{where}: pattern {pattern!r} needs {need} shirt colour{'s' if most > 1 else ''}",
            "count",
        )
    if len(set(shirt_t)) < len(shirt_t):
        raise KitError(f"{where}: a shirt colour is listed twice", "duplicate")
    shorts = data.get("shorts")
    if not goalkeeper and shorts is None and shorts_required:
        raise KitError(f"{where}: 'shorts' is required", "shorts")
    return Kit(
        shirt=shirt_t,
        pattern=pattern,
        shorts=_colour(f"{where}.shorts", shorts) if shorts is not None else None,
        trim=_colour(f"{where}.trim", data["trim"]) if "trim" in data else None,
        gloves=_colour(f"{where}.gloves", data["gloves"]) if "gloves" in data else None,
        goalkeeper=goalkeeper,
    )


def _club_kits(where: str, data: Mapping[str, Any], *, shorts_required: bool = True) -> ClubKits:
    if not isinstance(data, Mapping):
        raise KitError(f"{where}: needs exactly 'home' and 'goalkeeper'", "keys")
    unknown = set(data) - {"home", "goalkeeper"}
    if unknown or "home" not in data or "goalkeeper" not in data:
        raise KitError(f"{where}: needs exactly 'home' and 'goalkeeper'", "keys")
    return ClubKits(
        home=parse_kit(
            f"{where}.home", data["home"], goalkeeper=False, shorts_required=shorts_required
        ),
        goalkeeper=parse_kit(f"{where}.goalkeeper", data["goalkeeper"], goalkeeper=True),
    )


def parse_custom_kit(data: Mapping[str, Any]) -> ClubKits:
    """One club's My Club kits: as config/kits.toml's, but the shorts may be unknown."""
    return _club_kits("custom kit", data, shorts_required=False)


def parse_kits(data: Mapping[str, Any]) -> KitTable:
    if "fallback" not in data:
        raise KitError("kits: a [fallback] kit is required")
    clubs: dict[int, ClubKits] = {}
    for key, value in data.get("clubs", {}).items():
        if not str(key).isdigit():
            raise KitError(f"clubs.{key}: club keys are the game's unique club IDs")
        clubs[int(key)] = _club_kits(f"clubs.{key}", value)
    return KitTable(clubs=clubs, fallback=_club_kits("fallback", data["fallback"]))


CUSTOM_KITS_FORMAT = 1


def parse_custom_kits(data: Mapping[str, Any]) -> dict[int, ClubKits]:
    """The user's My Club kits (data/custom-kits.json), by unique club ID."""
    if data.get("format") != CUSTOM_KITS_FORMAT:
        raise KitError(f"custom kits: format {data.get('format')!r}, not {CUSTOM_KITS_FORMAT}")
    clubs_data = data.get("clubs", {})
    if not isinstance(clubs_data, Mapping):
        raise KitError("custom kits: 'clubs' is not a table")
    clubs: dict[int, ClubKits] = {}
    for key, value in clubs_data.items():
        if not str(key).isdigit():
            raise KitError(f"custom kits: club {key}: keys are the game's unique club IDs")
        clubs[int(key)] = _club_kits(f"custom kits: club {key}", value, shorts_required=False)
    return clubs


def custom_kits_data(clubs: Mapping[int, ClubKits]) -> dict[str, Any]:
    """What parse_custom_kits reads back."""
    return {
        "format": CUSTOM_KITS_FORMAT,
        "clubs": {str(club): kits.data() for club, kits in sorted(clubs.items())},
    }


def keeper_colour(home: Kit) -> str:
    """A goalkeeper colour unlike the home shirt's, for a club whose keeper kit is unknown."""
    taken = families((*home.shirt, *((home.trim,) if home.trim else ())))
    for colour in KEEPER_COLOURS:
        if not COLOURS[colour].families & taken:
            return colour
    return KEEPER_COLOURS[0]


def estimated_kits(primary: Any, secondary: Any = None) -> ClubKits | None:
    """Kits from estimated home-shirt colour names; None if the first is not a known colour.

    Only the broad colour names are used, never measured RGB values. A second colour makes a
    "mixed" shirt: an estimate does not say how the colours are laid out.
    """
    if primary not in COLOURS:
        return None
    if secondary in COLOURS and secondary != primary:
        home = Kit(shirt=(primary, secondary), pattern="mixed")
    else:
        home = Kit(shirt=(primary,))
    return ClubKits(home=home, goalkeeper=Kit(shirt=(keeper_colour(home),), goalkeeper=True))


# --- FM27's own kits (datasource/game_kits.py reads them from the game's database) ----------


_FINE_SHADES = {
    "red": "crimson",
    "claret": "claret burgundy",
    "white": "ivory white",
    "black": "jet black",
    "blue": "royal blue",
    "sky": "sky blue",
    "navy": "midnight navy",
    "yellow": "bright yellow",
    "amber": "amber gold",
    "orange": "vivid orange",
    "green": "emerald green",
    "purple": "deep purple",
    "grey": "slate grey",
    "pink": "rose pink",
}


def fine_shade_name(rgb: RGB | None, canonical_colour: str) -> str:
    """An enriched textile colour phrase, derived from RGB when available.

    HSV thresholds are independent of the legacy colour buckets. Without RGB,
    use a fixed descriptor for the canonical kit colour.
    """
    if rgb is None:
        return _FINE_SHADES[canonical_colour]
    r, g, b = (channel / 255 for channel in rgb)
    hue, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = hue * 360
    chroma = max(r, g, b) - min(r, g, b)
    if v < 0.17:
        return "jet black"
    if v >= 0.85 and s < 0.30 and 25 <= h < 70 and r > b:
        return "cream" if s >= 0.12 else "ivory white"
    if s < 0.15 or (chroma < 0.16 and s < 0.30):
        if v >= 0.85:
            return "bright white"
        if v >= 0.65:
            return "silver grey"
        return "charcoal" if v < 0.35 else "slate grey"
    if h < 15 or h >= 330:
        if v < 0.50:
            return "claret burgundy"
        if v >= 0.75:
            if s < 0.65:
                return "rose pink"
            if 330 <= h < 345 and s < 0.80:
                return "magenta pink"
        return "crimson" if h >= 330 or v < 0.85 else "scarlet red"
    if h < 45:
        if v < 0.55:
            return "rust orange"
        return "amber gold" if h >= 32 else "vivid orange"
    if h < 70:
        if v < 0.70:
            return "mustard gold"
        return "golden yellow" if h < 48 else "bright yellow"
    if h < 170:
        if v < 0.50:
            return "forest green"
        if s < 0.50 and v >= 0.75:
            return "mint green"
        if h < 100:
            return "lime green"
        return "bright green" if h < 125 and s >= 0.75 and v >= 0.85 else "emerald green"
    if h < 190:
        return "teal" if v < 0.75 else "turquoise"
    if h < 255:
        if v < 0.55:
            return "midnight navy"
        if (
            (h < 200 and v >= 0.60)
            or (h < 215 and s < 0.70 and v >= 0.85)
            or (s < 0.60 and v >= 0.75)
        ):
            return "sky blue"
        return "royal blue"
    if h < 300:
        return "lavender" if s < 0.50 and v >= 0.75 else "deep purple"
    if v < 0.55:
        return "claret burgundy" if h >= 325 else "plum purple"
    return "rose pink" if s < 0.60 else "magenta pink"


def colour_name(rgb: RGB) -> str:
    """The vocabulary colour closest to one of FM27's kit colours (0-255 per channel).

    Rules on hue, saturation and brightness, tuned on the database's flat colours (research.md,
    "FM27's kits"): near-greys by brightness; then by hue, with dark reds as claret, light
    reds as pink, dark blues as navy and light or cyan blues as sky; cream counts as white.
    """
    r, g, b = (c / 255 for c in rgb)
    hue, s, v = colorsys.rgb_to_hsv(r, g, b)
    h = hue * 360
    chroma = max(r, g, b) - min(r, g, b)
    if v < 0.17:
        return "black"
    if s < 0.15 or (chroma < 0.16 and s < 0.3):
        return "white" if v >= 0.80 else "black" if v < 0.30 else "grey"
    if h >= 330 or h < 15:
        if v > 0.75 and (s < 0.65 or (330 <= h <= 345 and s < 0.8)):
            return "pink"  # light, or a bright magenta red
        return "claret" if v < 0.5 else "red"
    if h < 70 and s < 0.3 and v > 0.85:
        return "white"  # cream
    if h < 40:
        if v < 0.5:
            return "claret" if h < 25 else "grey"
        return "orange" if h < 32 else "amber"
    if h < 70:
        if s < 0.5:
            return "amber" if v > 0.55 else "grey"
        return "amber" if h < 47 else "yellow"
    if h < 170:
        return "green"
    if h < 255:
        if v < 0.47:
            return "navy"
        if (h < 200 and v > 0.6) or (h < 215 and s < 0.7 and v > 0.85) or (s < 0.55 and v > 0.75):
            return "sky"
        return "blue"
    if h < 290:
        return "purple" if s >= 0.35 else "grey"
    return "pink" if v > 0.75 else "purple"


@dataclass(frozen=True, slots=True)
class GameShirt:
    """One shirt of FM27's database: its style (the game's shirt template) and its three
    colour slots. Slot 2 is the body; slot 1 the template's pattern or trim; slot 3 a second
    pattern colour or trim (research.md, "FM27's kits")."""

    style: int
    colours: tuple[RGB, RGB, RGB]


SHIRT_STYLES: dict[int, tuple[str, tuple[int, ...]]] = {
    # style: (pattern, the colour slots after the body). For "plain" retain the legacy trim slot.
    # Checked against the clubs that wear each one (research.md, "FM27's kits").
    1: ("plain", (1,)),
    10: ("plain", (1,)),  # side panels: the colour on the edges only
    25: ("plain", (1,)),  # thin edging
    35: ("plain", (1,)),  # a V below the neck
    36: ("plain", (1,)),  # shoulder and sleeve seams
    2: ("sleeves", (1,)),
    3: ("stripes", (1,)),
    11: ("stripes", (1,)),  # two wide panels
    37: ("stripes", (1,)),
    48: ("stripes", (1,)),
    53: ("stripes", (1,)),  # two panels apart
    56: ("stripes", (1,)),
    24: ("stripes", (1, 3)),  # two bands side by side in the middle
    41: ("stripes", (1, 3)),
    4: ("hoops", (1,)),
    13: ("hoops", (1,)),
    49: ("hoops", (1,)),
    5: ("two-tone", (1,)),  # halves
    6: ("two-tone", (1,)),  # quarters
    7: ("checks", (1,)),
    8: ("sash", (1,)),
    38: ("sash", (1, 3)),
    9: ("centre-stripe", (1,)),
    12: ("pinstripes", (1,)),
    14: ("thin-hoops", (1,)),
    15: ("band", (1,)),
    21: ("band", (1, 3)),
    30: ("band", (1, 3)),
    29: ("chevron", (1,)),
    45: ("cross", (1,)),
    # Wide central panel
    16: ("centre-stripe", (1,)),
    # Offset single panels
    17: ("centre-stripe", (1,)),
    18: ("centre-stripe", (1,)),
    # Single contrasting raglan sleeve
    26: ("sleeves", (1,)),
    27: ("sleeves", (1,)),
    # Shoulder yokes, chest chevrons and lower bands use the legacy band vocabulary.
    34: ("band", (1,)),
    40: ("band", (1, 3)),
    50: ("band", (1, 3)),
    52: ("band", (1, 3)),
    54: ("band", (1, 3)),
    42: ("stripes", (1, 3)),  # flanking side stripes and split sleeves
    55: ("pinstripes", (1,)),  # paired vertical pinstripes
    # Horizontal or diagonal halves
    19: ("two-tone", (1,)),
    28: ("two-tone", (1,)),
    43: ("two-tone", (1,)),
    # Reverse diagonal
    20: ("sash", (1,)),
    # Two-colour reverse diagonal
    39: ("sash", (1, 3)),
    # Paired vertical bands
    22: ("stripes", (1, 3)),
    23: ("stripes", (1, 3)),
    31: ("stripes", (1, 3)),
    32: ("stripes", (1, 3)),
    33: ("stripes", (1, 3)),
    # Alternating horizontal bands
    44: ("hoops", (1,)),
    51: ("hoops", (1,)),
    # Offset crosses
    46: ("cross", (1,)),
    47: ("cross", (1,)),
}
"""FM27's shirt styles whose look is known. Any other style is drawn as its body colour and
slot 1 without a layout ("mixed"), as the kit catalog's estimates are."""


PLAIN_ACCENT_PLACEMENTS: dict[int, str] = {
    1: "subtle trim details",
    10: "side panels",
    25: "thin shoulder stripes",
    35: "V-insert below the neck",
    36: "shoulder-seam piping",
}
"""Slot 1 accent geometry for enriched prompts on the legacy plain templates."""


def game_plain_accent(shirt: GameShirt) -> tuple[str, str] | None:
    """The visible slot 1 accent's placement and fine shade on a plain template."""
    placement = PLAIN_ACCENT_PLACEMENTS.get(shirt.style)
    if placement is None:
        return None
    accent, body, _ = shirt.colours
    shade = fine_shade_name(accent, colour_name(accent))
    if shade == fine_shade_name(body, colour_name(body)):
        return None
    return placement, shade


def game_collar_slot(shirt: GameShirt) -> int | None:
    """The enriched collar colour slot, or None when all slots belong to the pattern."""
    _, slots = SHIRT_STYLES.get(shirt.style, ("mixed", (1,)))
    if 3 in slots:
        return None
    if shirt.style in (10, 36):
        return 2
    if shirt.style in (1, 25) and shirt.colours[2] == shirt.colours[1]:
        return 1
    return 3


def game_home_kit(shirt: GameShirt) -> Kit:
    """The home kit for a shirt of FM27's database. Colours that read as the body's (the same
    prompt word: amber and orange, say) are left out, so a pattern in the body's own shade
    becomes a plain shirt; shorts are unknown."""
    body = colour_name(shirt.colours[1])
    pattern, slots = SHIRT_STYLES.get(shirt.style, ("mixed", (1,)))
    words = {COLOURS[body].words}
    others = []
    for slot in slots:
        name = colour_name(shirt.colours[slot - 1])
        if COLOURS[name].words not in words:
            words.add(COLOURS[name].words)
            others.append(name)
    if pattern == "plain":
        return Kit(shirt=(body,), trim=others[0] if others else None, game_shirt=shirt)
    if not others:
        return Kit(shirt=(body,), game_shirt=shirt)
    most = PATTERNS[pattern][1]
    return Kit(shirt=(body, *others[: most - 1]), pattern=pattern, game_shirt=shirt)


def game_kits(home: GameShirt, keeper: GameShirt | None) -> ClubKits:
    """A club's kits from FM27's database: the home shirt, and the goalkeeper's shirt colour
    (its body) where the database gives one, else a colour unlike the home shirt's."""
    kit = game_home_kit(home)
    if keeper is not None:
        gk = colour_name(keeper.colours[1])
    elif home.style in (22, 23, 31, 32, 33, 39, 40, 42, 50, 52, 54):
        # Before their expanded mappings these templates used only the body and slot 1. A new
        # third colour must not invalidate the inferred goalkeeper portrait.
        gk = keeper_colour(game_home_kit(GameShirt(0, home.colours)))
    else:
        gk = keeper_colour(kit)
    return ClubKits(home=kit, goalkeeper=Kit(shirt=(gk,), goalkeeper=True, game_shirt=keeper))
