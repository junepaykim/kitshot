"""Deterministic character sheets and fixed trait/pose vocabulary (spec section 4).

Choices are hashed separately by career, player ID, sheet version and field, so adding a
field leaves existing choices unchanged. Confidence in the drawn traits, including hair and
eye colour, ranks passing candidates.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Collection, Iterable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import TYPE_CHECKING

from kitshot.core.body import DEFAULT_BODY, BodyThresholds, build_class, height_class
from kitshot.core.fm_palette import fm_hair_family, fm_skin_code
from kitshot.core.hair_catalog import (
    BASE_CUTS,
    HairLength,
    legacy_fringe,
    legacy_hair_style,
    legacy_ornament,
)
from kitshot.core.records import Personality
from kitshot.core.swatch import (
    PALETTE_REVISION,
    hair_swatch,
    sample_hair_swatch,
    skin_key,
    skin_shade,
    skin_swatch,
    swatch_by_id,
)

if TYPE_CHECKING:
    from kitshot.core.man_traits import Look, ManSheet


@dataclass(frozen=True, slots=True)
class Option:
    words: str
    """Prompt words; empty adds nothing to the prompt."""
    weight: int = 1
    tags: frozenset[str] = frozenset()
    """Tagger tags that show the option was drawn; any one of them counts."""


def _o(words: str, weight: int = 1, *tags: str) -> Option:
    return Option(words, weight, frozenset(tags))


# Natural colours are weighted above anime colours; tag aliases match observed tagger output.
HAIR_COLOUR = {
    "black": _o("black hair", 3, "black hair"),
    "brown": _o("brown hair", 3, "brown hair", "light brown hair"),
    "blonde": _o("blonde hair", 2, "blonde hair"),
    "red": _o("red hair", 1, "red hair"),
    "silver": _o("silver hair", 1, "grey hair", "white hair"),
    "pink": _o("pink hair", 1, "pink hair"),
    "blue": _o("blue hair", 1, "blue hair", "light blue hair"),
}
MANAGER_HAIR_COLOUR = {
    name: replace(HAIR_COLOUR[name], weight=weight)
    for name, weight in {
        "black": 35,
        "brown": 30,
        "blonde": 15,
        "red": 7,
        "silver": 11,
        "pink": 1,
        "blue": 1,
    }.items()
}
EYE_COLOUR = {
    "brown": _o("brown eyes", 3, "brown eyes"),
    "blue": _o("blue eyes", 2, "blue eyes", "aqua eyes"),
    "green": _o("green eyes", 2, "green eyes"),
    "amber": _o("amber eyes, yellow eyes", 1, "yellow eyes", "orange eyes"),
    "violet": _o("purple eyes", 1, "purple eyes"),
}
HAIR_STYLE = {
    "long": _o("long hair, straight hair", 1, "long hair"),
    "ponytail": _o("ponytail", 1, "ponytail"),
    "twintails": _o("twintails", 1, "twintails"),
    "bob": _o("bob cut", 1, "bob cut"),
    "short": _o("short hair", 1, "short hair"),
    "braid": _o("braid", 1, "braid", "single braid"),
}
FRINGE = {
    "blunt": _o("blunt bangs", 1, "blunt bangs"),
    "parted": _o("parted bangs", 1, "parted bangs"),
    "swept": _o("swept bangs", 1, "swept bangs"),
}
EYE_SHAPE = {
    "gentle": _o("tareme", 1, "tareme"),
    "sharp": _o("tsurime", 1, "tsurime"),
    "round": _o("", 1),
}
SKIN = {
    "fair": _o("pale skin", 1),
    "light": _o("", 1),
    "tan": _o("tan", 1),
    "dark": _o("dark skin, dark-skinned female", 1),
}
ACCESSORY = {
    "none": _o("", 4),
    "hairband": _o("hairband", 1, "hairband"),
    "ribbon": _o("hair ribbon", 1, "hair ribbon"),
    "clip": _o("hairclip", 1, "hairclip"),
    "glasses": _o("glasses", 1, "glasses"),
}
MARK = {
    "none": _o("", 4),
    "freckles": _o("freckles", 1, "freckles"),
    "mole": _o("mole under eye", 1, "mole under eye"),
}
EXPRESSION = {
    "cheerful": _o("smile, open mouth", 1, "smile"),
    "serious": _o("serious, closed mouth", 1, "serious"),
    "shy": _o("shy, light blush, closed mouth", 1, "blush"),
    "confident": _o("confident, smirk", 1, "smirk"),
}

# Poses are drawn per picture, not stored in the sheet. Neutral media-day poses only: this
# library is part of the content rule (spec section 3) and has no setting.
POSE = {
    "crossed": _o("crossed arms", 1, "crossed arms"),
    "hips": _o("hands on own hips", 1, "hands on own hips"),
    "ball": _o("holding ball, soccer ball", 1, "holding ball"),
    "behind": _o("arms behind back", 1, "arms behind back"),
    "thumb": _o("thumbs up", 1, "thumbs up"),
    "v": _o("v", 1, "v"),
}

# Sampled sheet fields, in prompt order.
FIELDS: dict[str, Mapping[str, Option]] = {
    "hair_colour": HAIR_COLOUR,
    "hair_style": HAIR_STYLE,
    "fringe": FRINGE,
    "eye_colour": EYE_COLOUR,
    "eye_shape": EYE_SHAPE,
    "skin": SKIN,
    "accessory": ACCESSORY,
    "mark": MARK,
    "expression": EXPRESSION,
}


_SKIN_WORDS = {
    "fair": "pale skin",
    "light": "",
    "tan": "tan",
    "dark": "dark skin, dark-skinned female",
}


def skin_words(skin: str) -> str:
    """Prompt words for a skin tone."""
    return _SKIN_WORDS[skin]


# Prompt and tagger vocabulary for the height and build classes.

HEIGHT = {
    "short": _o("petite", 1, "petite"),
    "average": _o("", 1),
    "tall": _o("tall female", 1, "tall female"),
}
BUILD = {
    "slim": _o("skinny", 1, "skinny"),
    "average": _o("", 1),
    "muscular": _o("muscular female", 1, "muscular female", "muscular"),
}


# Personality weights expression only. Cut-offs approximate the outer tenths of men's
# players; attributes with no matching expression intentionally have no lean.


@dataclass(frozen=True, slots=True)
class Lean:
    attribute: str
    """A field of Personality."""
    high: bool
    """True: notable at `cut` or above; False: at `cut` or below."""
    cut: int
    expression: str
    """The expression this end of the attribute makes more likely."""

    def applies(self, personality: Personality) -> bool:
        value = getattr(personality, self.attribute)
        return value >= self.cut if self.high else value <= self.cut

    def describe(self) -> str:
        return f"{'high' if self.high else 'low'} {self.attribute}"


LEANS = (
    Lean("pressure", True, 14, "confident"),
    Lean("pressure", False, 8, "shy"),
    Lean("ambition", True, 15, "confident"),
    Lean("controversy", True, 10, "confident"),
    Lean("professionalism", True, 16, "serious"),
    Lean("professionalism", False, 9, "cheerful"),
    Lean("temperament", True, 19, "serious"),
    Lean("adaptability", True, 19, "cheerful"),
    Lean("adaptability", False, 7, "shy"),
    Lean("sportsmanship", True, 14, "cheerful"),
)


@dataclass(frozen=True, slots=True)
class ExpressionLean(Lean):
    secondary: str


LEANS_V2 = (
    ExpressionLean("pressure", True, 14, "confident smile", "composed"),
    ExpressionLean("pressure", False, 8, "closed mouth", "composed"),
    ExpressionLean("ambition", True, 15, "determined", "focused"),
    ExpressionLean("controversy", True, 10, "wry smile", "smirk"),
    ExpressionLean("professionalism", True, 16, "focused", "stoic"),
    ExpressionLean("professionalism", False, 9, "playful", "smirk"),
    ExpressionLean("temperament", True, 19, "composed", "expressionless"),
    ExpressionLean("adaptability", True, 19, "light smile", "playful"),
    ExpressionLean("adaptability", False, 7, "stoic", "closed mouth"),
    ExpressionLean("sportsmanship", True, 14, "gentle smile", "light smile"),
)


def lean_matches_expression(lean: Lean, expression: str) -> bool:
    return expression == lean.expression or (
        isinstance(lean, ExpressionLean) and expression == lean.secondary
    )


DEFAULT_PERSONALITY_WEIGHT = 2
"""Settings `personality.weight`."""


def personality_leans(
    personality: Personality | None, *, appearance_schema: int = 1
) -> tuple[Lean, ...]:
    """The leans a player's personality reaches, in LEANS order; none without one."""
    if personality is None:
        return ()
    rules = LEANS_V2 if appearance_schema == 2 else LEANS
    return tuple(lean for lean in rules if lean.applies(personality))


def weighted(
    table: Mapping[str, Option], favoured: Iterable[str], weight: int
) -> Mapping[str, Option]:
    """`table` with each option's weight times (1 + weight x the times it is favoured).

    With nothing favoured, or a weight of 0, the table itself comes back, so the draw is
    exactly what it would be without a personality.
    """
    hits = Counter(favoured)
    if not hits or weight == 0:
        return table
    return {
        name: replace(option, weight=option.weight * (1 + weight * hits[name]))
        for name, option in table.items()
    }


# `my_club.round_eyes` adjusts prompts only; the stored eye shape remains unchanged.


def eyes_drawn_round(eye_shape: str, base_seed: int, share: float) -> bool:
    """Whether a sheet's sharp eyes are drawn round at my club.

    Seeded by the sheet's base seed alone, so all of a player's pictures agree. Raising
    `share` only adds players: whoever is drawn round at 0.2 is also drawn round at 0.3.
    """
    if eye_shape not in ("sharp", "tsurime") or share <= 0:
        return False
    return int.from_bytes(_digest("round eyes", base_seed)[:8], "big") < share * 2**64


TRAIT_TABLES: dict[str, Mapping[str, Option]] = {**FIELDS, "height": HEIGHT, "build": BUILD}

# Traits that `my_club.banned_traits` may name: accessories, marks, and the height and
# build classes that add words (e.g. "muscular", banned at my club by default).
BANNABLE: dict[str, Option] = {
    name: option
    for table in (ACCESSORY, MARK, HEIGHT, BUILD)
    for name, option in table.items()
    if option.words
}


def _digest(*parts: object) -> bytes:
    text = "\x1f".join(str(p) for p in ("facegen", *parts))
    return hashlib.sha256(text.encode()).digest()


def derive_seed(*parts: object) -> int:
    """A 32-bit seed from the given parts. Same parts, same seed, on any machine."""
    return int.from_bytes(_digest(*parts)[:4], "big")


def pick(options: Mapping[str, Option], *parts: object) -> str:
    """A weighted choice seeded by `parts`."""
    total = sum(o.weight for o in options.values())
    point = int.from_bytes(_digest(*parts)[:8], "big") % total
    for name, option in options.items():
        point -= option.weight
        if point < 0:
            return name
    raise AssertionError("unreachable")


@dataclass(frozen=True, slots=True)
class FaceWords:
    """An illustration tag and prose descriptions for both visual treatments."""

    tag: str
    illustration: str
    photo: str


# Grounded substitutes keep ordinary round pupils and identifiable human iris colours.
EYE_COLORS_V2 = {
    "brown": FaceWords("brown eyes", "warm brown", "warm brown"),
    "dark brown": FaceWords("brown eyes", "deep brown", "deep brown"),
    "blue": FaceWords("blue eyes", "clear blue", "blue"),
    "green": FaceWords("green eyes", "leaf green", "green"),
    "amber": FaceWords("amber eyes", "coppery amber", "coppery amber"),
    "grey": FaceWords("grey eyes", "cool slate grey", "slate grey"),
    "aqua": FaceWords("aqua eyes", "clear turquoise", "pale blue-green"),
    "purple": FaceWords("purple eyes", "violet", "grey with a violet undertone"),
    "red": FaceWords("red eyes", "ruby red", "warm reddish brown"),
    "pink": FaceWords("pink eyes", "rose pink", "hazel with a copper undertone"),
    "golden": FaceWords("yellow eyes", "golden yellow", "honey gold"),
}
# Reserve visibly different hues for a two-eye identity, even on a photographic target.
_GROUNDED_HUES = {
    "brown": "brown",
    "dark brown": "brown",
    "red": "brown",
    "blue": "blue",
    "aqua": "blue",
    "green": "green",
    "grey": "grey",
    "purple": "grey",
    "amber": "amber",
    "golden": "amber",
    "pink": "amber",
}
EYE_SHAPES_V2 = {
    "round": FaceWords("round eyes", "softly rounded eye openings", "naturally rounded eyes"),
    "tareme": FaceWords("tareme", "gently downturned eyes", "slightly downturned outer corners"),
    "tsurime": FaceWords("tsurime", "upturned eyes", "outer corners angled gently upward"),
    "half-closed": FaceWords(
        "half-closed eyes", "relaxed half-lidded eyes", "naturally heavy lids"
    ),
    "jitome": FaceWords(
        "jitome", "level low-set upper lids", "a level gaze beneath low upper lids"
    ),
}
EYE_EFFECTS_V2 = {
    "plain": FaceWords("normal eyes", "evenly coloured irises", "evenly coloured irises"),
    "sanpaku": FaceWords(
        "sanpaku", "white showing beneath each iris", "a sliver of white below the irises"
    ),
    "gradient": FaceWords(
        "gradient eyes", "irises shaded from light to dark", "a subtle tonal gradient in each iris"
    ),
    "heterochromia": FaceWords(
        "heterochromia", "two differently coloured eyes", "naturally different iris colours"
    ),
    "slit": FaceWords("slit pupils", "slender vertical pupils", "ordinary round pupils"),
    "ringed": FaceWords(
        "ringed eyes", "concentric iris rings", "subtle limbal rings around round pupils"
    ),
}
EXPRESSION_V2 = {
    "composed": FaceWords("calm", "a composed expression", "a calm, composed expression"),
    "closed mouth": FaceWords("closed mouth", "gently closed lips", "the lips resting together"),
    "light smile": FaceWords("light smile", "a slight smile", "a faint smile"),
    "gentle smile": FaceWords("gentle smile", "a gentle smile", "a soft, gentle smile"),
    "smirk": FaceWords("smirk", "a slight smirk", "one corner of the mouth lifted"),
    "stoic": FaceWords("serious", "a stoic expression", "a steady, stoic expression"),
    "expressionless": FaceWords(
        "expressionless", "an impassive expression", "a neutral, still expression"
    ),
    "focused": FaceWords("serious", "a focused expression", "an intent, focused expression"),
    "determined": FaceWords("determined", "a determined expression", "a look of determination"),
    "playful": FaceWords("playful", "a playful smile", "an amused, playful expression"),
    "confident smile": FaceWords("confident smile", "a confident smile", "a self-assured smile"),
    "wry smile": FaceWords("wry smile", "a wry smile", "a wry, uneven smile"),
    "wink": FaceWords("one eye closed", "a wink", "a brief, playful wink"),
}
_QUIET_EXPRESSIONS = (
    "composed",
    "closed mouth",
    "light smile",
    "gentle smile",
    "smirk",
    "stoic",
    "expressionless",
    "focused",
)
_LEGACY_EXPRESSIONS = {
    "composed": "serious",
    "closed mouth": "serious",
    "light smile": "shy",
    "gentle smile": "shy",
    "smirk": "confident",
    "stoic": "serious",
    "expressionless": "serious",
    "focused": "serious",
    "determined": "serious",
    "playful": "cheerful",
    "confident smile": "confident",
    "wry smile": "confident",
    "wink": "cheerful",
}


def _weights(weights: Mapping[str, int]) -> dict[str, Option]:
    return {name: Option("", weight) for name, weight in weights.items()}


_COLORS_BY_MODE = {
    "faithful": _weights(
        {"brown": 3, "dark brown": 2, "blue": 2, "green": 2, "amber": 1, "grey": 1}
    ),
    "stylized": _weights(
        {
            "brown": 17,
            "dark brown": 13,
            "blue": 13,
            "green": 12,
            "amber": 10,
            "grey": 10,
            "aqua": 11,
            "purple": 9,
            "red": 3,
            "pink": 2,
        }
    ),
    "free": dict.fromkeys(EYE_COLORS_V2, Option("")),
}
_SHAPES_BY_MODE = {
    "faithful": _weights({"round": 3, "tareme": 3, "tsurime": 3, "half-closed": 1}),
    "stylized": _weights({"round": 3, "tareme": 3, "tsurime": 3, "half-closed": 2, "jitome": 2}),
    "free": _weights({"round": 2, "tareme": 3, "tsurime": 3, "half-closed": 2, "jitome": 3}),
}
# Units are parts per thousand of all sheets. Heterochromia takes its
# full share before the remaining sheets are split by pupil shape, so each pupil table
# totals 1000 less heterochromia. Heterochromia was cut to a rare accent (FEAT-022).
_IRIS_OPTIONS = {
    "faithful": _weights({"plain": 1000}),
    "stylized": _weights({"plain": 878, "gradient": 120, "heterochromia": 2}),
    "free": _weights({"plain": 792, "gradient": 200, "heterochromia": 8}),
}
_PUPIL_OPTIONS = {
    "faithful": _weights({"plain": 1000}),
    "stylized": _weights({"plain": 988, "slit": 5, "ringed": 5}),
    "free": _weights({"plain": 932, "slit": 30, "ringed": 30}),
}
_SANPAKU_PERCENT = {"faithful": 0, "stylized": 2, "free": 4}

_EXPRESSION_OPTIONS = {name: Option("", 1 if name == "wink" else 16) for name in EXPRESSION_V2}
_QUIET_OPTIONS = {name: _EXPRESSION_OPTIONS[name] for name in _QUIET_EXPRESSIONS}
_TWO_EYE_OPTIONS = {name: option for name, option in _EXPRESSION_OPTIONS.items() if name != "wink"}


def _sample_expression(
    key: tuple[object, ...],
    shape: str,
    both_eyes: bool,
    personality: Personality | None,
    personality_weight: int,
) -> str:
    if shape in ("jitome", "half-closed"):
        expressions = _QUIET_OPTIONS
    elif both_eyes:
        expressions = _TWO_EYE_OPTIONS
    else:
        expressions = _EXPRESSION_OPTIONS
    favoured = (
        name
        for lean in LEANS_V2
        if personality and lean.applies(personality)
        for name in (lean.expression, lean.secondary)
        if name in expressions
    )
    return pick(weighted(expressions, favoured, personality_weight), *key, "expression")


@dataclass(frozen=True, slots=True, kw_only=True)
class EyeAppearance:
    eye_primary: str
    eye_secondary: str | None = None
    eye_shape: str
    sanpaku: bool
    iris_effect: str
    pupil_shape: str
    expression: str
    eye_intensity: str | None = None

    @property
    def both_eyes_visible(self) -> bool:
        return self.sanpaku or self.iris_effect != "plain" or self.pupil_shape != "plain"

    @property
    def legacy_expression(self) -> str:
        return _LEGACY_EXPRESSIONS[self.expression]

    @property
    def legacy_eye_shape(self) -> str:
        return {"tsurime": "sharp", "tareme": "gentle"}.get(self.eye_shape, "round")

    def iris_words(self, *, photo: bool) -> str:
        """A complete sentence; heterochromia always assigns primary to the subject's left."""

        def colour(name: str) -> str:
            words = EYE_COLORS_V2[name]
            return words.photo if photo else words.illustration

        if self.eye_secondary is not None:
            return f"The left iris is {colour(self.eye_primary)} and the right is {colour(self.eye_secondary)}."
        words = colour(self.eye_primary)
        if self.eye_intensity:
            return f"The irises are {words}, with {self.eye_intensity} pigmentation."
        return f"The irises are {words}."


def sample_eyes(
    base_seed: int,
    mode: str,
    *,
    male: bool = False,
    eye_prior: Mapping[str, int] | None = None,
    round_eyes: float = 0.0,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
) -> EyeAppearance:
    """Resolve eye overlays, shape adjustment and masked expression before the fringe."""
    key = ("appearance eyes", base_seed, mode, male)
    colors = _COLORS_BY_MODE[mode]
    if eye_prior and mode != "free":
        # Among natural eyes retain this look's grounded proportions. In
        # stylized mode the extra hues still have their full 25% allocation.
        natural: Counter[str] = Counter()
        for color, weight in eye_prior.items():
            natural["amber" if color == "hazel" else color] += weight
        if mode == "stylized":
            extra = {k: v.weight for k, v in colors.items() if k not in _COLORS_BY_MODE["faithful"]}
            grounded_mass = sum(v.weight for v in colors.values()) - sum(extra.values())
            total_prior = natural.total()
            colors = _weights(
                {k: w * grounded_mass for k, w in natural.items()}
                | {k: w * total_prior for k, w in extra.items()}
            )
        else:
            colors = _weights(natural)
    primary = pick(colors, *key, "primary")
    shape = pick(_SHAPES_BY_MODE[mode], *key, "shape")
    if eyes_drawn_round(shape, base_seed, round_eyes):
        shape = "round"
    sanpaku = (
        shape in ("tsurime", "jitome")
        and derive_seed(*key, "sanpaku") % 100 < _SANPAKU_PERCENT[mode]
    )

    iris = pick(_IRIS_OPTIONS[mode], *key, "iris")
    secondary = None
    pupil_shape = "plain"
    if iris == "heterochromia":
        secondary = pick(
            {k: v for k, v in colors.items() if _GROUNDED_HUES[k] != _GROUNDED_HUES[primary]},
            *key,
            "secondary",
        )
    else:
        pupil_shape = pick(_PUPIL_OPTIONS[mode], *key, "pupil")

    expression = _sample_expression(
        key,
        shape,
        sanpaku or iris != "plain" or pupil_shape != "plain",
        personality,
        personality_weight,
    )
    return EyeAppearance(
        eye_primary=primary,
        eye_secondary=secondary,
        eye_shape=shape,
        sanpaku=sanpaku,
        iris_effect=iris,
        pupil_shape=pupil_shape,
        expression=expression,
        eye_intensity=("soft", "moderate", "rich")[derive_seed(*key, "intensity") % 3]
        if mode == "free"
        else None,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Appearance(EyeAppearance):
    """The assigned, target-independent identity, serialized flat in a v2 sheet."""

    appearance_schema: int = 2
    palette_mode: str
    palette_revision: int
    source_hair_code: int | None = None
    source_skin_code: int | None = None
    hair_origin: str
    skin_origin: str
    hair_family: str | None = None
    swatch_id: str
    skin_step: int | None = None
    base_cut: str
    texture: str
    fringe: str
    hair_detail: str


@dataclass(frozen=True, slots=True)
class CompanionInputs:
    """Save facts and policy needed if this version is later drawn as a man."""

    nation: int | None
    personality: Personality | None
    personality_weight: int
    round_eyes: float
    banned_traits: tuple[str, ...]


class SheetAppearance:
    """V1 exposes its original dataclass and prompt vocabulary. V2 adds an identity."""

    __slots__ = ()
    appearance: Appearance | None = None
    hair_colour: str

    @property
    def appearance_schema(self) -> int:
        return self.appearance.appearance_schema if self.appearance else 1

    @property
    def palette_mode(self) -> str | None:
        return self.appearance.palette_mode if self.appearance else None

    @property
    def palette_revision(self) -> int | None:
        return self.appearance.palette_revision if self.appearance else None

    @property
    def source_hair_code(self) -> int | None:
        return self.appearance.source_hair_code if self.appearance else None

    @property
    def source_skin_code(self) -> int | None:
        return self.appearance.source_skin_code if self.appearance else None

    @property
    def hair_family(self) -> str | None:
        """The assigned primary family. A shaved v2 head has no visible family."""
        if self.appearance is not None:
            return self.appearance.hair_family
        colour = self.hair_colour
        return {
            "silver": "grey",
            "blond": "blonde",
            "ginger": "red",
            "dark brown": "brown",
            "light brown": "brown",
        }.get(colour, colour)

    @property
    def swatch_id(self) -> str | None:
        return self.appearance.swatch_id if self.appearance else None

    @property
    def skin_step(self: CharacterSheet | ManSheet) -> int | None:
        if self.appearance is not None:
            return self.appearance.skin_step
        return self.skin_tone if isinstance(self, CharacterSheet) else self.fm_skin_tone

    def to_json(self: CharacterSheet | ManSheet) -> str:
        data = asdict(self)
        del data["base_seed"]  # its own column
        appearance = data.pop("appearance", None)
        if appearance is not None:
            # These three names were already read by the pre-v2 prompt builders.
            # Persist their projections as well so a restore does not reinterpret them.
            for name in ("fringe", "eye_shape", "expression"):
                if name in data:
                    data[f"legacy_{name}"] = data.pop(name)
            data.update(appearance)
        if inputs := data.get("companion_inputs"):
            data["companion_inputs"] = {k: v for k, v in inputs.items() if v is not None}
        return json.dumps({k: v for k, v in data.items() if v is not None}, sort_keys=True)


def sheet_from_json[S: CharacterSheet | ManSheet](
    legacy: type[S], v2: type[S], text: str, base_seed: int
) -> S:
    data = json.loads(text)
    cls = legacy
    if data.get("appearance_schema", 1) == 2:
        cls = v2
        names = {f.name for f in fields(Appearance)}
        data["appearance"] = Appearance(**{name: data.pop(name) for name in names if name in data})
        for name in ("fringe", "eye_shape", "expression"):
            if f"legacy_{name}" in data:
                data[name] = data.pop(f"legacy_{name}")
        if inputs := data.get("companion_inputs"):
            personality = inputs.get("personality")
            data["companion_inputs"] = CompanionInputs(
                nation=inputs.get("nation"),
                personality=Personality(**personality) if personality else None,
                personality_weight=inputs["personality_weight"],
                round_eyes=inputs["round_eyes"],
                banned_traits=tuple(inputs["banned_traits"]),
            )
    elif data.get("appearance_schema", 1) != 1:
        raise ValueError(f"unsupported appearance schema {data['appearance_schema']}")
    known = {f.name for f in fields(cls)} - {"base_seed"}
    return cls(**{k: data[k] for k in known if k in data}, base_seed=base_seed)


def hair_reaches_ear(sheet: CharacterSheet | ManSheet) -> bool:
    """Can a loose section actually be tucked at the ear in this cut?"""
    if sheet.appearance is not None:
        return BASE_CUTS[sheet.appearance.base_cut].shape.tuckable
    return sheet.hair_style in {"bob", "long", "medium", "medium wavy", "medium curly"}


def effective_palette_mode(sheet: SheetAppearance) -> str:
    return sheet.palette_mode or "faithful"


def visible_glasses(
    sheet: CharacterSheet | ManSheet,
    *,
    staff: bool = False,
    media: bool = False,
    banned_traits: Collection[str] = (),
) -> bool:
    """Men wear their glasses with staff/media outfits. Women use their accessory."""
    if "glasses" in banned_traits:
        return False
    if isinstance(sheet, CharacterSheet):
        return sheet.accessory == "glasses"
    return sheet.glasses and (staff or media)


def sample_appearance(
    career_key: str,
    unique_id: int,
    version: int,
    *,
    palette_mode: str,
    fm_hair_colour: int | None,
    fm_skin_tone: int | None,
    fallback_colour: str,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    palette_revision: int = PALETTE_REVISION,
    round_eyes: float = 0.0,
    banned_traits: Collection[str] = (),
    look: Look | None = None,
    eye_prior: Mapping[str, int] | None = None,
) -> Appearance:
    from kitshot.core.man_traits import sample_hair_structure
    from kitshot.core.settings_values import PALETTE_MODES

    if palette_mode not in PALETTE_MODES:
        raise ValueError(f"unknown palette mode {palette_mode!r}")
    if palette_revision != PALETTE_REVISION:
        raise ValueError(f"unknown palette revision {palette_revision}")
    seed = derive_seed("seed", career_key, unique_id, version)
    eyes = sample_eyes(
        seed,
        palette_mode,
        male=look is not None,
        eye_prior=look.eyes if eye_prior is None and look else eye_prior,
        round_eyes=round_eyes,
        personality=personality,
        personality_weight=personality_weight,
    )
    hair = sample_hair_structure(
        seed,
        palette_mode,
        male=look is not None,
        look=look,
        both_eyes=eyes.both_eyes_visible,
        banned_traits=banned_traits,
    )
    if hair.fringe == "hair over one eye" and eyes.expression == "wink":
        # The fringe does not depend on personality. Mask the wink on this cut
        # using the same independent expression key as an unobstructed sheet.
        expression = _sample_expression(
            ("appearance eyes", seed, palette_mode, look is not None),
            eyes.eye_shape,
            True,
            personality,
            personality_weight,
        )
        eyes = replace(eyes, expression=expression)
    source_hair = fm_hair_colour if fm_hair_family(fm_hair_colour) else None
    source_skin = fm_skin_code(fm_skin_tone)
    skin_seed = derive_seed(seed, "fm skin") if look else seed
    hair_origin = "fm" if source_hair is not None else "fallback"
    if palette_mode == "free":
        hair_origin = "free"
    swatch = sample_hair_swatch(
        palette_mode,
        source_hair,
        career_key,
        unique_id,
        version,
        revision=palette_revision,
        fallback_colour=fallback_colour,
        allow_accents=BASE_CUTS[hair.base_cut].shape.crown >= HairLength.EAR,
    )
    return Appearance(
        **asdict(eyes),
        palette_mode=palette_mode,
        palette_revision=palette_revision,
        source_hair_code=source_hair,
        source_skin_code=source_skin,
        hair_origin=hair_origin,
        skin_origin="fm" if source_skin is not None else "fallback",
        hair_family=swatch.family if hair.base_cut != "bald" else None,
        swatch_id=swatch.swatch_id,
        skin_step=skin_swatch(source_skin, skin_seed, mode=palette_mode),
        base_cut=hair.base_cut,
        texture=hair.texture,
        fringe=hair.fringe,
        hair_detail=hair.hair_detail,
    )


class _CharacterSheetAppearance(SheetAppearance):
    # The legacy default is inherited without becoming a serialized dataclass field.
    __slots__ = ()
    companion_inputs: CompanionInputs | None = None


@dataclass(frozen=True, slots=True)
class CharacterSheet(_CharacterSheetAppearance):
    hair_colour: str
    hair_style: str
    fringe: str
    eye_colour: str
    eye_shape: str
    skin: str
    accessory: str
    mark: str
    expression: str
    height: str
    build: str
    base_seed: int
    hair_shade: str | None = None
    skin_tone: int | None = None

    @classmethod
    def from_json(cls, text: str, base_seed: int) -> CharacterSheet:
        return sheet_from_json(CharacterSheet, CharacterSheetV2, text, base_seed)

    def describe(self) -> str:
        skin = (
            self.skin
            if self.skin_tone is None
            else skin_shade(self.skin_tone, mode=effective_palette_mode(self))
        )
        return (
            f"{self.hair_shade or self.hair_colour} {self.hair_style} hair, {self.fringe} fringe, "
            f"{self.eye_colour} {self.eye_shape} eyes, {skin} skin, "
            f"accessory {self.accessory}, mark {self.mark}, {self.expression}, "
            f"{self.height}, {self.build}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CharacterSheetV2(CharacterSheet):
    companion_inputs: CompanionInputs
    appearance: Appearance


def sample_sheet(
    career_key: str,
    unique_id: int,
    version: int,
    *,
    height_cm: int | None = None,
    strength: int | None = None,
    body: BodyThresholds = DEFAULT_BODY,
    personality: Personality | None = None,
    personality_weight: int = DEFAULT_PERSONALITY_WEIGHT,
    manager: bool = False,
    fm_hair_colour: int | None = None,
    fm_skin_tone: int | None = None,
    palette_mode: str | None = None,
    palette_revision: int = PALETTE_REVISION,
    round_eyes: float = 0.0,
    banned_traits: Collection[str] = (),
    nation: int | None = None,
) -> CharacterSheet:
    """The character sheet for a player. Same inputs, same sheet.

    Omitting palette_mode replays the original sampler. Allocators pass their pinned
    mode for schema 2. Personality only re-weights the expression; each field still uses its own hash, so the
    other fields are the same with or without one.
    """
    if palette_mode is not None:
        if not personality_weight or not personality_leans(personality, appearance_schema=2):
            personality, personality_weight = None, 0
        return _sample_sheet_v2(
            career_key,
            unique_id,
            version,
            height=height_class(height_cm, body),
            build=build_class(strength, body),
            manager=manager,
            fm_hair_colour=fm_hair_colour,
            fm_skin_tone=fm_skin_tone,
            palette_mode=palette_mode,
            palette_revision=palette_revision,
            companion_inputs=CompanionInputs(
                nation, personality, personality_weight, round_eyes, tuple(sorted(banned_traits))
            ),
        )
    favoured = (lean.expression for lean in personality_leans(personality))
    tables = {**FIELDS, "expression": weighted(EXPRESSION, favoured, personality_weight)}
    if manager:
        tables["hair_colour"] = MANAGER_HAIR_COLOUR
    chosen = {
        name: pick(table, "sheet", career_key, unique_id, version, name)
        for name, table in tables.items()
    }
    seed = derive_seed("seed", career_key, unique_id, version)
    hair_seed = derive_seed("fm hair", career_key, unique_id, fm_hair_colour)
    family, shade = hair_swatch(fm_hair_colour, hair_seed, version)
    if family:
        chosen["hair_colour"] = "silver" if family == "grey" else family
    tone = skin_swatch(fm_skin_tone, seed)
    if tone is not None:
        chosen["skin"] = skin_key(tone, male=False)
    return CharacterSheet(
        **chosen,
        height=height_class(height_cm, body),
        build=build_class(strength, body),
        base_seed=seed,
        hair_shade=shade,
        skin_tone=tone,
    )


def _sample_sheet_v2(
    career_key: str,
    unique_id: int,
    version: int,
    *,
    height: str,
    build: str,
    manager: bool,
    fm_hair_colour: int | None,
    fm_skin_tone: int | None,
    palette_mode: str,
    palette_revision: int,
    companion_inputs: CompanionInputs,
) -> CharacterSheetV2:
    from kitshot.core.man_traits import LOOKS, derive_female_look

    key = ("sheet", career_key, unique_id, version)
    colors = MANAGER_HAIR_COLOUR if manager else HAIR_COLOUR
    if palette_mode == "faithful":
        colors = {k: v for k, v in colors.items() if k not in ("pink", "blue")}
    fallback = pick(colors, *key, "hair_colour")
    seed = derive_seed("seed", career_key, unique_id, version)
    # Use the same female complexion step as sample_appearance, including its offset.
    skin_step = skin_swatch(fm_skin_tone, seed, mode=palette_mode)
    female_look = derive_female_look(
        seed, companion_inputs.nation, skin_step=skin_step, palette_mode=palette_mode
    )
    appearance = sample_appearance(
        career_key,
        unique_id,
        version,
        palette_mode=palette_mode,
        palette_revision=palette_revision,
        fm_hair_colour=fm_hair_colour,
        fm_skin_tone=fm_skin_tone,
        fallback_colour=fallback,
        personality=companion_inputs.personality,
        personality_weight=companion_inputs.personality_weight,
        round_eyes=companion_inputs.round_eyes,
        banned_traits=companion_inputs.banned_traits,
        eye_prior=LOOKS[female_look].eyes,
    )
    hair = appearance.hair_family
    eyes = appearance.eye_primary
    tone = appearance.skin_step
    accessory = legacy_ornament(appearance.hair_detail)
    if (
        accessory == "none"
        and "glasses" not in companion_inputs.banned_traits
        and pick(ACCESSORY, *key, "accessory") == "glasses"
    ):
        accessory = "glasses"
    return CharacterSheetV2(
        appearance=appearance,
        companion_inputs=companion_inputs,
        hair_colour={"grey": "silver", "aqua": "blue", "green": "blue", "purple": "pink"}.get(
            hair, hair
        )
        or fallback,
        hair_style=legacy_hair_style(appearance.base_cut, male=False),
        fringe=legacy_fringe(appearance.fringe),
        eye_colour={
            "grey": "blue",
            "dark brown": "brown",
            "aqua": "blue",
            "purple": "violet",
            "red": "brown",
            "pink": "amber",
            "golden": "amber",
        }.get(eyes, eyes),
        eye_shape=appearance.legacy_eye_shape,
        skin=skin_key(tone, male=False, mode=palette_mode)
        if tone is not None
        else pick(SKIN, *key, "skin"),
        accessory=accessory,
        mark=pick(MARK, *key, "mark"),
        expression=appearance.legacy_expression,
        height=height,
        build=build,
        base_seed=seed,
        hair_shade=swatch_by_id(appearance.swatch_id).shade
        if appearance.swatch_id and appearance.hair_origin != "fallback"
        else None,
        skin_tone=tone,
    )


def pick_pose(base_seed: int, image_version: int) -> str:
    """The pose for one picture of a player; a new picture may get a new pose."""
    return pick(POSE, "pose", base_seed, image_version)


# Seeds within one picture version: attempt * _ATTEMPT_STEP + candidate.
_VERSION_STEP = 100
_ATTEMPT_STEP = 10


def picture_seed(base_seed: int, image_version: int, attempt: int, candidate: int) -> int:
    """The seed for one render: the sheet's base seed plus a version offset (architecture §6).

    `attempt` counts quality-check retries from 0; `candidate` counts group A's candidates
    from 0. Each (version, attempt, candidate) gets its own seed.
    """
    if not 0 <= candidate < _ATTEMPT_STEP or not 0 <= attempt < _VERSION_STEP // _ATTEMPT_STEP:
        raise ValueError(f"attempt {attempt} or candidate {candidate} out of range")
    offset = (image_version - 1) * _VERSION_STEP + attempt * _ATTEMPT_STEP + candidate
    return (base_seed + offset) % 2**32


def personality_to_json(personality: Personality | None) -> str | None:
    """The players table's `personality` column."""
    return None if personality is None else json.dumps(asdict(personality), sort_keys=True)


def personality_from_json(text: str | None) -> Personality | None:
    if not text:
        return None
    data = json.loads(text)
    return Personality(**{f.name: int(data[f.name]) for f in fields(Personality)})
