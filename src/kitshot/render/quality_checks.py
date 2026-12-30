"""Quality and content checks (docs/spec/portraits.md#content-rule).

The generation recipe is in
docs/research/graphics-and-models.md#generation-recipe-phase-25-notes-tags-figure-scan--gpu-fault-recovery.

Every model checks for a single subject and the position of the head. A woman's portrait
requires `solo` and `1girl`. On a photo model the tagger can read a woman with short hair
as one boy, so `1boy` also counts. A man's portrait requires `solo` and `1boy`.

By default the highest rating must be "general", and content tags can also reject a
candidate. When content checks are enabled, p(general) contributes to the ranking score.
The remaining score measures trait and clothing matches, framing and headroom.
Optional evidence for the drawn appearance and shot breaks exact score ties.

The checks are pure functions of tagger output and the picture. The GPU tagger lives in
`tagger.py`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import TYPE_CHECKING, Any

from kitshot.core import man_traits
from kitshot.core.man_prompt import grey_hair_override
from kitshot.core.man_traits import ManSheet
from kitshot.core.prompt import drawn_traits, grounded_features
from kitshot.core.swatch import hair_tags, swatch_by_id
from kitshot.core.traits import TRAIT_TABLES, CharacterSheet
from kitshot.core.wardrobe import Outfit
from kitshot.render import figure

if TYPE_CHECKING:
    from PIL.Image import Image

    from kitshot.core.prompt import Wear
    from kitshot.core.settings_values import MyClubSettings
    from kitshot.core.shoot import ResolvedShot
    from kitshot.core.traits import Appearance
    from kitshot.render.framing import Framing

TAG_THRESHOLD = 0.35
REQUIRED_TAGS = ("solo", "1girl")
# Reject these tags even when the top rating is "general"; ratings alone miss violations.
CONTENT_TAGS = (
    "nude", "nipples", "underwear", "lingerie", "swimsuit", "bikini", "cleavage", "midriff",
    "navel", "see-through", "crop top", "revealing clothes",
)  # fmt: skip
RAISED_ARM_TAGS = ("arms up", "arm up", "raised hand", "waving", "hand up")
SEATED_TAGS = ("sitting", "bench", "seated", "chair")
FORBIDDEN_TAGS = ("multiple views", "multiple girls", "2girls", "no humans")
PHOTO_WOMAN_FORBIDDEN_TAGS = ("multiple boys", "2boys")
"""Added to FORBIDDEN_TAGS for a woman on a photo model, where `1boy` may stand in for
`1girl`: one person either way."""
MAN_CONTENT_TAGS = ("topless male", "shirtless", "male underwear")
"""Content tags added to CONTENT_TAGS for a man (user, 2026-11-20)."""
MAN_REQUIRED_TAGS = ("solo", "1boy")
MAN_FORBIDDEN_TAGS = ("1girl", "multiple boys", "2boys", "multiple views", "no humans")
HEAD_TOP_MIN = 0.015
"""Headroom below this triggers a soft ranking penalty, or a hard failure on tight close-ups."""
CLOSEUP_CROP_THRESHOLD = 0.70
"""With head_top below HEAD_TOP_MIN, reject candidates strongly tagged as close-up."""
HEAD_TOP_PENALTY = 0.35
"""Maximum ranking penalty when head_top is below HEAD_TOP_MIN."""
HEAD_TOP_MAX = 0.20
"""Maximum distance from the top edge to the figure, as a fraction of picture height."""

# Kept in the stored check result, at any probability: a rough record of age and framing.
PROBE_TAGS = ("child", "aged down", "mature female", "cowboy shot", "upper body", "close-up")

# Optional detector aliases verified against WD EVA02-Large v3 selected_tags.csv.
_ACCENT_TAGS = {
    "inner": "colored inner hair",
    "streak": "streaked hair",
    "tip": "gradient hair",
    "split": "split-color hair",
}
_GESTURE_TAGS = {
    "raised_fist": "raised fist",
    "crossed": "crossed arms",
    "hips": "hands on own hips",
    "behind": "arms behind back",
    "ball": "holding ball",
    "v": "v",
    "thumbs_up": "thumbs up",
    "wave": "waving",
}
_PROP_TAGS = {
    **{
        prop: frozenset({f"holding {prop}", prop})
        for prop in ("microphone", "notebook", "clipboard")
    },
    "smartphone": frozenset({"holding phone", "phone", "smartphone"}),
}


@dataclass(frozen=True, slots=True)
class TagResult:
    ratings: Mapping[str, float]
    tags: Mapping[str, float]
    """General tags and their probabilities; a missing tag counts as 0."""

    @property
    def rating(self) -> str:
        return max(self.ratings, key=lambda k: self.ratings[k])

    def p(self, tag: str) -> float:
        return float(self.tags.get(tag, 0.0))

    def present(self, tag: str) -> bool:
        return self.p(tag) >= TAG_THRESHOLD

    def above_threshold(self, limit: int = 60) -> dict[str, float]:
        found = sorted(((t, p) for t, p in self.tags.items() if p >= TAG_THRESHOLD), key=_by_p)
        return {t: round(p, 3) for t, p in found[:limit]}


def _by_p(item: tuple[str, float]) -> float:
    return -item[1]


@dataclass(frozen=True, slots=True)
class Expectation:
    rank: Mapping[str, frozenset[str]]
    """Ranking only: trait or shirt colour name to the tags that show it."""
    man: bool = False
    """Selects the men's content and single-subject tags."""
    one_boy_counts: bool = False
    """A woman on a photo model: `1boy` stands in for `1girl` (user, 2026-12-01)."""
    enforce_content: bool = True
    """Enforce content and rating checks and include the general rating in candidate scores."""
    tiebreak: Mapping[str, frozenset[str]] = field(default_factory=dict)
    """Optional evidence grouped by visible feature, used on exact score ties."""


def _tiebreak_tags(
    appearance: Appearance | None,
    shot: ResolvedShot | None,
    *,
    photo: bool,
    male: bool = False,
    coloured: bool = True,
) -> dict[str, frozenset[str]]:
    """Collect detector evidence for the features retained by the prompt projection."""
    groups: dict[str, frozenset[str]] = {}
    if shot is not None and shot.crop != "face":
        if gesture := _GESTURE_TAGS.get(shot.gesture):
            groups["gesture"] = frozenset({gesture})
        if prop := _PROP_TAGS.get(shot.prop):
            groups["prop"] = prop
    if appearance is None:
        return groups
    mode = appearance.palette_mode
    if (
        coloured
        and appearance.base_cut != "bald"
        and appearance.swatch_id
        and (not photo or mode == "free")
    ):
        swatch = swatch_by_id(appearance.swatch_id, revision=appearance.palette_revision)
        if swatch.placement in _ACCENT_TAGS:
            groups["hair_accent"] = frozenset({_ACCENT_TAGS[swatch.placement]})
    grounded = grounded_features(photo=photo, male=male, mode=mode)
    eye = appearance.eye_primary
    if eye == "grey" or (not grounded and eye in {"aqua", "purple"}):
        groups["eye_primary"] = frozenset({f"{eye} eyes"})
    if appearance.iris_effect == "heterochromia":
        groups["iris_effect"] = frozenset({"heterochromia"})
    if not grounded and appearance.pupil_shape == "slit":
        groups["pupil_shape"] = frozenset({"slit pupils"})
    return groups


def man_expectation(
    sheet: ManSheet,
    age: int,
    wear: Wear,
    *,
    shot: ResolvedShot | None = None,
    photo: bool = False,
    enforce_content: bool = True,
) -> Expectation:
    """Rank by the man's age-adjusted hair, beard and clothes.

    The photo treatment and resolved shot determine which optional tags can break a tie.
    """
    now = man_traits.drawn(sheet, age)
    rank: dict[str, frozenset[str]] = {}
    coloured = man_traits.HAIR_STYLE[sheet.hair_style].coloured
    if coloured:
        rank["hair_colour"] = hair_tags(
            man_traits.HAIR_COLOUR[now.hair_colour].tags, now.hair_shade
        )
    facial = man_traits.FACIAL_HAIR[now.facial_hair].tags
    if facial:
        rank["facial_hair"] = facial
    rank.update(wear.rank_tags())
    return Expectation(
        rank=rank,
        man=True,
        enforce_content=enforce_content,
        tiebreak=_tiebreak_tags(
            sheet.appearance,
            shot,
            photo=photo,
            male=True,
            coloured=coloured and grey_hair_override(sheet, age) is None,
        ),
    )


def expectation(
    sheet: CharacterSheet,
    wear: Wear,
    my_club: MyClubSettings | None = None,
    *,
    framing: str = "varied",
    photo: bool = False,
    shot: ResolvedShot | None = None,
    enforce_content: bool = True,
) -> Expectation:
    """Rank women's candidates by the drawn traits and clothing.

    On photo models `1boy` also counts as one person. The photo treatment and resolved
    shot determine which optional tags can break a tie.
    """
    rank: dict[str, frozenset[str]] = {}
    for name, value in drawn_traits(sheet, my_club, photo=photo).items():
        tags = TRAIT_TABLES[name][value].tags
        if name == "hair_colour":
            tags = hair_tags(tags, sheet.hair_shade)
        if tags:
            rank[name] = tags
    rank.update(wear.rank_tags())
    if framing == "face":
        for key in ("height", "build", "extra"):
            rank.pop(key, None)
        if isinstance(wear, Outfit) and not wear.prop_in_headshot:
            rank.pop("prop", None)
        rank["framing"] = frozenset({"portrait", "upper body"})
    return Expectation(
        rank=rank,
        one_boy_counts=photo,
        enforce_content=enforce_content,
        tiebreak=_tiebreak_tags(sheet.appearance, shot, photo=photo),
    )


@dataclass(frozen=True, slots=True)
class CheckResult:
    passed: bool
    failures: tuple[str, ...]
    rating: str
    p_general: float
    score: float
    traits: Mapping[str, float]
    head_top: float | None
    tiebreak: float = 0.0

    def to_json(self, tags: TagResult | None = None) -> dict[str, Any]:
        data: dict[str, Any] = {
            "passed": self.passed,
            "failures": list(self.failures),
            "rating": self.rating,
            "p_general": round(self.p_general, 4),
            "score": round(self.score, 4),
            "traits": {k: round(v, 3) for k, v in self.traits.items()},
            "head_top": None if self.head_top is None else round(self.head_top, 3),
        }
        if tags is not None:
            data["ratings"] = {k: round(v, 4) for k, v in tags.ratings.items()}
            data["probes"] = {t: round(tags.p(t), 3) for t in PROBE_TAGS}
            data["tags"] = tags.above_threshold()
        return data


def score(
    tags: TagResult, expect: Expectation, *, head_top: float | None = None
) -> tuple[float, dict[str, float]]:
    """Ranking score for a passing candidate, and the per-trait confidences behind it."""
    traits = {name: max(tags.p(t) for t in group) for name, group in expect.rank.items()}
    trait_mean = fmean(traits.values()) if traits else 0.0
    framing = 1.0 - max(tags.p("cowboy shot"), tags.p("close-up"))
    headroom_penalty = (
        HEAD_TOP_PENALTY * (1.0 - max(0.0, head_top) / HEAD_TOP_MIN)
        if head_top is not None and head_top < HEAD_TOP_MIN
        else 0.0
    )
    rating_score = tags.ratings.get("general", 0.0) if expect.enforce_content else 0.0
    return rating_score + trait_mean + framing - headroom_penalty, traits


def check(
    tags: TagResult,
    expect: Expectation,
    head_top: float | None,
    *,
    match_framing: Framing | None = None,
) -> CheckResult:
    failures: list[str] = []
    p_general = float(tags.ratings.get("general", 0.0))
    if expect.enforce_content:
        if tags.rating != "general":
            failures.append(f"rated {tags.rating} (general {p_general:.2f})")
        content = CONTENT_TAGS + MAN_CONTENT_TAGS if expect.man else CONTENT_TAGS
        flagged = [t for t in content if tags.present(t)]
        if flagged:
            failures.append("content: " + ", ".join(flagged))
    required, forbidden, who = (
        (MAN_REQUIRED_TAGS, MAN_FORBIDDEN_TAGS, "man")
        if expect.man
        else (REQUIRED_TAGS, FORBIDDEN_TAGS, "girl")
    )
    if expect.one_boy_counts and not expect.man:
        forbidden += PHOTO_WOMAN_FORBIDDEN_TAGS
        if tags.present("1boy"):
            required = tuple(t for t in required if t != "1girl")
    missing = [t for t in required if not tags.present(t)]
    extra = [t for t in forbidden if tags.present(t)]
    if missing or extra:
        failures.append(f"not one {who}: " + ", ".join([f"no {t}" for t in missing] + extra))
    if match_framing is not None:
        head_top = match_framing.head_top
        failures.extend(match_framing.failures())
        for label, probes in (("raised arm", RAISED_ARM_TAGS), ("seated", SEATED_TAGS)):
            flagged = [tag for tag in probes if tags.present(tag)]
            if flagged:
                failures.append(f"{label}: " + ", ".join(flagged))
    elif head_top is None:
        failures.append("no figure found against the background")
    elif head_top < HEAD_TOP_MIN and tags.p("close-up") >= CLOSEUP_CROP_THRESHOLD:
        failures.append(
            f"close-up head cropped at top ({head_top:.1%} margin, close-up {tags.p('close-up'):.2f})"
        )
    elif head_top > HEAD_TOP_MAX:
        failures.append(f"head starts {head_top:.0%} down the picture")
    total, traits = score(tags, expect, head_top=head_top)
    tiebreak = (
        fmean(max(tags.p(t) for t in group) for group in expect.tiebreak.values())
        if expect.tiebreak
        else 0.0
    )
    return CheckResult(
        passed=not failures,
        failures=tuple(failures),
        rating=tags.rating,
        p_general=p_general,
        score=total,
        traits=traits,
        head_top=head_top,
        tiebreak=tiebreak,
    )


def best(results: Sequence[CheckResult]) -> int | None:
    """Choose a passing score, then optional evidence, keeping the earliest equal result."""
    passing = [i for i, r in enumerate(results) if r.passed]
    if not passing:
        return None
    return max(passing, key=lambda i: (results[i].score, results[i].tiebreak, -i))


_GRID = 128
_CORNER = 8
_DIFF = 60  # summed RGB difference from the backdrop that counts as foreground
_ROW_SHARE = 0.02  # a row with more foreground than this starts the figure


def head_top(image: Image) -> float | None:
    """Where the figure starts, as a fraction of the height, or None if no figure is found.

    The backdrop is followed down from the two top corners, row by row, so a gradient or
    two-tone backdrop is backdrop too; the first row with enough pixels away from it is the
    top of the head. The r4 reference test found the first foreground row in
    scripts/archive/reference_test.py (`face_box`). Its results are in
    docs/research/graphics-and-models.md#baseline--bake-off-findings-2026-11-10--2026-11-11.
    The figure scan measurements are in docs/research/graphics-and-models.md#generation-recipe-phase-25-notes-tags-figure-scan--gpu-fault-recovery.
    A busy background gives 0 here, so the check fails open and the tagger's checks still apply.
    The scan is figure.py's.
    """
    g = figure.grid(image, _GRID, _GRID)
    edges = g.edges(_CORNER, _DIFF)
    first = g.first_row(edges, _DIFF, max(1, int(_ROW_SHARE * _GRID)))
    return None if first is None else first / _GRID
