"""Deterministic role-based outfits for staff and media (spec section 3).

Each outfit uses the sheet's base seed and image version. Role and seniority weight the
fixed looks and props; unknown jobs use the general staff mix. Home-kit colours accent
staff and club-contact outfits; journalists wear neutral smart casual clothes. Media
holding a prop take no arm pose, otherwise a calm one.

This fixed content-rule library contains long-sleeved, layered clothing, never cropped,
sleeveless or open over skin. Headwear would hide hair checked by QC; glasses belong to
the character sheet, so neither is added here.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from kitshot.core.kit_values import COLOURS, HELD_PROPS, Kit, families, prop_visible
from kitshot.core.manager_studio import fill_colours
from kitshot.core.records import (
    AGENT_ROLES,
    CLUB_MEDIA_ROLES,
    CLUB_SUPPORT_ROLES,
    is_first_team_manager,
)
from kitshot.core.shoot import MEDIA_ROLE, ResolvedShot, resolve_shot
from kitshot.core.traits import POSE, Option, derive_seed, pick


@dataclass(frozen=True, slots=True)
class Look:
    """A clothing ensemble and the gestures its visible garments can support."""

    words: str
    """Prompt words. `{tone}` is a neutral colour from `tones`; `{club}` the first home shirt
    colour; `{accent}` the first home colour that is not white; `{jacket}` the club track
    jacket in the home kit's colours."""
    tags: frozenset[str]
    """Tagger tags that show the look was drawn; any one of them counts. Ranking only."""
    sporty: bool
    """Club sportswear (True) or smart wear (False); decides the fixed prompt terms."""
    colour_on: str | None = None
    """The garment the club colour is on, for its tag ("necktie" -> "red necktie")."""
    tones: tuple[str, ...] = ()
    lean: str | None = None
    """"senior" or "young": favoured for those people."""
    has_pockets: bool = False
    has_collar: bool = False
    training_attire: bool = False


def _look(
    words: str,
    tags: tuple[str, ...],
    *,
    sporty: bool,
    colour_on: str | None = None,
    tones: tuple[str, ...] = (),
    lean: str | None = None,
    has_pockets: bool = False,
    has_collar: bool = False,
    training_attire: bool = False,
) -> Look:
    return Look(
        words,
        frozenset(tags),
        sporty,
        colour_on,
        tones,
        lean,
        has_pockets=has_pockets,
        has_collar=has_collar,
        training_attire=training_attire,
    )


SUIT_TONES = ("black", "grey", "navy blue")

LOOKS: dict[str, Look] = {
    "track jacket": _look(
        "{jacket}",
        ("track jacket",),
        sporty=True,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
    ),
    "half-zip": _look(
        "{club} sweater, high collar, zipper",
        ("high collar", "sweater"),
        sporty=True,
        has_collar=True,
        training_attire=True,
        colour_on="sweater",
        lean="young",
    ),
    "hoodie and vest": _look(
        "{tone} vest, {club} hoodie, hood down",
        ("hoodie", "vest"),
        sporty=True,
        has_pockets=True,
        training_attire=True,
        colour_on="hoodie",
        tones=("black", "navy blue", "grey"),
        lean="young",
    ),
    "polo shirt": _look(
        "{club} polo shirt",
        ("polo shirt",),
        sporty=True,
        colour_on="shirt",
        has_collar=True,
        training_attire=True,
    ),
    "polo and jacket": _look(
        "{club} polo shirt, {tone} track jacket, open jacket",
        ("polo shirt", "track jacket"),
        sporty=True,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
        colour_on="shirt",
        tones=("black", "navy blue"),
    ),
    "training vest": _look(
        "{tone} vest, {club} shirt",
        ("vest",),
        sporty=True,
        has_pockets=True,
        training_attire=True,
        colour_on="shirt",
        tones=("black", "navy blue", "grey"),
        lean="young",
    ),
    "bench coat": _look(
        "{tone} winter coat, long coat, {club} track jacket",
        ("winter coat", "long coat", "coat"),
        sporty=True,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
        colour_on="jacket",
        tones=("black", "navy blue", "grey"),
    ),
    "suit and tie": _look(
        "{tone} suit, white collared shirt, {accent} necktie",
        ("suit", "business suit", "formal"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="necktie",
        tones=SUIT_TONES,
        lean="senior",
    ),
    "three-piece suit": _look(
        "{tone} suit, waistcoat, white collared shirt, {accent} necktie",
        ("suit", "waistcoat"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="necktie",
        tones=SUIT_TONES,
        lean="senior",
    ),
    "open-collar blazer": _look(
        "{tone} blazer, white dress shirt, collared shirt",
        ("blazer", "dress shirt"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        tones=("navy blue", "grey", "brown"),
    ),
    "turtleneck and blazer": _look(
        "{tone} blazer, black turtleneck sweater",
        ("blazer", "turtleneck"),
        sporty=False,
        has_pockets=True,
        tones=("grey", "navy blue", "brown"),
        lean="senior",
    ),
    "overcoat and suit": _look(
        "{tone} overcoat, suit, white collared shirt, {accent} scarf",
        ("overcoat", "coat"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="scarf",
        tones=("black", "grey", "brown"),
        lean="senior",
    ),
    "shirt and knit": _look(
        "white collared shirt, {tone} sweater",
        ("sweater",),
        sporty=False,
        has_collar=True,
        tones=("navy blue", "grey", "brown", "green"),
    ),
    "cardigan": _look(
        "{tone} cardigan, white collared shirt, {accent} necktie",
        ("cardigan",),
        sporty=False,
        has_collar=True,
        colour_on="necktie",
        tones=("grey", "brown", "navy blue"),
        lean="senior",
    ),
    "blazer and shirt": _look(
        "{tone} blazer, open jacket, {club} shirt",
        ("blazer",),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="shirt",
        tones=("black", "navy blue", "grey"),
        lean="young",
    ),
    "trench coat": _look(
        "trench coat, turtleneck sweater, {accent} scarf",
        ("trench coat",),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="scarf",
        lean="senior",
    ),
    "field jacket": _look(
        "{tone} jacket, high collar, plaid shirt",
        ("plaid shirt", "jacket"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        tones=("green", "brown", "black"),
    ),
    "lab coat and tie": _look(
        "lab coat, white collared shirt, {accent} necktie",
        ("lab coat",),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        colour_on="necktie",
    ),
    "lab coat and knit": _look(
        "lab coat, {tone} sweater, collared shirt",
        ("lab coat",),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        tones=("navy blue", "grey", "black"),
    ),
    "press trench coat": _look(
        "trench coat, {tone} turtleneck sweater",
        ("trench coat", "turtleneck"),
        sporty=False,
        has_pockets=True,
        has_collar=True,
        tones=("black", "grey", "brown"),
        lean="senior",
    ),
    "press cardigan": _look(
        "{tone} cardigan, white collared shirt",
        ("cardigan",),
        sporty=False,
        has_collar=True,
        tones=("grey", "brown", "navy blue", "beige"),
    ),
}

# Agent looks have their own palette, independent of any affiliated club. Executive
# and casual garments share the same fixed long-sleeved, layered content rule.
_AGENT_LOOKS: dict[str, Look] = {
    "double-breasted suit": _look(
        "{tone} double-breasted suit, white collared shirt, open collar",
        ("suit", "double-breasted", "business suit"),
        sporty=False,
        tones=("charcoal", "navy blue", "dark brown"),
        lean="senior",
        has_pockets=True,
        has_collar=True,
    ),
    "pinstripe suit": _look(
        "{tone} pinstripe suit, black collared shirt, open collar",
        ("suit", "pinstripe", "business suit"),
        sporty=False,
        tones=("charcoal", "navy blue"),
        lean="senior",
        has_pockets=True,
        has_collar=True,
    ),
    "monochrome suit": _look(
        "{tone} suit, black collared shirt",
        ("suit", "black suit"),
        sporty=False,
        tones=("black",),
        lean="senior",
        has_pockets=True,
        has_collar=True,
    ),
    "monochrome turtleneck suit": _look(
        "{tone} suit, black turtleneck sweater",
        ("suit", "turtleneck"),
        sporty=False,
        tones=("black",),
        lean="senior",
        has_pockets=True,
    ),
    "wool coat": _look(
        "{tone} long wool coat, dark turtleneck sweater",
        ("coat", "overcoat", "turtleneck"),
        sporty=False,
        tones=("camel", "charcoal"),
        lean="senior",
        has_pockets=True,
    ),
    "luxury suede jacket": _look(
        "{tone} suede jacket, cashmere turtleneck sweater",
        ("jacket", "turtleneck"),
        sporty=False,
        tones=("dark brown", "charcoal"),
        lean="senior",
        has_pockets=True,
    ),
    "leather jacket and knit": _look(
        "{tone} leather jacket, dark crewneck sweater",
        ("leather jacket", "sweater"),
        sporty=False,
        tones=("dark brown", "black", "burgundy"),
        lean="young",
        has_pockets=True,
    ),
    "suede bomber": _look(
        "{tone} suede bomber jacket, dark crewneck sweater",
        ("bomber jacket", "jacket", "sweater"),
        sporty=False,
        tones=("camel", "olive", "dark brown"),
        lean="young",
        has_pockets=True,
    ),
    "corduroy jacket": _look(
        "{tone} corduroy jacket, collared shirt",
        ("jacket", "corduroy"),
        sporty=False,
        tones=("olive", "burgundy", "brown"),
        lean="young",
        has_pockets=True,
        has_collar=True,
    ),
    "knitted polo": _look(
        "{tone} long-sleeved knitted polo shirt, undershirt",
        ("polo shirt", "sweater"),
        sporty=False,
        tones=("olive", "charcoal", "beige"),
        lean="young",
        has_collar=True,
    ),
    "zip cardigan": _look(
        "{tone} zip-up knit cardigan, collared shirt",
        ("cardigan", "sweater"),
        sporty=False,
        tones=("burgundy", "beige", "dark brown"),
        lean="young",
        has_collar=True,
    ),
    "casual checked blazer": _look(
        "{tone} checked blazer, crewneck sweater",
        ("blazer", "sweater"),
        sporty=False,
        tones=("camel", "brown", "beige"),
        lean="young",
        has_pockets=True,
    ),
}
LOOKS.update(_AGENT_LOOKS)


PROPS: dict[str, Option] = {
    "none": Option(""),
    "whistle": Option("whistle around neck", 1, frozenset({"whistle", "whistle around neck"})),
    "lanyard": Option("lanyard, id card", 1, frozenset({"lanyard", "id card"})),
    "stethoscope": Option("stethoscope", 1, frozenset({"stethoscope"})),
    "wristwatch": Option("wristwatch", 1, frozenset({"wristwatch", "watch"})),
    "notebook": Option(
        "holding notebook, holding pen", 1, frozenset({"holding notebook", "notebook"})
    ),
    "microphone": Option("holding microphone", 1, frozenset({"holding microphone", "microphone"})),
    "clipboard": Option("holding clipboard", 1, frozenset({"holding clipboard", "clipboard"})),
    "smartphone": Option(
        "holding phone, smartphone", 1, frozenset({"holding phone", "phone", "smartphone"})
    ),
    "portfolio": Option(
        "holding briefcase, leather portfolio", 1, frozenset({"briefcase", "holding bag", "bag"})
    ),
    "earpiece": Option("earpiece", 1, frozenset({"earpiece"})),
    "messenger bag": Option("messenger bag", 1, frozenset({"shoulder bag", "bag"})),
    "shoulder bag": Option("shoulder bag", 1, frozenset({"shoulder bag", "bag"})),
    "satchel": Option("satchel", 1, frozenset({"satchel", "bag"})),
}
MEDIA_POSES = {"crossed": 2, "behind": 2, "hips": 1}
"""Arm poses for media roles without a prop in hand (keys of traits.POSE)."""


@dataclass(frozen=True, slots=True)
class Role:
    looks: Mapping[str, int]
    """Look name to weight."""
    props: Mapping[str, int]
    """Prop name to weight."""
    press_pass: int = 0
    """Percent of pictures with a press pass (lanyard) worn besides the prop (FEAT-020)."""


_OFFICE_ROLE = Role(
    {"blazer and shirt": 3, "shirt and knit": 2, "cardigan": 1},
    {"none": 3, "lanyard": 1},
)


_AGENT_ROLE = Role(
    dict.fromkeys(_AGENT_LOOKS, 1),
    {"smartphone": 3, "wristwatch": 2, "portfolio": 3, "none": 4},
)
_AGENT_GROUP_FACTOR = 4


ROLES: dict[str, Role] = {
    **dict.fromkeys(AGENT_ROLES, _AGENT_ROLE),
    "manager": Role(
        {
            "suit and tie": 3,
            "turtleneck and blazer": 2,
            "overcoat and suit": 2,
            "bench coat": 2,
            "track jacket": 2,
            "half-zip": 1,
            "open-collar blazer": 1,
        },
        {"none": 4, "wristwatch": 1},
    ),
    "coach": Role(
        {
            "track jacket": 3,
            "half-zip": 2,
            "hoodie and vest": 2,
            "polo and jacket": 2,
            "training vest": 1,
            "bench coat": 1,
        },
        {"none": 3, "whistle": 2, "lanyard": 1},
    ),
    "analyst": Role(
        {
            "shirt and knit": 3,
            "blazer and shirt": 2,
            "half-zip": 2,
            "cardigan": 1,
            "open-collar blazer": 1,
            "track jacket": 1,
        },
        {"none": 2, "lanyard": 2},
    ),
    "director": Role(
        {
            "suit and tie": 4,
            "three-piece suit": 2,
            "overcoat and suit": 2,
            "open-collar blazer": 2,
            "turtleneck and blazer": 1,
        },
        {"none": 3, "wristwatch": 1},
    ),
    "scout": Role(
        {
            "trench coat": 2,
            "field jacket": 2,
            "cardigan": 2,
            "shirt and knit": 1,
            "overcoat and suit": 1,
            "half-zip": 1,
        },
        {"none": 3, "lanyard": 1},
    ),
    "doctor": Role(
        {"lab coat and tie": 3, "lab coat and knit": 2, "shirt and knit": 1},
        {"stethoscope": 4, "lanyard": 1, "none": 1},
    ),
    "medical": Role(
        {
            "track jacket": 3,
            "polo shirt": 2,
            "training vest": 2,
            "half-zip": 2,
            "polo and jacket": 1,
        },
        {"none": 2, "lanyard": 2},
    ),
    "journalist": Role(
        {
            "open-collar blazer": 3,
            "shirt and knit": 2,
            "turtleneck and blazer": 2,
            "press cardigan": 2,
            "field jacket": 1,
            "press trench coat": 1,
        },
        # Notebook and microphone are the press cues in hand; the three bags together stay
        # at 5% as an occasional accent. The press pass is drawn on its own (FEAT-020).
        {
            "notebook": 24,
            "microphone": 10,
            "smartphone": 4,
            "earpiece": 2,
            "messenger bag": 1,
            "shoulder bag": 1,
            "satchel": 1,
            "none": 17,
        },
        press_pass=40,
    ),
    "press officer": Role(
        {
            "suit and tie": 2,
            "open-collar blazer": 2,
            "blazer and shirt": 2,
            "polo shirt": 1,
            "cardigan": 1,
        },
        {"lanyard": 3, "none": 2, "clipboard": 1},
    ),
    "personal assistant": _OFFICE_ROLE,
    **dict.fromkeys(CLUB_SUPPORT_ROLES, _OFFICE_ROLE),
    "staff": Role(  # a job the save does not name
        {
            "track jacket": 3,
            "half-zip": 1,
            "polo shirt": 1,
            "shirt and knit": 1,
            "suit and tie": 1,
        },
        {"none": 3, "lanyard": 1},
    ),
}

MEDIA_ROLES = frozenset(("journalist", *CLUB_MEDIA_ROLES, *AGENT_ROLES))
"""Wardrobe roles drawn with the media shot and backdrop (shoot.MEDIA_ROLE, FEAT-020)."""

# First matching word in a lower-case job label wins: specific jobs must precede broad
# titles ("loan manager" is a director, "head of youth development" a coach).
_JOB_WORDS = (
    ("journalist", "journalist"),
    ("press", "press officer"),
    ("personal assistant", "personal assistant"),
    ("doctor", "doctor"),
    ("physio", "medical"),
    ("scien", "medical"),
    ("scout", "scout"),
    ("analys", "analyst"),
    ("recruit", "analyst"),
    ("loan", "director"),
    ("coach", "coach"),
    ("youth", "coach"),
    ("director", "director"),
    ("chair", "director"),
    ("manager", "manager"),
)

SENIOR_TITLE_WORDS = ("head", "chief", "director", "chair")
SENIOR_FROM_AGE = 50
YOUNG_BELOW_AGE = 35
LEAN_FACTOR = 3
"""A look that leans to a person's seniority is this many times as likely."""


def role_for(job: str | None) -> str:
    """The wardrobe role for a staff job in words; "staff" when the save names none."""
    if is_first_team_manager(job):
        return "manager"
    if job is not None and job in (*CLUB_SUPPORT_ROLES, *AGENT_ROLES):
        return job
    if job:
        for word, role in _JOB_WORDS:
            if word in job:
                return role
    return "staff"


def shot_role(wardrobe_role: str, *, manager: bool = False) -> str:
    """The shot role (resolve_shot's `role`) for a staff or media wardrobe role."""
    if wardrobe_role in MEDIA_ROLES:
        return MEDIA_ROLE
    return "manager" if manager else "staff"


def seniority(job: str | None, age: int | None) -> str | None:
    """ "senior", "young" or None, from the job title and the real age."""
    if job and any(word in job for word in SENIOR_TITLE_WORDS):
        return "senior"
    if age is not None and age >= SENIOR_FROM_AGE:
        return "senior"
    if age is not None and age < YOUNG_BELOW_AGE:
        return "young"
    return None


_AGENT_TONE_FAMILIES = {
    "black": frozenset({"black"}),
    "charcoal": frozenset({"black", "grey"}),
    "camel": frozenset({"brown", "yellow"}),
    "navy blue": frozenset({"blue"}),
    "dark brown": frozenset({"brown"}),
    "brown": frozenset({"brown"}),
    "olive": frozenset({"green"}),
    "burgundy": frozenset({"red", "purple"}),
    "beige": frozenset({"brown", "white"}),
}
_TONE_FAMILIES = {
    tone: families((colour,)) for tone, colour in (("black", "black"), ("grey", "grey"))
}
"""Look tones (`{tone}`) that a cool backdrop could blend with, as backdrop families. A navy
tone is dark enough to stand apart from grey and blue-grey (FEAT-020)."""


@dataclass(frozen=True, slots=True)
class Outfit:
    """One picture's clothes for a member of my club's staff."""

    role: str
    look: str
    prop: str
    text: str
    sporty: bool
    rank: tuple[tuple[str, frozenset[str]], ...] = ()
    tone: str | None = None
    """The look's neutral colour (`{tone}`), None for a look without one."""
    home: Kit | None = None
    """The home kit whose colours dress it; the photo prompt words the same clothes."""

    custom: str = ""
    press_pass: bool = False
    """A press pass on a lanyard, worn besides `prop` (FEAT-020)."""
    has_pockets: bool = False
    has_collar: bool = False
    training_attire: bool = False

    @property
    def prop_in_headshot(self) -> bool:
        return prop_visible(self.prop, "face")

    def prop_visible(self, crop: str) -> bool:
        return prop_visible(self.prop, crop, agent=self.role in AGENT_ROLES)

    def words(self, *, headshot: bool = False, crop: str | None = None) -> str:
        """Prompt words for the clothes and any visible prop."""
        if self.custom:
            return self.custom
        if crop is None:
            crop = "face" if headshot else "waist"
        text = self.text
        if not self.prop_visible(crop):
            text = text.removesuffix(", " + PROPS[self.prop].words)
        return text.replace(", knee-length dress", "") if crop == "face" else text

    def backdrop_families(self) -> frozenset[str]:
        """Colour families the clothes show beside the head, for a media backdrop to avoid:
        the club's colours where the look wears them, and its neutral tone."""
        if self.role in AGENT_ROLES:
            return _AGENT_TONE_FAMILIES.get(self.tone or "", frozenset())
        if self.home is None:
            return frozenset()
        look = LOOKS[self.look]
        club = self.custom or look.colour_on or "{jacket}" in look.words
        tone = _TONE_FAMILIES.get(self.tone or "", frozenset())
        shown = (*self.home.shirt, *((self.home.trim,) if self.home.trim else ()))
        # Dark navy stands apart from a light grey or blue-grey backdrop.
        worn = families(tuple(c for c in shown if c != "navy")) if club else frozenset()
        return worn | tone

    def describe(self) -> str:
        if self.custom:
            return f"{self.role}, custom: {self.custom}"
        return f"{self.role}, {self.look}: {self.text}"

    def rank_tags(self) -> dict[str, frozenset[str]]:
        """Ranking only: what was asked for, to the tags that show it was drawn."""
        return {} if self.custom else dict(self.rank)


def track_jacket_words(kit: Kit) -> str:
    """The club track jacket in the home kit's shirt colours (and collar), long-sleeved."""
    return kit.jacket_words()


def colour_tags(colour: str, garment: str) -> frozenset[str]:
    """Tagger tags for a garment in one of the kit colours ("blue" -> "blue necktie")."""
    return frozenset(t.replace(" shirt", f" {garment}") for t in COLOURS[colour].shirt_tags)


def accent_colour(kit: Kit) -> str:
    """The first home colour that is not white, for a necktie or scarf; navy for all-white."""
    for colour in (*kit.shirt, *((kit.trim,) if kit.trim else ())):
        if colour != "white":
            return colour
    return "navy"


def _weighted(
    names: Mapping[str, int], favoured: frozenset[str] = frozenset()
) -> dict[str, Option]:
    return {
        name: Option("", weight * (LEAN_FACTOR if name in favoured else 1))
        for name, weight in names.items()
    }


@dataclass(frozen=True, slots=True)
class PreviousOutfit:
    version: int
    look: str | None = None
    tone: str | None = None


def outfit_for(
    home: Kit | None,
    job: str | None,
    age: int | None,
    base_seed: int,
    image_version: int,
    *,
    previous: PreviousOutfit | None = None,
    group: str | None = None,
    custom: str = "",
    crop: str | None = None,
) -> Outfit:
    """The clothes for one picture of a member of my club's staff. Same inputs, same outfit.

    `home` is the club's home kit (its colours); `job` the staff job in words, None where
    the save names none; `age` the real age. An out-of-frame prop is replaced by another
    choice from the role's weighted prop list before its words and ranking tags are built.
    Agents use their own colours and lean toward executive looks in Group A, casual in B.
    """
    role_name = role_for(job)
    role = ROLES[role_name]
    lean = seniority(job, age)
    favoured = frozenset(n for n in role.looks if lean and LOOKS[n].lean == lean)
    looks = _weighted(role.looks, favoured)
    if role_name in AGENT_ROLES:
        group_lean = "senior" if group and group.lower() == "a" else "young"
        looks = {
            name: replace(
                option,
                weight=option.weight * _AGENT_GROUP_FACTOR,
            )
            if LOOKS[name].lean == group_lean
            else option
            for name, option in looks.items()
        }
    previous_look = None
    if previous is not None:
        # A previous seasonal selection may itself have excluded a look. Older pictures
        # without wardrobe metadata use the original deterministic selection.
        previous_look = previous.look or pick(looks, "outfit", base_seed, previous.version, "look")
        if len(looks) > 1:
            looks.pop(previous_look, None)
    look_name = pick(looks, "outfit", base_seed, image_version, "look")
    prop_name = pick(_weighted(role.props), "outfit", base_seed, image_version, "prop")
    agent = role_name in AGENT_ROLES
    if crop is not None and not prop_visible(prop_name, crop, agent=agent):
        allowed = {
            name: weight
            for name, weight in role.props.items()
            if prop_visible(name, crop, agent=agent)
        }
        prop_name = (
            pick(_weighted(allowed), "outfit", base_seed, image_version, "prop substitute", crop)
            if allowed
            else "none"
        )
    tones = {t: Option(t) for t in LOOKS[look_name].tones}
    if previous and previous_look == look_name and len(tones) > 1:
        last_tone = previous.tone or pick(tones, "outfit", base_seed, previous.version, "tone")
        tones.pop(last_tone, None)
    tone = pick(tones, "outfit", base_seed, image_version, "tone") if tones else None
    press_pass = (
        prop_name != "lanyard"
        and derive_seed("outfit", base_seed, image_version, "press pass") % 100 < role.press_pass
    )
    outfit = dress(home, role_name, look_name, prop_name, tone, press_pass=press_pass)
    if custom and role_name not in AGENT_ROLES:
        if home is None:
            raise ValueError("a custom staff outfit requires a home kit")
        words = fill_colours(
            custom, COLOURS[home.shirt[0]].words, COLOURS[accent_colour(home)].words
        )
        return replace(outfit, custom=words)
    return outfit


def media_pose(outfit: Outfit, base_seed: int, image_version: int) -> str:
    """The pose for media roles: none with a prop in hand, else a calm one.

    The key of traits.POSE, or "" for no arm pose.
    """
    if outfit.prop in HELD_PROPS:
        return ""
    poses = {name: Option(POSE[name].words, weight) for name, weight in MEDIA_POSES.items()}
    return pick(poses, "media pose", base_seed, image_version)


def staff_shot_for(
    outfit: Outfit,
    base_seed: int,
    image_version: int,
    *,
    framing: str,
    mode: str = "faithful",
    role: str = "staff",
    hair_tuckable: bool = False,
    wearing_glasses: bool = False,
    model: str | None = None,
) -> ResolvedShot:
    """Compose a staff, manager or media shot around its crop-compatible outfit."""
    return resolve_shot(
        base_seed,
        image_version,
        model=model,
        framing=framing,
        mode=mode,
        role=role,
        has_pockets=outfit.has_pockets,
        has_collar=outfit.has_collar,
        training_attire=outfit.training_attire,
        hair_tuckable=hair_tuckable,
        wearing_glasses=wearing_glasses,
        prop=outfit.prop,
        agent=outfit.role in AGENT_ROLES,
    )


def dress(
    home: Kit | None,
    role: str,
    look_name: str,
    prop_name: str = "none",
    tone: str | None = None,
    *,
    press_pass: bool = False,
) -> Outfit:
    """One look and prop in the home kit's colours; `tone` defaults to the look's first.

    `press_pass` adds a lanyard before the prop, whose words stay last (a hidden or held
    prop's words are removed from the end)."""
    if role in AGENT_ROLES:
        if look_name not in _AGENT_LOOKS or prop_name not in _AGENT_ROLE.props:
            raise ValueError("agent outfits require an off-club look and prop")
        home = None
        press_pass = False
    look, prop = LOOKS[look_name], PROPS[prop_name]
    if look.tones and tone not in look.tones:
        if tone is not None:
            raise ValueError(f"{look_name!r} has no tone {tone!r}")
        tone = look.tones[0]
    jacket = "{jacket}" in look.words
    rank: list[tuple[str, frozenset[str]]] = [("outfit", look.tags)]
    colours = {}
    if home is not None:
        club, accent = home.shirt[0], accent_colour(home)
        colours = {
            "club": COLOURS[club].words,
            "accent": COLOURS[accent].words,
            "jacket": track_jacket_words(home) if jacket else "",
        }
        if jacket:
            for i, colour in enumerate(dict.fromkeys(home.shirt), 1):
                rank.append((f"jacket colour {i}", colour_tags(colour, "jacket")))
        elif look.colour_on:
            colour = accent if "{accent}" in look.words else club
            rank.append(("club colour", colour_tags(colour, look.colour_on)))
    elif role not in AGENT_ROLES:
        raise ValueError("a staff outfit requires a home kit")
    text = look.words.format(tone=tone or "", **colours)
    press_pass = press_pass and prop_name != "lanyard"
    badge = PROPS["lanyard"]
    if press_pass:
        rank.append(("press pass", badge.tags))
    if prop.tags:
        rank.append(("prop", prop.tags))
    return Outfit(
        role=role,
        look=look_name,
        prop=prop_name,
        text=", ".join(p for p in (text, badge.words if press_pass else "", prop.words) if p),
        press_pass=press_pass,
        sporty=look.sporty,
        rank=tuple(rank),
        tone=tone if look.tones else None,
        home=home,
        has_pockets=look.has_pockets,
        has_collar=look.has_collar,
        training_attire=look.training_attire,
    )
