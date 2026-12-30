"""Deterministic portrait composition, player kit looks and backdrops.

Players, staff, media and Studio managers share the camera and gesture selector.
Each shot uses the sheet's base seed and image version. Favourite kit style uses the
base seed alone. The original two-axis pose bank remains available for legacy shoots.
Seasonal weights use the in-game date. Winter accessories are excluded so portraits fit
any season; armbands favour older players because captaincy is unavailable in the save.

Poses that obscure the face or lower the head are rare to protect framing and QC. Backdrops
avoid hair and clothing colour families so the figure scan can separate the subject, and
favour unworn home-kit colours. Kit colour and look tags rank candidates only.

This fixed vocabulary enforces fully clothed, non-sexual sports portraits: full football
tops, never cropped, sleeveless or open over skin. Open jackets always cover a kit shirt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date
from typing import Any

from kitshot.core.kit_values import (
    HELD_PROPS,
    Kit,
    families,
    gloves_in_crop,
    prop_visible,
    validate_crop,
)
from kitshot.core.man_traits import GREY_AFTER_YEARS, ManSheet
from kitshot.core.settings_values import IMAGE_MODELS, PALETTE_MODES
from kitshot.core.swatch import swatch_by_id
from kitshot.core.traits import Option, SheetAppearance, derive_seed, pick


def _o(words: str, weight: int = 1, *tags: str) -> Option:
    return Option(words, weight, frozenset(tags))


@dataclass(frozen=True, slots=True)
class Look:
    """One full football top and the actions its visible garments support."""

    words: str
    """Prompt words. `{shirt}` is the kit's shirt, `{jacket}` the track jacket in the kit's
    colours, `{sleeves}` the kit's usual sleeves (short; long for a goalkeeper)."""
    tags: frozenset[str]
    """Tagger tags that show the look was drawn; any one counts. Ranking only."""
    jacket: bool
    """A training or warm-up top: hands may go in its pockets; no extra, no shorts."""
    outfield: int
    """Weight for an outfield player."""
    keeper: int
    """Weight for a goalkeeper."""
    has_pockets: bool = False
    has_collar: bool = False
    training_attire: bool = False


def _look(
    words: str,
    tag: str,
    *,
    outfield: int,
    keeper: int,
    jacket: bool = False,
    has_pockets: bool = False,
    has_collar: bool = False,
    training_attire: bool = False,
) -> Look:
    return Look(
        words,
        frozenset({tag}),
        jacket,
        outfield,
        keeper,
        has_pockets=has_pockets,
        has_collar=has_collar,
        training_attire=training_attire,
    )


LOOKS: dict[str, Look] = {
    "short sleeves": _look("{shirt}, short sleeves", "short sleeves", outfield=6, keeper=2),
    "long sleeves": _look("{shirt}, long sleeves", "long sleeves", outfield=2, keeper=6),
    "layered sleeves": _look("{shirt}, layered sleeves", "layered sleeves", outfield=1, keeper=1),
    "collared shirt": _look(
        "{shirt}, collared shirt, {sleeves}",
        "collared shirt",
        outfield=1,
        keeper=1,
        has_collar=True,
    ),
    "track jacket": _look(
        "{jacket}, long sleeves",
        "track jacket",
        jacket=True,
        outfield=1,
        keeper=1,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
    ),
    "open jacket": _look(
        "{jacket}, open jacket, {shirt}",
        "open jacket",
        jacket=True,
        outfield=1,
        keeper=1,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
    ),
    "high collar": _look(
        "{jacket}, high collar, zipper",
        "high collar",
        jacket=True,
        outfield=1,
        keeper=1,
        has_pockets=True,
        has_collar=True,
        training_attire=True,
    ),
}

EXTRAS: dict[str, Option] = {
    "none": _o("", 20),
    "wristband": _o("wristband", 2, "wristband"),
    "armband": _o("armband", 1, "armband"),
}
SENIOR_FROM_AGE = 30
SENIOR_ARMBAND = 3
"""The armband's weight for a player of SENIOR_FROM_AGE or over (1 for younger players)."""


def _framed_extra(extra: str, crop: str) -> str:
    """Only the upper armband fits above the waist, and only in an upper-body crop."""
    return extra if crop == "waist" or (crop == "upper" and extra == "armband") else "none"


@dataclass(frozen=True, slots=True)
class KitLook:
    """What a player wears in one picture: the kit, worn in one look, and an extra."""

    kit: Kit
    look: str
    extra: str = "none"

    def words(
        self, *, headshot: bool = False, crop: str | None = None, gesture: str | None = None
    ) -> str:
        """Prompt words for the clothes visible in the shot."""
        if crop is None:
            crop = "face" if headshot else "waist"
        validate_crop(crop)
        kit, look = self.kit, LOOKS[self.look]
        body = look.words.format(
            shirt=kit.shirt_words(include_trim=self.look != "open jacket"),
            jacket=kit.jacket_words(),
            sleeves="long sleeves" if kit.goalkeeper else "short sleeves",
        )
        parts = ["goalkeeper", body] if kit.goalkeeper else [body]
        if kit.goalkeeper and gloves_in_crop(crop, gesture):
            parts.append(kit.gloves_words())
        if not kit.goalkeeper and not look.jacket and crop == "waist":
            parts.append(kit.shorts_words())
        parts.append(EXTRAS[_framed_extra(self.extra, crop)].words)
        return ", ".join(p for p in parts if p)

    def rank_tags(self) -> dict[str, frozenset[str]]:
        """Ranking only: the kit's colours on the garment that shows them, the look and the
        extra, each to the tags that show it was drawn."""
        look = LOOKS[self.look]
        garment = "jacket" if look.jacket and self.look != "open jacket" else "shirt"
        rank = {
            f"{garment} colour {i}": g for i, g in enumerate(self.kit.shirt_tag_groups(garment), 1)
        }
        rank["look"] = look.tags
        if EXTRAS[self.extra].tags:
            rank["extra"] = EXTRAS[self.extra].tags
        return rank

    def describe(self) -> str:
        extra = "" if self.extra == "none" else f", {self.extra}"
        return f"{self.kit.describe()}; {self.look}{extra}"


ARMS: dict[str, Option] = {
    "crossed": _o("crossed arms", 3, "crossed arms"),
    "hips": _o("hands on own hips", 3, "hands on own hips"),
    "behind": _o("arms behind back", 3, "arms behind back"),
    "ball": _o("holding ball, soccer ball", 2, "holding ball"),
    "thumb": _o("thumbs up", 1, "thumbs up"),
    "v": _o("v", 1, "v"),
    "pockets": _o("hands in pockets", 3, "hands in pockets"),
    "gloves": _o("adjusting gloves", 3, "adjusting gloves"),
}
JACKET_ARMS = frozenset({"pockets"})
"""Only with a training or warm-up top."""
KEEPER_ARMS = frozenset({"gloves"})
"""Only for a goalkeeper."""

ANGLES: dict[str, Option] = {
    "front": _o("", 8),
    "side": _o("from side", 3, "from side"),  # the framing asks for "looking at viewer"
    "tilt": _o("head tilt", 3, "head tilt"),
    "contrapposto": _o("contrapposto", 3, "contrapposto"),
    "below": _o("from below", 1, "from below"),
}

# These weights and seed preserve the established per-picture camera distance.
_VARIED_CROPS = {"upper": _o("", 2), "bust": _o(""), "waist": _o("")}
# Every varied shot looks at the viewer (FEAT-016): an off-camera gaze weakened the portrait.
LOOK_BACK_PERCENT = 16
"""Shots whose torso turns away while the face looks back over the near shoulder."""
LEAN_PERCENT = 12
_ORIENTATION = {"front": _o("", 55), "three_quarter": _o("", 45)}
_PLAIN_ORIENTATION = {
    "front": _o("", 40),
    "slight_left": _o("", 15),
    "slight_right": _o("", 15),
    "three_quarter": _o("", 30),
}
"""Z-Image-Turbo's plain profiles stay varied through a subtle turn either way."""
# A mild low angle is kept on photo models; a steep one cost more proportion than it added.
_ELEVATION = {
    "faithful": {"above": _o("", 5), "below": _o("", 2), "eye": _o("", 93)},
    "expressive": {"above": _o("", 7), "below": _o("", 2), "eye": _o("", 91)},
}

PLAIN_POSE_MODELS = frozenset({"zimage_turbo"})
"""Models drawn with the pruned hand gestures and more plain upper-body profiles (FEAT-016)."""
MIRROR_MODELS = frozenset({"zimage_turbo"})
"""Models whose heads lean to one side, mirrored in MIRROR_PERCENT of pictures (FEAT-016)."""
MIRROR_PERCENT = 30


def illustration_model(model: str | None) -> bool:
    """Whether the named image model draws illustrations; None (a direct call) does not."""
    return model is not None and not IMAGE_MODELS[model].photo


def mirrored_picture(
    base_seed: int, image_version: int, *, model: str | None, directional: bool = False
) -> bool:
    """Whether the final picture is flipped left to right. Same inputs, same answer.

    `directional` marks a picture whose sides matter (one eye's colour, a diagonal sash);
    it is never mirrored.
    """
    if model not in MIRROR_MODELS or directional:
        return False
    return derive_seed("mirror", base_seed, image_version) % 100 < MIRROR_PERCENT


MEDIA_ROLE = "media"
"""The shot role of journalists, press officers and personal assistants (FEAT-020): one
steady upper-body standing composition, recognisable press props and cool backdrops."""


def shot_crop(base_seed: int, image_version: int, *, framing: str, role: str = "player") -> str:
    """Select the picture's crop, also used to frame props before dressing staff.

    Media are recurring contacts rather than a rotating squad, so a varied media shot is
    always the upper body (FEAT-020): bust crops pulled them into tight close-ups.
    """
    if framing == "face":
        return "face"
    if framing == "varied":
        if role == MEDIA_ROLE:
            return "upper"
        return pick(_VARIED_CROPS, "portrait framing", base_seed, image_version)
    raise ValueError(f"unknown portrait framing {framing!r}")


@dataclass(frozen=True, slots=True)
class _Gesture:
    """Two projections of one action and its mode weights, in half-weight units."""

    tag: str
    sentence: str
    faithful: int
    expressive: int


_GESTURES = {
    "none": _Gesture("", "", 8, 8),
    "crossed": _Gesture("crossed arms", "The forearms are folded at chest height.", 8, 8),
    "chest": _Gesture("hand on own chest", "One hand rests flat against the upper chest.", 8, 8),
    "hips": _Gesture("hands on own hips", "Both hands rest on the hips.", 8, 8),
    "pockets": _Gesture("hands in pockets", "The hands rest inside visible pockets.", 8, 8),
    # Only in a steady composition (see resolve_shot): a ball broke proportions in hard ones.
    "ball": _Gesture(
        "holding ball, soccer ball", "A soccer ball is cradled against the torso.", 4, 4
    ),
    "gloves": _Gesture("adjusting gloves", "One hand adjusts the fit of a goalkeeper glove.", 8, 8),
    "chin": _Gesture("hand on own chin", "The knuckles rest lightly under the chin.", 4, 6),
    "cheek": _Gesture("finger to cheek", "One fingertip touches the cheek.", 4, 4),
    "raised_fist": _Gesture(
        "raised fist", "One closed fist is raised beside the upper chest.", 4, 6
    ),
    "towel": _Gesture(
        "towel around neck", "A training towel rests around the neck over the shirt.", 4, 4
    ),
    "collar": _Gesture("adjusting collar", "One hand straightens the collar.", 4, 4),
    "adjust_glasses": _Gesture(
        "adjusting eyewear", "One hand adjusts the temple of the glasses.", 4, 4
    ),
    "hair_tuck": _Gesture("hair tucking", "One hand tucks a lock of hair behind the ear.", 2, 6),
    # Danbooru's "arms behind head" is a pin-up pose (armpits, raised hem): the tag
    # dialect draws no gesture for it, while sentences keep the relaxed description.
    "behind_head": _Gesture("", "The hands rest behind the head, elbows out to either side.", 2, 2),
    "v": _Gesture("v", "One hand makes a small peace sign at shoulder level.", 1, 6),
    "thumbs_up": _Gesture("thumbs up", "One hand gives a thumbs-up at shoulder level.", 1, 6),
    "salute": _Gesture("salute", "One hand gives a short salute clear of the eyes.", 0, 4),
    "wave": _Gesture("waving", "One open hand waves at shoulder level.", 0, 4),
    # Assigned its own quota among waist shots with a compatible orientation and free hands.
    "behind": _Gesture(
        "arms behind back", "The arms rest behind the waist, shoulders relaxed.", 0, 0
    ),
}
_CROP_GESTURES = {
    "face": ("none",),
    "bust": ("none", "chest", "chin", "cheek", "hair_tuck", "adjust_glasses", "v", "thumbs_up", "salute"),
    "upper": ("none", "crossed", "chest", "raised_fist", "behind_head", "ball", "v", "thumbs_up",
              "wave", "collar", "towel", "gloves", "chin"),
    "waist": ("none", "hips", "pockets", "ball", "crossed", "gloves"),
}  # fmt: skip
_PLAYER_GESTURES = {
    "ball",
    "salute",
    "wave",
    "behind_head",
    "raised_fist",
    "v",
    "thumbs_up",
    "cheek",
}
_MEDIA_GESTURES = ("none", "crossed", "chest", "collar", "adjust_glasses")
"""A media figure's free hands (FEAT-020): a hand on the chin or tucking hair broke the
professional press posture."""
_PLAIN_POSE_WEIGHTS = {
    "none": 16,
    "chest": 1,
    "ball": 2,
    "chin": 0,
    "cheek": 0,
    "behind_head": 0,
    "v": 1,
}
"""PLAIN_POSE_MODELS' weights in every mode: Z-Image-Turbo drew these hands awkwardly, and
drew the V sign too often in stylized and free shots (FEAT-017)."""


def gesture_weights(
    crop: str,
    *,
    mode: str,
    role: str,
    has_pockets: bool = False,
    has_collar: bool = False,
    training_attire: bool = False,
    has_gloves: bool = False,
    hair_tuckable: bool = False,
    wearing_glasses: bool = False,
    model: str | None = None,
    steady: bool = True,
) -> dict[str, Option]:
    """Eligible ordinary actions for a front or three-quarter shot with free hands.

    `steady` is a front-facing, eye-level, upright composition: only it may hold a ball.
    An illustrated keeper never holds one: gloves and a ball broke Animagine's framing
    (FEAT-017).
    """
    allowed = {
        "pockets": has_pockets,
        "collar": has_collar,
        "towel": training_attire,
        "gloves": role == "keeper" and has_gloves,
        "hair_tuck": hair_tuckable,
        "adjust_glasses": wearing_glasses,
        "ball": steady and not (role == "keeper" and illustration_model(model)),
    }
    overrides = _PLAIN_POSE_WEIGHTS if model in PLAIN_POSE_MODELS else {}
    athlete = role in ("player", "keeper")
    options = {}
    names = _MEDIA_GESTURES if role == MEDIA_ROLE else _CROP_GESTURES[crop]
    for name in names:
        if not allowed.get(name, True) or (not athlete and name in _PLAYER_GESTURES):
            continue
        action = _GESTURES[name]
        weight = action.faithful if mode == "faithful" else action.expressive
        weight = overrides.get(name, weight)
        if weight:
            options[name] = Option(action.tag, weight)
    return options


_CROP_WORDS = {
    "face": ("portrait, head and shoulders", "The portrait frames the head and shoulders."),
    "bust": ("chest up, portrait", "The frame starts at mid-chest."),
    "upper": ("upper body", "The frame includes the upper torso and elbows."),
    "waist": ("waist up", "The frame includes the waistband with room for the hands."),
}
_ORIENTATION_WORDS = {
    "front": ("front view", "facing the camera"),
    "three_quarter": (
        "three-quarter view",
        "standing with shoulders at a shallow angle to the camera",
    ),
    "slight_left": (
        "facing slightly left",
        "facing slightly left, shoulders almost square to the camera",
    ),
    "slight_right": (
        "facing slightly right",
        "facing slightly right, shoulders almost square to the camera",
    ),
    "look_back": (
        "looking back, looking over shoulder",
        "turned away with the face looking back over the near shoulder",
    ),
}
_GAZE_WORDS = {
    "viewer": ("looking at viewer", "eyes meet the lens"),
    # Never selected since FEAT-016; older pictures record them and a shot can still say them.
    "side": ("looking to the side", "eyes glance just off camera"),
    "away": ("looking away", "gaze turns toward a point beside the photographer"),
}
_ELEVATION_WORDS = {
    "eye": ("", "The lens is at eye level."),
    "above": ("from above", "The lens is slightly above eye level."),
    "below": ("from below", "The lens is a touch below eye level, almost level with the eyes."),
}
_HELD_WORDS = {
    "microphone": (
        "holding microphone",
        "{subject} {holds} a handheld microphone in one hand at chest height.",
    ),
    "notebook": (
        "holding notebook, holding pen",
        (
            "{subject} {holds} an open notebook in one hand in front of {possessive} chest"
            " and a pen in the other."
        ),
    ),
    "clipboard": (
        "holding clipboard",
        "{subject} {holds} a clipboard in one hand in front of {possessive} chest.",
    ),
    "smartphone": (
        "holding phone, smartphone",
        "{subject} {holds} a smartphone in one hand at chest height.",
    ),
    "portfolio": (
        "holding briefcase, leather portfolio",
        "{subject} {holds} a leather portfolio case against {possessive} chest.",
    ),
}
"""Tags, and an active sentence (FEAT-020: passive "is held" sentences drew loose props)."""
_STEADY_ORIENTATIONS = frozenset({"front", "slight_left", "slight_right"})
_MEDIA_FRAME_SENTENCE = "The frame includes the standing upper body down to the waist."
"""A media shot's upper-body crop in words: one sentence, as the sentence prompts split it."""


@dataclass(frozen=True, slots=True)
class ResolvedShot:
    """The camera, posture and framed prop shared by every candidate for one picture."""

    crop: str
    gaze: str = "viewer"
    elevation: str = "eye"
    orientation: str = "front"
    lean: str = "none"
    tilt: str = "none"
    gesture: str = "none"
    prop: str = "none"
    role: str = "player"
    mode: str = "faithful"

    @property
    def horizontal_view(self) -> str:
        """The camera sees the face at a shallow angle when the torso turns away."""
        return "three_quarter" if self.orientation == "look_back" else self.orientation

    def _posture_tags(self) -> tuple[str, ...]:
        """Elevation, lean, head tilt and the selected gesture in prompt order."""
        return (
            _ELEVATION_WORDS[self.elevation][0],
            "leaning forward" if self.lean == "forward" else "",
            "head tilt" if self.tilt == "head_tilt" else "",
            _GESTURES[self.gesture].tag,
        )

    def pose_tag_words(self) -> str:
        """Tags to add when the prompt builder already supplies framing, gaze and props."""
        orientation = _ORIENTATION_WORDS[self.orientation][0] if self.orientation != "front" else ""
        return ", ".join(filter(None, (orientation, *self._posture_tags())))

    @property
    def standing(self) -> bool:
        """A media shot says the figure stands, which keeps the waist-line framing."""
        return self.role == MEDIA_ROLE and self.crop == "upper"

    def prop_tag_words(self, *, agent: bool = False) -> str:
        if agent and self.prop == "wristwatch":
            return "wristwatch"
        return _HELD_WORDS.get(self.prop, ("", ""))[0]

    def tag_words(self, *, include_prop: bool = True) -> str:
        """Compose illustration tags from the effective choices in camera-to-action order."""
        words = (
            _CROP_WORDS[self.crop][0],
            _ORIENTATION_WORDS[self.orientation][0],
            _GAZE_WORDS[self.gaze][0],
            "standing" if self.standing else "",
            *self._posture_tags(),
            self.prop_tag_words() if include_prop else "",
        )
        return ", ".join(filter(None, words))

    def prop_sentence_words(self, pronoun: str, *, agent: bool = False) -> str:
        """A prop action in a sentence, with a concise first-chunk form for agents."""
        subject = pronoun.lower()
        possessive = {"he": "his", "she": "her", "they": "their"}[subject]
        if agent and self.prop == "wristwatch":
            return f"{possessive.capitalize()} wristwatch is clearly visible at chest height."
        template = _HELD_WORDS.get(self.prop, ("", ""))[1]
        if agent and self.prop == "smartphone":
            template = "{subject} {holds} a smartphone at chest height."
        return template.format(
            subject=subject.capitalize(),
            holds="hold" if subject == "they" else "holds",
            possessive=possessive,
        )

    def sentence_words(self, pronoun: str = "they", *, include_prop: bool = True) -> str:
        """Describe the same composition in sentences for he, she or singular they."""
        subject = pronoun.lower()
        possessive = {"he": "His", "she": "Her", "they": "Their"}[subject]
        verb = "are" if subject == "they" else "is"
        sentences = (
            _MEDIA_FRAME_SENTENCE if self.standing else _CROP_WORDS[self.crop][1],
            _ELEVATION_WORDS[self.elevation][1],
            f"{subject.capitalize()} {verb} {_ORIENTATION_WORDS[self.orientation][1]}.",
            f"{possessive} {_GAZE_WORDS[self.gaze][1]}.",
            "The upper body leans a little toward the camera." if self.lean == "forward" else "",
            "The head tips slightly to one side." if self.tilt == "head_tilt" else "",
            _GESTURES[self.gesture].sentence,
            self.prop_sentence_words(subject) if include_prop else "",
        )
        return " ".join(filter(None, sentences))

    def context(self) -> dict[str, str]:
        """JSON-ready framing and effective directions, including a held prop when present."""
        return {
            "crop": self.crop,
            "gaze": self.gaze,
            "elevation": self.elevation,
            "horizontal_view": self.horizontal_view,
            "orientation": self.orientation,
            "lean": self.lean,
            "tilt": self.tilt,
            "gesture": self.gesture,
            "prop": self.prop,
            "role": self.role,
            "mode": self.mode,
        }

    def to_pose(self) -> Pose:
        """Expose the shot to existing pose and render-record callers."""
        return Pose(self.gesture, self.orientation, self)


def resolve_shot(
    base_seed: int,
    image_version: int,
    *,
    framing: str = "varied",
    mode: str = "faithful",
    role: str = "player",
    has_pockets: bool = False,
    has_collar: bool = False,
    training_attire: bool = False,
    has_gloves: bool = False,
    hair_tuckable: bool = False,
    wearing_glasses: bool = False,
    prop: str = "none",
    agent: bool = False,
    model: str | None = None,
) -> ResolvedShot:
    """Resolve one repeatable composition from the subject and the clothes actually worn.

    `model` (a key of IMAGE_MODELS) applies that model's camera and gesture rules: an
    illustration model keeps the lens at eye level and the body upright, and
    PLAIN_POSE_MODELS prune hand gestures and add subtle left and right turns. A media
    shot (MEDIA_ROLE) is always eye level and upright and never looks back (FEAT-020).
    """
    if mode not in PALETTE_MODES:
        raise ValueError(f"unknown palette mode {mode!r}")
    crop = shot_crop(base_seed, image_version, framing=framing, role=role)
    prop = prop if prop and prop_visible(prop, crop, agent=agent and role == MEDIA_ROLE) else "none"
    if crop == "face":
        return ResolvedShot(crop, prop=prop, role=role, mode=mode)

    parts = ("shot", base_seed, image_version)
    illustration = illustration_model(model)
    media = role == MEDIA_ROLE
    elevation = (
        "eye"
        if illustration or media
        else pick(
            _ELEVATION["faithful" if mode == "faithful" else "expressive"], *parts, "elevation"
        )
    )
    look_back = not media and derive_seed(*parts, "look back") % 100 < LOOK_BACK_PERCENT
    orientations = _PLAIN_ORIENTATION if model in PLAIN_POSE_MODELS else _ORIENTATION
    orientation = "look_back" if look_back else pick(orientations, *parts, "orientation")
    leans = not illustration and not media and not look_back
    lean = "forward" if leans and derive_seed(*parts, "lean") % 100 < LEAN_PERCENT else "none"
    tilt = "head_tilt" if not look_back and derive_seed(*parts, "tilt") % 100 < 15 else "none"
    steady = orientation in _STEADY_ORIENTATIONS and elevation == "eye" and lean == "none"

    gesture = "none"
    if agent and media and prop == "wristwatch":
        # Crossed arms keep the wrist in the standing upper-body crop.
        gesture = "crossed"
    elif not look_back and prop not in HELD_PROPS:
        if crop == "waist" and derive_seed(*parts, "behind") % 100 < 7:
            gesture = "behind"
        else:
            options = gesture_weights(
                crop,
                mode=mode,
                role=role,
                has_pockets=has_pockets,
                has_collar=has_collar,
                training_attire=training_attire,
                has_gloves=has_gloves,
                hair_tuckable=hair_tuckable,
                wearing_glasses=wearing_glasses,
                model=model,
                steady=steady,
            )
            if options:
                gesture = pick(options, *parts, "gesture")
    return ResolvedShot(
        crop=crop,
        elevation=elevation,
        orientation=orientation,
        lean=lean,
        tilt=tilt,
        gesture=gesture,
        prop=prop,
        role=role,
        mode=mode,
    )


def studio_shot(
    base_seed: int,
    image_version: int,
    *,
    framing: str = "varied",
    mode: str = "faithful",
    has_pockets: bool = False,
    has_collar: bool = False,
    training_attire: bool = False,
    hair_tuckable: bool = False,
    wearing_glasses: bool = False,
    model: str | None = None,
) -> ResolvedShot:
    """Choose a Studio composition. Catalog outfits supply their known garment flags."""
    return resolve_shot(
        base_seed,
        image_version,
        framing=framing,
        mode=mode,
        role="studio",
        has_pockets=has_pockets,
        has_collar=has_collar,
        training_attire=training_attire,
        hair_tuckable=hair_tuckable,
        wearing_glasses=wearing_glasses,
        model=model,
    )


@dataclass(frozen=True, slots=True)
class Pose:
    """Arms and angle for a legacy shoot, or a projection of a resolved composition."""

    arms: str
    angle: str = "front"
    shot: ResolvedShot | None = None

    def words(self) -> str:
        """The pose clause consumed by the existing portrait prompt builders."""
        if self.shot is not None:
            return self.shot.pose_tag_words()
        return ", ".join(p for p in (ARMS[self.arms].words, ANGLES[self.angle].words) if p)

    def describe(self) -> str:
        """The arms and angle recorded in logs and render metadata."""
        return f"{self.arms}, {self.angle}"


@dataclass(frozen=True, slots=True)
class BackdropColour:
    words: str
    weight: int
    families: frozenset[str]
    """Colour families (core.kit_values.COLOURS) this backdrop would blend with."""


def _bg(name: str, weight: int = 1, family: str | None = None) -> BackdropColour:
    return BackdropColour(f"{name} background", weight, frozenset({family or name}))


BACKDROP_COLOURS: dict[str, BackdropColour] = {
    "grey": _bg("grey", 4),
    "blue": _bg("blue"),
    "red": _bg("red"),
    "yellow": _bg("yellow"),
    "green": _bg("green"),
    "purple": _bg("purple"),
    "orange": _bg("orange"),
    "pink": _bg("pink"),
    # Reserved for multi-colour kits and two-tone hair that exhaust the usual palette.
    "white": _bg("white", 0),
    "black": _bg("black", 0),
    # Media only (MEDIA_BACKDROP_WEIGHTS). Blue-grey is the cool alternative where grey
    # hair rules out grey; charcoal and off-white are neutral reserves.
    "blue-grey": _bg("blue-grey", 0, "blue"),
    "charcoal": _bg("charcoal", 0, "black"),
    "off-white": _bg("off-white", 0, "white"),
    "warm grey": _bg("warm grey", 0, "grey"),
    "sand": _bg("sand", 0, "brown"),
    "ivory": _bg("ivory", 0, "white"),
}
_MEDIA_ONLY_COLOURS = frozenset(
    {"blue-grey", "charcoal", "off-white", "warm grey", "sand", "ivory"}
)
AGENT_BACKDROP_WEIGHTS = {"warm grey": 4, "sand": 3, "ivory": 2, "charcoal": 1}
"""A neutral or warm off-club studio palette for agents and intermediaries."""
MEDIA_BACKDROP_WEIGHTS = {"grey": 4, "blue-grey": 2, "charcoal": 0, "off-white": 0}
"""A media backdrop's cool, understated press-room palette (FEAT-020). Steel blue drew a
saturated sky blue on Animagine and was dropped; black read as a dramatic void, so charcoal
then off-white are the reserves when hair and clothes rule out grey and blue-grey."""
BACKDROP_KINDS: dict[str, Option] = {
    "plain": _o("", 6),
    "gradient": _o("gradient background", 3, "gradient background"),
    "two-tone": _o("two-tone background", 1, "two-tone background"),
}
MEDIA_BACKDROP_KINDS = ("plain", "gradient")
"""No two-tone media backdrop: a hard split clashed with the press-room tone (FEAT-020)."""
CLUB_FACTOR = 3
"""A backdrop colour of the club's home kit, not worn in the picture, is this much likelier."""

HAIR_FAMILIES: dict[str, frozenset[str]] = {
    "black": frozenset({"black"}),
    "brown": frozenset({"brown"}),
    "blonde": frozenset({"yellow"}),
    "red": frozenset({"red", "orange"}),
    "silver": frozenset({"grey", "white"}),
    "pink": frozenset({"pink"}),
    "blue": frozenset({"blue"}),
    "aqua": frozenset({"blue", "green"}),
    "green": frozenset({"green"}),
    "purple": frozenset({"purple"}),
    "white": frozenset({"white", "grey"}),
    # A man's (man_traits.HAIR_COLOUR) where its name differs from a woman's.
    "dark brown": frozenset({"brown"}),
    "light brown": frozenset({"brown"}),
    "blond": frozenset({"yellow"}),
    "ginger": frozenset({"red", "orange"}),
    "grey": frozenset({"grey", "white"}),
}
"""Hair colour (traits.HAIR_COLOUR, man_traits.HAIR_COLOUR) to the backdrop families it would
blend with."""

# Swatches name dyed accents by shade. Some, such as indigo, straddle two backdrop hues.
_ACCENT_FAMILIES = {
    shade: frozenset(colours)
    for colours, shades in (
        (("grey", "white"), ("pearl", "silver", "steel grey")),
        (("green", "grey", "white"), ("mint silver",)),
        (
            ("yellow",),
            (
                "cool blonde",
                "blonde",
                "honey",
                "flax",
                "pale gold",
                "wheat",
                "gold",
                "pearl blonde",
                "honey blonde",
            ),
        ),
        (("red", "orange"), ("copper", "light copper", "ginger", "cinnamon")),
        (("purple",), ("violet", "purple", "lilac")),
        (("blue",), ("blue", "cool blue", "cobalt")),
        (("purple", "blue"), ("indigo",)),
        (("red", "purple"), ("wine",)),
        (("brown", "orange"), ("caramel",)),
        (("pink",), ("dusty rose", "rose pink")),
    )
    for shade in shades
}


def hair_avoid_families(
    hair_colour: str, sheet: SheetAppearance, man: ManSheet | None = None, *, age: int | None = None
) -> frozenset[str]:
    """Backdrop families occupied by the hair as drawn, including a visible dyed accent.

    The stored v1 colour on a v2 sheet can be a proxy for the assigned swatch.
    A shaved head or a man's fully grey hair takes precedence over that swatch.
    """
    if not hair_colour:
        return frozenset()
    if man is not None:
        fully_grey = age is not None and age >= man.greying_from + GREY_AFTER_YEARS
        if hair_colour == "grey" and (fully_grey or man.hair_colour != "grey"):
            return HAIR_FAMILIES["grey"]
    appearance = (man or sheet).appearance
    if appearance is None:
        return HAIR_FAMILIES.get(hair_colour, frozenset())
    if not appearance.hair_family:
        return frozenset()
    primary = HAIR_FAMILIES[appearance.hair_family]
    swatch = swatch_by_id(appearance.swatch_id, revision=appearance.palette_revision)
    return primary | _ACCENT_FAMILIES[swatch.accent] if swatch.accent else primary


@dataclass(frozen=True, slots=True)
class Backdrop:
    kind: str
    """plain, gradient or two-tone."""
    colours: tuple[str, ...]
    """One colour of BACKDROP_COLOURS; two for two-tone."""

    def words(self) -> str:
        parts = ["simple background", BACKDROP_KINDS[self.kind].words]
        parts += [BACKDROP_COLOURS[c].words for c in self.colours]
        return ", ".join(p for p in parts if p)

    def describe(self) -> str:
        colours = " and ".join(self.colours)
        return colours if self.kind == "plain" else f"{self.kind} {colours}"


DEFAULT_BACKDROP = Backdrop("plain", ("grey",))
"""The grey headshot backdrop for staff, also used as the player fallback."""


def pick_backdrop(
    base_seed: int,
    image_version: int,
    avoid: frozenset[str],
    favour: frozenset[str] = frozenset(),
    *,
    media: bool = False,
    agent: bool = False,
) -> Backdrop:
    """A backdrop with no colour in the `avoid` families; colours in `favour` are likelier.

    `media` draws from the cool press palette (MEDIA_BACKDROP_WEIGHTS), plain or gradient.
    """
    if agent:
        weights = AGENT_BACKDROP_WEIGHTS
        favour = frozenset()
    elif media:
        weights = MEDIA_BACKDROP_WEIGHTS
    else:
        weights = {n: c.weight for n, c in BACKDROP_COLOURS.items() if n not in _MEDIA_ONLY_COLOURS}
    allowed = {
        name: Option("", weight * (CLUB_FACTOR if colour.families & favour else 1))
        for name, weight in weights.items()
        if weight and not (colour := BACKDROP_COLOURS[name]).families & avoid
    }
    if not allowed:
        for name in weights:
            if not BACKDROP_COLOURS[name].families & avoid:
                return Backdrop("plain", (name,))
        return DEFAULT_BACKDROP
    kinds = (
        {k: BACKDROP_KINDS[k] for k in MEDIA_BACKDROP_KINDS} if media or agent else BACKDROP_KINDS
    )
    if len(allowed) == 1:
        kinds = {"plain": BACKDROP_KINDS["plain"]}
    kind = pick(kinds, "shoot", base_seed, image_version, "backdrop")
    first = pick(allowed, "shoot", base_seed, image_version, "backdrop colour")
    if kind != "two-tone":
        return Backdrop(kind, (first,))
    rest = {name: o for name, o in allowed.items() if name != first}
    second = pick(rest, "shoot", base_seed, image_version, "backdrop colour 2")
    return Backdrop(kind, (first, second))


SEASON_LOOKS: dict[str, frozenset[str]] = {
    "winter": frozenset({"long sleeves", "layered sleeves", "track jacket"}),
    "summer": frozenset({"short sleeves"}),
}
SEASON_FACTOR = 2


def season_of(game_date: date | None) -> str:
    """winter (November to February), spring, summer (June to August), autumn, or unknown.

    By the in-game date, northern hemisphere: the save names no country for a club.
    """
    if game_date is None:
        return "unknown"
    month = game_date.month
    if month in (11, 12, 1, 2):
        return "winter"
    if month in (6, 7, 8):
        return "summer"
    return "spring" if month < 6 else "autumn"


@dataclass(frozen=True, slots=True)
class Style:
    looks: frozenset[str]
    weight: int


STYLES: dict[str, Style] = {
    "none": Style(frozenset(), 4),
    "short sleeves": Style(frozenset({"short sleeves"}), 1),
    "long sleeves": Style(frozenset({"long sleeves"}), 2),
    "layered": Style(frozenset({"layered sleeves"}), 1),
    "collared": Style(frozenset({"collared shirt"}), 1),
    "jacket": Style(frozenset({"track jacket", "open jacket"}), 2),
}
FAVOURITE_FACTOR = 3
"""A look of the player's favourite style is this many times as likely."""


_ZIMAGE_LOOK_WEIGHTS: dict[str, tuple[int, int]] = {
    "short sleeves": (10, 2),
    "long sleeves": (4, 10),
    "layered sleeves": (2, 1),
    "collared shirt": (2, 2),
    "track jacket": (1, 0),
    "open jacket": (1, 1),
    "high collar": (0, 0),
}


def favourite_style(base_seed: int, *, model: str | None = None) -> str:
    """A player's favourite style: the same in every picture of one character sheet."""
    weights = {
        name: Option("", 1 if model == "zimage_turbo" and name == "jacket" else style.weight)
        for name, style in STYLES.items()
    }
    return pick(weights, "style", base_seed)


def look_weights(
    goalkeeper: bool, style: str, season: str, *, model: str | None = None
) -> dict[str, Option]:
    favoured = STYLES[style].looks
    seasonal = SEASON_LOOKS.get(season, frozenset())
    if model == "zimage_turbo" and season == "winter":
        seasonal = frozenset({"long sleeves", "layered sleeves"})
    weights: dict[str, Option] = {}
    for name, look in LOOKS.items():
        weight = look.keeper if goalkeeper else look.outfield
        if model == "zimage_turbo":
            weight = _ZIMAGE_LOOK_WEIGHTS[name][int(goalkeeper)]
        weight *= FAVOURITE_FACTOR if name in favoured else 1
        weight *= SEASON_FACTOR if name in seasonal else 1
        if weight:
            weights[name] = Option("", weight)
    return weights


def extra_weights(goalkeeper: bool, look: str, age: int | None) -> dict[str, Option]:
    if LOOKS[look].jacket:
        return {"none": EXTRAS["none"]}
    senior = age is not None and age >= SENIOR_FROM_AGE
    weights = dict(EXTRAS)
    if senior:
        weights["armband"] = replace(EXTRAS["armband"], weight=SENIOR_ARMBAND)
    if goalkeeper:
        del weights["wristband"]
    return weights


def arm_weights(goalkeeper: bool, look: str) -> dict[str, Option]:
    return {
        name: option
        for name, option in ARMS.items()
        if (name not in JACKET_ARMS or LOOKS[look].jacket)
        and (name not in KEEPER_ARMS or goalkeeper)
    }


def clothes_families(kit: Kit) -> frozenset[str]:
    """The colour families a picture of the kit shows near the head: shirt and collar."""
    return families((*kit.shirt, *((kit.trim,) if kit.trim else ())))


@dataclass(frozen=True, slots=True)
class Shoot:
    """Everything one picture of a player shows besides the character sheet."""

    wear: KitLook
    pose: Pose
    backdrop: Backdrop
    style: str
    """The player's favourite style."""
    season: str
    """The in-game season the picture was drawn in."""
    shot: ResolvedShot | None = None

    def context(self) -> dict[str, Any]:
        """What the picture's record keeps about the shoot."""
        return {
            "look": self.wear.look,
            "extra": self.wear.extra,
            "arms": self.pose.arms,
            "angle": self.pose.angle,
            "backdrop": self.backdrop.describe(),
            "style": self.style,
            "season": self.season,
            **(self.shot.context() if self.shot is not None else {}),
        }


def shoot_for(
    kit: Kit,
    hair_colour: str,
    base_seed: int,
    image_version: int,
    *,
    home: Kit | None = None,
    age: int | None = None,
    game_date: date | None = None,
    framing: str | None = None,
    mode: str = "faithful",
    hair_tuckable: bool = False,
    wearing_glasses: bool = False,
    hair_families: frozenset[str] | None = None,
    model: str | None = None,
) -> Shoot:
    """The shoot for one picture of a player. Same inputs, same shoot.

    `kit` is what the player wears (the goalkeeper kit for a goalkeeper); `home` the club's
    home kit, whose colours the backdrop favours where the picture does not wear them;
    `hair_colour` is the colour as drawn and `hair_families` can include a dyed accent.
    Omitting `framing` replays the legacy pose selection; `model` is resolve_shot's.
    """
    style = favourite_style(base_seed, model=model)
    season = season_of(game_date)
    parts = ("shoot", base_seed, image_version)
    look = pick(look_weights(kit.goalkeeper, style, season, model=model), *parts, "look")
    extra = pick(extra_weights(kit.goalkeeper, look, age), *parts, "extra")
    shot = None
    if framing is None:
        arms = pick(arm_weights(kit.goalkeeper, look), *parts, "arms")
        pose = Pose(arms, pick(ANGLES, *parts, "angle"))
    else:
        garment = LOOKS[look]
        shot = resolve_shot(
            base_seed,
            image_version,
            framing=framing,
            mode=mode,
            role="keeper" if kit.goalkeeper else "player",
            has_pockets=garment.has_pockets,
            has_collar=garment.has_collar,
            training_attire=garment.training_attire,
            has_gloves=kit.goalkeeper,
            hair_tuckable=hair_tuckable,
            wearing_glasses=wearing_glasses,
            model=model,
        )
        pose = shot.to_pose()
        if framing == "varied":
            extra = _framed_extra(extra, shot.crop)
    if hair_families is None:
        hair_families = HAIR_FAMILIES.get(hair_colour, frozenset())
    avoid = clothes_families(kit) | hair_families
    favour = families((home or kit).colours()) - avoid
    backdrop = pick_backdrop(base_seed, image_version, avoid, favour)
    return Shoot(KitLook(kit, look, extra), pose, backdrop, style, season, shot)
