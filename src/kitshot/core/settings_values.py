"""Settings values shared by policy code, without loading or folder discovery."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kitshot.core.body import BodyThresholds
from kitshot.core.records import CLUB_MEDIA_ROLES

CUTOUT_MODEL = "birefnet_lite_matting"

GROUP_NAMES = ("a", "b", "c")

LANGUAGE_CHOICES = ("auto", "en", "ko")
"""`display.language`: auto follows the window's language (Phase 12a)."""
THEME_CHOICES = ("auto", "light", "dark")
"""`display.theme`: auto follows Windows's light or dark app mode (Phase 12b)."""
PROMPT_DIALECTS = ("tags", "sentences")


@dataclass(frozen=True, slots=True)
class ImageModel:
    """What a `style.model` choice means for the pictures it draws."""

    name: str
    repo: str
    """Model identifier stored with each picture, also used for loading its weights."""
    photo: bool
    """Draws photographs when true and illustrations when false."""
    dialect: str = field(kw_only=True)
    """Text conditioning format, independent of visual treatment."""
    reference: bool
    """Takes the current picture as a reference on a re-draw (an IP-Adapter)."""
    negative: bool
    """Uses a negative prompt. Z-Image-Turbo draws without guidance, so it has none."""
    weights: str = ""
    """How its weights are held on the graphics card (render/renderer.py, render/zimage.py),
    for the Log page's report (Phase 17i)."""
    speed: float = 1.0
    """How long a picture takes against Animagine's, for the dashboard's estimate until this
    PC has drawn a few with the model (core/estimate.py)."""

    def __post_init__(self) -> None:
        if self.dialect not in PROMPT_DIALECTS:
            raise ValueError(f"unknown prompt dialect {self.dialect!r}")


SDXL_WEIGHTS = "fp16, INT8 UNet blocks"

IMAGE_MODELS: dict[str, ImageModel] = {
    "zimage_turbo": ImageModel(
        "Z-Image-Turbo",
        "Tongyi-MAI/Z-Image-Turbo",
        photo=True,
        dialect="sentences",
        reference=False,
        negative=False,
        weights="BF16, NF4 transformer blocks, INT8 text encoder",
        speed=2.2,
    ),
    "realvis": ImageModel(
        "RealVisXL V5.0",
        "SG161222/RealVisXL_V5.0",
        photo=True,
        dialect="sentences",
        reference=True,
        negative=True,
        weights=SDXL_WEIGHTS,
        speed=1.1,
    ),
    "animagine": ImageModel(
        "Animagine XL 4.0",
        "cagliostrolab/animagine-xl-4.0",
        photo=False,
        dialect="tags",
        reference=True,
        negative=True,
        weights=SDXL_WEIGHTS,
    ),
}
"""`speed`: on this PC's pictures (RTX 4080, 2026-11-29), group A took Animagine 24 s on average
and Z-Image-Turbo 44-54 s, B and C 6 s against 14-15 s. The 2026-12-26 paired RTX 4080
reduced-mode benchmark measured 10.27-16.125 s per base candidate and 9.68-15.266 s for
the smaller detail pass. Three candidates plus one detail pass give roughly 52 s at
the midpoints, or 2.2 times the 24 s Animagine Group A baseline. RealVisXL takes about
Animagine's time (21-22 s against 20 s). For the Phase 15i preset measurements, see
docs/research/graphics-and-models.md#production-renderers-downloads--per-model-presets-phase-15b15k-2026-11-20--2026-11-21
"""
MODEL_CHOICES = tuple(IMAGE_MODELS)
"""Image models in Settings order: Z-Image-Turbo, RealVisXL, then Animagine."""
ROLE_MODEL_CHOICES = ("same", *MODEL_CHOICES)
"""Staff and journalist choices, including inheritance from the players' model."""
WOMAN, MAN = "woman", "man"
GENDER_CHOICES = (WOMAN, MAN)
"""The gender recorded with an image and its prompt."""
GENERATION_GENDERS = ("in_game", "male", "female")
PORTRAIT_FRAMINGS = ("face", "varied")
PALETTE_MODES = ("faithful", "stylized", "free")
FACE_REALISM_MODES = ("realistic", "standard")
PICTURE_BACKGROUNDS = ("studio", "cutout", "gunzo")
"""`picture.background`: what the pack and the app show, drawn from the same studio original:
the original, its transparent cutout, or the 건조폼 card (Gunzo style, FEAT-006)."""
MASKED_BACKGROUNDS = frozenset({"cutout", "gunzo"})
"""Backgrounds that use a picture's cutout mask, so new pictures get one."""

ASPECTS: dict[str, tuple[int, int]] = {"3:4": (3, 4), "1:1": (1, 1)}
"""`picture.aspect`: the shape of pictures drawn from now on, width to height (Phase 16g). Each
picture keeps the shape it was drawn in (`images.aspect`)."""
ASPECT_CHOICES = tuple(ASPECTS)
RENDER_SIZES: dict[str, tuple[int, int]] = {"3:4": (896, 1152), "1:1": (1024, 1024)}
"""The size each shape is rendered at: about SDXL's native million pixels. A 3:4 render is
cropped to exactly 3:4 (864x1152); a square needs no crop."""

DETAIL_SIZES: dict[str, dict[str, tuple[int, int]] | None] = {
    "x1.5": {"3:4": (1344, 1728), "1:1": (1536, 1536)},
    "smaller": {"3:4": (1152, 1472), "1:1": (1280, 1280)},
    "off": None,
}
"""`groups.*.detail_size`: the detail pass by scale, resolved per picture shape to (width,
height), or none. x1.5 is 1.5 times the render; "smaller" needs less graphics memory. Every side
is a multiple of 64, as the models need. Before Phase 16 the values were the 3:4 sizes
("1344x1728", "1152x1472"), migrated by `persistence.db.CONVERTED_SETTINGS`."""


PICTURE_HEIGHTS = (512, 768, 1024)
"""`groups.*.published_long_edge`: the heights the Advanced page offers (Phase 17j). Any height
from `EDGE_RANGE` is accepted; a stored other one stays selectable there."""
EDGE_RANGE = (64, 4096)
CANDIDATE_RANGE = (1, 8)
"""`groups.*.candidates`: pictures drawn for each job to pick the best from."""


def detail_size(name: str, aspect: str) -> tuple[int, int] | None:
    """A detail-pass choice's target size for a picture shape; None for off."""
    sizes = DETAIL_SIZES[name]
    return None if sizes is None else sizes[aspect]


FOOTBALL_CHOICES = ("men", "women", "all")
"""`eligibility.football`: whose football counts, by club gender (values of `Gender`)."""
CUTOFF_MODES = ("auto", "manual")
"""`cutoffs.mode`: my league's cells as shares ("top 6%") or numbers set by hand (Phase 16)."""
CUTOFF_SCOPES = ("my_club", "my_league", "all")
"""`cutoffs.scope`: the people and league rules eligible for automatic portraits."""
TIER_CHOICES = ("a", "b", "c")
"""The picture tiers (groups) a part of my club can be drawn in."""
MY_CLUB_MANUAL = "-"
"""`cutoffs.my_club.*` "Manual only": nobody in that part is drawn automatically (the same
text as core/cutoffs.py's OFF)."""
MY_CLUB_TIER_CHOICES = (*TIER_CHOICES, MY_CLUB_MANUAL)
"""`cutoffs.my_club.{first_team,youth,loans}`: a tier, or "-" for manual only."""
AGE_MODES = ("manual", "auto")
"""`age.<table>.mode`: a table set look by look ("manual", shown as Custom), or its looks spread
over an age span (Auto): my club's staff since Phase 16f, every table since Phase 17l."""


FOUND = "found on this PC"
NOT_SET = "not set"

CLOUD_SAVE_FOLDERS = ("cloud", "epic_cloud")
"""The folders inside FM27's Local AppData folder (`paths.fm_cloud_dir`) that hold its
cloud-synced saves, each in its own `games/`: Steam Cloud's, then the Epic store's."""


@dataclass(frozen=True, slots=True)
class Paths:
    fm_user_dir: Path | None
    """FM27's user folder (saves, graphics); None when it is neither set nor found."""
    data_dir: Path
    fm_install_dir: Path | None
    """FM27's install folder: read only for the list of photos the game ships. None when it
    is neither set nor found: then no one counts as without a photo."""
    origins: Mapping[str, str] = field(default_factory=dict)
    """Where each folder came from, by key: the file that set it, `FOUND` or `NOT_SET`."""
    model_cache_dir: Path | None = None
    """The folder chosen for downloaded model files, used as Hugging Face's HF_HOME
    (FEAT-015); None: Hugging Face's own cache, as its environment variables say."""
    fm_cloud_dir: Path | None = None
    """FM27's folder in Windows's Local AppData (`%LOCALAPPDATA%\\Sports Interactive\\Football
    Manager 27`), where the Steam and Epic stores keep cloud-synced saves (FEAT-023). Only
    read; None when it is neither set nor found: then only the user folder's saves count."""

    @property
    def games_dir(self) -> Path | None:
        return self.fm_user_dir / "games" if self.fm_user_dir is not None else None

    @property
    def cloud_games_dirs(self) -> tuple[Path, ...]:
        """The cloud save folders (`CLOUD_SAVE_FOLDERS`), whether they exist or not."""
        if self.fm_cloud_dir is None:
            return ()
        return tuple(self.fm_cloud_dir / name / "games" for name in CLOUD_SAVE_FOLDERS)

    @property
    def save_dirs(self) -> tuple[Path, ...]:
        """Every folder whose saves count, the user folder's `games/` first: the newest save
        in any of them is the one read (FEAT-023). Empty while FM27's user folder is unknown,
        as the pictures could not be published anywhere."""
        if self.games_dir is None:
            return ()
        return (self.games_dir, *self.cloud_games_dirs)

    @property
    def searched_save_dirs(self) -> tuple[Path, ...]:
        """The local games folder and cloud games folders that currently exist."""
        if self.games_dir is None:
            return ()
        return (self.games_dir, *(d for d in self.cloud_games_dirs if d.is_dir()))

    @property
    def graphics_dir(self) -> Path | None:
        return self.fm_user_dir / "graphics" if self.fm_user_dir is not None else None

    def describe(self, key: str) -> str:
        """A folder and where it came from, for the CLI and the UI."""
        origin = self.origins.get(key)
        value = {
            "paths.fm_user_dir": self.fm_user_dir,
            "paths.fm_install_dir": self.fm_install_dir,
            "paths.fm_cloud_dir": self.fm_cloud_dir,
            "paths.model_cache_dir": self.model_cache_dir,
        }
        path = value.get(key)
        if path is None:
            if key == "paths.model_cache_dir":
                return "Hugging Face's own cache (not set)"
            return "not set, and not found on this PC"
        if origin == FOUND:
            return f"{path} (found on this PC)"
        return f"{path} (from {origin})" if origin else str(path)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "facegen.db"

    @property
    def snapshots_dir(self) -> Path:
        return self.data_dir / "snapshots"


@dataclass(frozen=True, slots=True)
class Eligibility:
    football: str
    """A key of FOOTBALL_CHOICES."""
    continental_competition_ids: frozenset[int]
    loaned_out_at_my_club: bool

    def counts(self, gender: str) -> bool:
        """Whether a club of this gender (a `Gender` value) is in the chosen football."""
        return self.football == "all" or gender == self.football


@dataclass(frozen=True, slots=True)
class Newgen:
    fallback_min_unique_id: int


@dataclass(frozen=True, slots=True)
class GroupSpec:
    """How one group's pictures are drawn: who is in it is `CutoffSettings`' (Phase 16)."""

    published_long_edge: int
    candidates: int
    detail: str
    """A key of DETAIL_SIZES."""

    def detail_size(self, aspect: str = "3:4") -> tuple[int, int] | None:
        """The detail pass's target size (width, height) for a picture shape; None: no pass."""
        return detail_size(self.detail, aspect)


@dataclass(frozen=True, slots=True)
class Groups:
    a: GroupSpec
    b: GroupSpec
    c: GroupSpec

    def published_sizes(self) -> dict[str, int]:
        """Group name to the height of its published picture, in pixels."""
        return {
            "a": self.a.published_long_edge,
            "b": self.b.published_long_edge,
            "c": self.c.published_long_edge,
        }


@dataclass(frozen=True, slots=True)
class MyClubTiers:
    """The tier each part of my club is drawn in (`cutoffs.my_club`): a key of
    MY_CLUB_TIER_CHOICES, where "-" leaves that part to manual portraits only."""

    first_team: str = "a"
    youth: str = "b"
    """My club's teams other than the first team (reserves, under-23s, under-18s)."""
    loans: str = "b"
    """Players I loaned out to other clubs, while I hold the contract (user, 2026-11-21)."""
    academy_alumni: bool = True
    """Newgens who came through my academy stay in Standard (B), tracked, after they leave."""


@dataclass(frozen=True, slots=True)
class CutoffSettings:
    """Who is picked for each tier (spec section 2, Phase 16): shares of a league, numbers
    everywhere. A cell's None is "-": switched off. See core/cutoffs.py."""

    mode: str = "auto"
    """A key of CUTOFF_MODES: my league's cells as shares (auto) or numbers (manual)."""
    light_above: bool = True
    """The league above gets Light pictures by its share (`above_c_ca`)."""
    light_below: bool = False
    """The league below gets Light pictures by its share (`below_c_ca`)."""
    my_club: MyClubTiers = field(default_factory=MyClubTiers)
    share: Mapping[str, float | None] = field(default_factory=dict)
    """My league's cells and the other leagues' cells ("above_b_ca"), in percent."""
    manual: Mapping[str, int | None] = field(default_factory=dict)
    """My league's cells as numbers (at least), used in manual mode."""
    everywhere: Mapping[str, int | None] = field(default_factory=dict)
    """The global cells: at least this CA or PA, at any club."""
    league_max_age: int | None = None
    """Inclusive in-game age limit on my league, in either mode."""
    everywhere_max_age: int | None = None
    """Inclusive in-game age limit on the worldwide cuts."""
    scope: str = "all"


@dataclass(frozen=True, slots=True)
class AgeSpread:
    """An age table in auto mode: looks `first` to `last` spread over the ages `start` to `end`."""

    first: str
    last: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class PictureSettings:
    """The shape of pictures drawn from now on."""

    aspect: str = "1:1"
    """A key of ASPECTS. A change re-draws nobody; each picture keeps its own shape."""
    background: str = "studio"


@dataclass(frozen=True, slots=True)
class AgeSettings:
    """Per age table, (first real age, wording key) rows with ages rising (spec section 3)."""

    a_my_club: tuple[tuple[int, str], ...]
    a_other_club: tuple[tuple[int, str], ...]
    b: tuple[tuple[int, str], ...]
    c: tuple[tuple[int, str], ...]
    staff: tuple[tuple[int, str], ...]
    """My club's staff, whatever their group: wide bands, W02 the youngest."""
    media: tuple[tuple[int, str], ...]
    """Journalists and press officers: looks from W04 up."""
    spreads: Mapping[str, AgeSpread] = field(default_factory=dict)
    """The spread each table in auto mode (`age.<table>.mode`) was made from, by table name; a
    table in manual mode has none."""

    def table(self, name: str) -> tuple[tuple[int, str], ...]:
        return getattr(self, name)

    @property
    def staff_spread(self) -> AgeSpread | None:
        """My club's staff table's spread (Phase 16f); None in manual mode."""
        return self.spreads.get("staff")


@dataclass(frozen=True, slots=True)
class StaffSettings:
    """My club's staff get pictures like its players."""

    enabled: bool
    """False: staff are in no group unless pinned; their pictures are kept."""
    include_human_manager: bool = True


@dataclass(frozen=True, slots=True)
class OutfitSettings:
    seasonal: bool = False


@dataclass(frozen=True, slots=True)
class MediaSettings:
    """Automatic portraits for journalists, press officers, agents and intermediaries."""

    journalists: bool
    """Press-conference journalists covering my club's country are drawn without a request."""
    press_officers: bool
    """My club's press officers are drawn without a request."""
    agents: bool = True
    """Agents and intermediaries are drawn once, at group A or B quality."""


@dataclass(frozen=True, slots=True)
class NoPhotoSettings:
    """Pre-existing players without a photo are picked like newgens."""

    enabled: bool
    """False: only newgens are picked outside my club; drawn pictures are kept."""


@dataclass(frozen=True, slots=True)
class FacepackSettings:
    """Whether existing FM27 and facepack portraits may be replaced at the managed club, or at
    every club."""

    ignore_at_my_club: bool = False
    """Allow automatic portraits over existing photos for current managed-club players and staff.
    An explicit group pin overrides photo protection at any club."""
    ignore_everywhere: bool = False
    """Allow automatic portraits over existing photos at every club (BUG-020), which also
    makes every pre-existing player a candidate: FM27's fake-player saves keep real UIDs, so
    their players look photographed. Implies `ignore_at_my_club`."""


@dataclass(frozen=True, slots=True)
class ReferenceSettings:
    """Re-draws may use the player's existing picture as a reference (spec section 5)."""

    enabled: bool
    scale: float
    other_clubs: bool


@dataclass(frozen=True, slots=True)
class MyClubSettings:
    """Prompt adjustments for players at my club (spec section 3)."""

    banned_traits: frozenset[str]
    round_eyes: float = 0.0
    """Share of sharp-eyed players drawn with round eyes (0 to 1)."""


@dataclass(frozen=True, slots=True)
class PersonalitySettings:
    """How much personality weights a newly sampled character sheet (spec section 4)."""

    weight: int
    """Each lean multiplies its option's weight by (1 + weight); 0 turns weighting off."""


@dataclass(frozen=True, slots=True)
class Schedule:
    poll_seconds: int
    """How often `kitshot serve` looks at FM27's saves folder."""
    generate_while_fm_running: bool
    auto_groups: frozenset[str]
    """Groups whose automatic jobs `kitshot serve` draws; manual requests always run."""


@dataclass(frozen=True, slots=True)
class RenderSettings:
    """Rendering options for the graphics card."""

    vae_tiling: bool
    """Decode in tiles and one picture at a time (diffusers' VAE tiling and slicing): less
    graphics memory, a little slower."""
    unet_cpu_offload: bool = False
    """Move the SDXL UNet to system memory during text encoding."""
    tagger_keep_on_gpu: bool = True
    """Keep EVA02 on the GPU between quality checks while the worker is drawing."""
    sdxl_late_cfg_skip: bool = True
    """Use positive conditioning alone for the last quarter of each SDXL denoising pass."""


@dataclass(frozen=True, slots=True)
class StyleSettings:
    """Model and appearance preferences for future portraits."""

    model: str
    player_gender: str = "in_game"
    staff_gender: str = "in_game"
    framing: str = "face"
    palette_mode: str = "faithful"
    staff_model: str = "same"
    journalist_model: str = "same"
    face_realism: str = "realistic"

    def role_models(self) -> tuple[str, str, str]:
        """Effective model keys for Players, Staff and Journalists, in that order."""
        return (
            self.model,
            self.model if self.staff_model == "same" else self.staff_model,
            self.model if self.journalist_model == "same" else self.journalist_model,
        )

    def active_models(self) -> tuple[str, ...]:
        """Distinct configured model keys in role order."""
        return tuple(dict.fromkeys(self.role_models()))

    def model_for(self, *, staff: bool, media_role: str | None) -> str:
        """Resolve the model for a person, independently of their wardrobe and age table."""
        players, staff_model, journalists = self.role_models()
        if staff or media_role in CLUB_MEDIA_ROLES:
            return staff_model
        if media_role is not None:
            return journalists
        return players

    def portrait_gender(
        self,
        *,
        staff_or_media: bool,
        female: bool | None,
        club_gender: str | None = None,
        override: str | None = None,
    ) -> str:
        """Players without a gender flag fall back to their team's gender."""
        if override in (MAN, WOMAN):
            return override
        choice = self.staff_gender if staff_or_media else self.player_gender
        if choice == "in_game":
            if female is None:
                female = not staff_or_media and club_gender == "women"
            return WOMAN if female else MAN
        return WOMAN if choice == "female" else MAN


@dataclass(frozen=True, slots=True)
class DisplaySettings:
    """How the UI looks: its language and theme; "auto" follows Windows."""

    language: str
    theme: str
    hide_abilities: bool = True
    """No player's CA or PA in the window, nor a cut, sort or filter that gives them away."""


@dataclass(frozen=True, slots=True)
class NotificationSettings:
    """Which of the tray's notifications are shown; the others are always shown."""

    new_pictures: bool
    """"New pictures" once drawing stops."""


@dataclass(frozen=True, slots=True)
class UpdateSettings:
    """Whether the app asks GitHub for a newer release (Phase 13), and whether What's new opens
    by itself after an update."""

    check: bool
    show_whats_new: bool = True


@dataclass(frozen=True, slots=True)
class UI:
    host: str
    port: int
    report_url: str = ""


@dataclass(frozen=True, slots=True)
class Settings:
    paths: Paths
    eligibility: Eligibility
    newgen: Newgen
    groups: Groups
    cutoffs: CutoffSettings
    staff: StaffSettings
    no_photo: NoPhotoSettings
    facepacks: FacepackSettings
    media: MediaSettings
    age: AgeSettings
    reference: ReferenceSettings
    my_club: MyClubSettings
    body: BodyThresholds
    personality: PersonalitySettings
    schedule: Schedule
    render: RenderSettings
    picture: PictureSettings
    style: StyleSettings
    display: DisplaySettings
    notifications: NotificationSettings
    updates: UpdateSettings
    ui: UI
    values: Mapping[str, Any]
    """Every effective value by dotted key, for display."""
    overridden: frozenset[str]
    """Keys whose value comes from the database rather than the defaults file."""
    defaults_path: Path | None = field(default=None, compare=False, repr=False)
    """The configuration to reopen on another connection or process."""
    outfits: OutfitSettings = OutfitSettings()

    @property
    def existing_candidates(self) -> bool:
        """Whether the cutoffs' share histograms count pre-existing players (`ScopeStats`
        no_photo_*): those without a photo (`no_photo.enabled`), or all of them while photos
        are ignored at every club (`facepacks.ignore_everywhere`, BUG-020)."""
        return self.no_photo.enabled or self.facepacks.ignore_everywhere
