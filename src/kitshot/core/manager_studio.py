"""Manager portrait settings and built-in wardrobe presets."""

import re
from dataclasses import dataclass

PROMPT_LIMIT = 300
PRESET_NAME_LIMIT = 24
MAX_CUSTOM_PRESETS = 30
GENDERS = ("man", "woman")
_SPACES = re.compile(r"[\s\x00-\x1f\x7f-\x9f]+")


def _normalize(text: object, limit: int) -> str:
    if not isinstance(text, str):
        return ""
    return _SPACES.sub(" ", text).strip()[:limit].rstrip()


def normalize_prompt(text: object) -> str:
    return _normalize(text, PROMPT_LIMIT)


def normalize_preset_name(text: object) -> str:
    return _normalize(text, PRESET_NAME_LIMIT)


@dataclass(frozen=True, slots=True)
class StudioSettings:
    gender: str | None = None
    outfit_prompt: str = ""
    appearance_prompt: str | None = None
    """None uses the save default. An empty string is an explicit edit."""

    def __post_init__(self) -> None:
        if self.gender not in GENDERS:
            object.__setattr__(self, "gender", None)
        object.__setattr__(self, "outfit_prompt", normalize_prompt(self.outfit_prompt))
        if self.appearance_prompt is not None:
            object.__setattr__(self, "appearance_prompt", normalize_prompt(self.appearance_prompt))


@dataclass(frozen=True, slots=True)
class Preset:
    id: str
    prompt: str


BUILTIN_PRESETS = (
    Preset("auto", ""),
    Preset("suit", "a dark navy suit, a white collared shirt and a {accent} tie"),
    Preset("smart_casual", "a grey blazer over a black turtleneck sweater"),
    Preset("touchline_coat", "a long black padded coat over a {club} track jacket"),
    Preset("training_kit", "a {club} track jacket zipped up over a training top"),
)


def fill_colours(text: str, club: str, accent: str) -> str:
    return text.replace("{club}", club).replace("{primary}", club).replace("{accent}", accent)
