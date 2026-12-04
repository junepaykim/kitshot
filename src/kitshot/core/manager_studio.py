"""Optional Manager Studio presets layered over the deterministic portrait sheets."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace

from kitshot.core import man_traits, traits, wardrobe

OUTFITS = tuple(
    dict.fromkeys((*wardrobe.ROLES["manager"].looks, *wardrobe.ROLES["director"].looks))
)
MAN_HAIR_STYLES = tuple(man_traits.HAIR_STYLE)
WOMAN_HAIR_STYLES = tuple(traits.HAIR_STYLE)
FACIAL_HAIR = tuple(man_traits.FACIAL_HAIR)
EXPRESSIONS = tuple(key for key in traits.EXPRESSION if key in man_traits.EXPRESSION)
TEXT_LIMIT = 300

_CHOICES = {
    "outfit": OUTFITS,
    "facial_hair": FACIAL_HAIR,
    "hair_style": MAN_HAIR_STYLES + WOMAN_HAIR_STYLES,
    "expression": EXPRESSIONS,
}


@dataclass(frozen=True, slots=True)
class StudioLook:
    outfit: str | None = None
    glasses: bool | None = None
    facial_hair: str | None = None
    hair_style: str | None = None
    expression: str | None = None
    text: str = ""

    def __post_init__(self) -> None:
        for name, choices in _CHOICES.items():
            if getattr(self, name) not in choices:
                object.__setattr__(self, name, None)
        if not isinstance(self.glasses, bool):
            object.__setattr__(self, "glasses", None)
        text = self.text if isinstance(self.text, str) else ""
        text = re.sub(r"[\s\x00-\x1f\x7f-\x9f]+", " ", text).strip()
        object.__setattr__(self, "text", text[:TEXT_LIMIT].rstrip())

    @classmethod
    def parse(cls, mapping: Mapping[str, object]) -> StudioLook:
        """Read form fields. An omitted or unknown preset leaves the seeded choice in place."""
        values = {f.name: mapping[f.name] for f in fields(cls) if f.name in mapping}
        glasses = values.get("glasses")
        if isinstance(glasses, str):
            glasses = glasses.strip().lower()
            if glasses in ("true", "on", "yes", "1"):
                values["glasses"] = True
            elif glasses in ("false", "off", "no", "0"):
                values["glasses"] = False
        return cls(**values)

    @classmethod
    def from_json(cls, text: str) -> StudioLook:
        values = json.loads(text)
        if not isinstance(values, dict):
            return cls()
        return cls(**{f.name: values[f.name] for f in fields(cls) if f.name in values})

    def for_gender(self, gender: str) -> StudioLook:
        """The saved options that apply under the current portrait gender setting."""
        styles = MAN_HAIR_STYLES if gender == "man" else WOMAN_HAIR_STYLES
        return replace(
            self,
            facial_hair=self.facial_hair if gender == "man" else None,
            hair_style=self.hair_style if self.hair_style in styles else None,
        )

    def values(self) -> dict[str, str | bool]:
        return {k: v for k, v in asdict(self).items() if v is not None and v != ""}

    def to_json(self) -> str:
        return json.dumps(self.values(), ensure_ascii=False, sort_keys=True)

    @property
    def is_empty(self) -> bool:
        return not self.values()

    def describe(self) -> str:
        return ", ".join(f"{key}={value}" for key, value in self.values().items()) or "auto"


def apply_to_man_sheet(sheet: man_traits.ManSheet, look: StudioLook) -> man_traits.ManSheet:
    return replace(
        sheet,
        facial_hair=look.facial_hair or sheet.facial_hair,
        hair_style=look.hair_style if look.hair_style in MAN_HAIR_STYLES else sheet.hair_style,
        expression=look.expression or sheet.expression,
        glasses=sheet.glasses if look.glasses is None else look.glasses,
    )


def apply_to_sheet(sheet: traits.CharacterSheet, look: StudioLook) -> traits.CharacterSheet:
    accessory = sheet.accessory
    if look.glasses is True:
        accessory = "glasses"
    elif look.glasses is False and accessory == "glasses":
        accessory = "none"
    return replace(
        sheet,
        accessory=accessory,
        hair_style=look.hair_style if look.hair_style in WOMAN_HAIR_STYLES else sheet.hair_style,
        expression=look.expression or sheet.expression,
    )
