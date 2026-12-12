"""Height and build classes from player facts."""

from dataclasses import dataclass


# Defaults describe only the outer tenths of men's players. Strength substitutes for
# weight, which fmsave does not expose.
@dataclass(frozen=True, slots=True)
class BodyThresholds:
    """Settings `body`: where the height and build classes start."""

    short_below_cm: int = 174
    tall_from_cm: int = 191
    slim_strength_at_most: int = 4
    muscular_strength_from: int = 14


DEFAULT_BODY = BodyThresholds()


def height_class(height_cm: int | None, t: BodyThresholds = DEFAULT_BODY) -> str:
    if height_cm is None:
        return "average"
    if height_cm < t.short_below_cm:
        return "short"
    return "tall" if height_cm >= t.tall_from_cm else "average"


def build_class(strength: int | None, t: BodyThresholds = DEFAULT_BODY) -> str:
    """From Strength on the 1 to 20 scale."""
    if strength is None:
        return "average"
    if strength <= t.slim_strength_at_most:
        return "slim"
    return "muscular" if strength >= t.muscular_strength_from else "average"
