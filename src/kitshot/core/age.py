"""Map real age in whole years to fixed prompt wordings W01 (youngest) to W12.

My-club players use the finest steps regardless of group. Other players use group tables;
staff use working-age bands from W02, and media bands start at W04; the older looks W11 and
W12 are for staff and media. Settings choose each wording's first age, or spread a range of
looks evenly over an age span (Auto); ages below the first row use that row. Tracked players are redrawn when their wording changes.

The wording key is everyone's age band: a woman's prompt uses its words, a man's states his
age in years (core/style.py). Historical M1-M4 pictures show men and get a new
face when that person's next portrait is drawn as a woman. Prompt text is fixed,
independent of table settings.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from kitshot.core.settings_values import AgeSettings


@dataclass(frozen=True, slots=True)
class Wording:
    text: str
    young: bool
    """Drawn as under 18. The prompt then adds fixed negative terms against adult
    features; that is part of the content rule (spec section 3), not a setting."""


WORDINGS: dict[str, Wording] = {
    "W01": Wording("child, young girl, youthful face, round face", young=True),
    "W02": Wording("aged down, young girl, youthful face, round face", young=True),
    "W03": Wording("young girl, youthful face, round face", young=True),
    "W04": Wording("young teenage girl, teenage, youthful face, round face", young=True),
    "W05": Wording("young teenage girl, teenage, youthful face", young=True),
    "W06": Wording("young adult woman", young=False),
    "W07": Wording("young woman, adult", young=False),
    "W08": Wording("adult woman, mature face", young=False),
    "W09": Wording("mature female, adult woman, mature face", young=False),
    "W10": Wording("mature female, older woman, mature face", young=False),
    "W11": Wording("middle-aged woman, mature female, mature face, subtle wrinkles", young=False),
    # Graceful, not "old woman", "elderly woman" or "wrinkled skin": those jump too far on
    # Animagine (user, 2026-11-29).
    "W12": Wording("older woman, mature female, mature face, graceful, fine lines", young=False),
}

MEN_BANDS = frozenset({"M1", "M2", "M3", "M4"})
"""Legacy men's wordings that stored pictures may still carry."""

TABLES = ("a_my_club", "a_other_club", "b", "c", "staff", "media")
PLAYER_TABLES = TABLES[:4]
"""The tables of players, one per group (and my club's), shown side by side (Phase 17l)."""
NOT_USED = "-"
"""A table's first age for a look it does not use (Phase 12, user 2026-11-17)."""
AGE_LIMITS = (0, 100)
"""The ages a table's first age can take."""


def table_name(
    group: str | None,
    at_my_club: bool,
    staff: bool = False,
    *,
    media: bool = False,
) -> str | None:
    """Which age table applies. `group` is a Group or its value ("a", "b", "c")."""
    if group is None:
        return None
    if media:
        return "media"
    if staff:
        return "staff"
    if at_my_club:
        # Every player at my club, whatever the group (a youth team's B, a pin): the finest
        # steps, and moving between groups there changes no wording.
        return "a_my_club"
    if group == "a":
        return "a_other_club"
    return str(group)


def age_wording(
    real_age: int | None,
    group: str | None,
    at_my_club: bool,
    s: AgeSettings,
    staff: bool = False,
    *,
    media: bool = False,
) -> str | None:
    """The wording key, which is also the age band, or None if age or group is unknown.

    `staff` and `media` say who the person is: my club's staff, a journalist or press officer.
    """
    name = table_name(group, at_my_club, staff, media=media)
    if real_age is None or name is None:
        return None
    rows = s.table(name)
    key = rows[0][1]
    for first_age, wording in rows:
        if real_age < first_age:
            break
        key = wording
    return key


def drawn_as_man(band: str | None) -> bool:
    """Whether a stored picture's age band is one of the dropped men's wordings."""
    return band in MEN_BANDS


def audience(row: Any) -> dict[str, bool]:
    """`age_wording`'s and `table_name`'s staff and media flags from a players row."""
    return {"staff": bool(row["is_staff"]), "media": row["media_role"] is not None}


def spread_table(first: str, last: str, start: int, end: int) -> tuple[tuple[int, str], ...]:
    """An age table spreading the looks `first` to `last` over the ages `start` to `end`
    (my club's staff in auto mode, Phase 16f): up to `start` the first look, from `end` the last,
    and the years between split evenly over the looks between, a leftover year going to the
    younger looks. ValueError when the looks or ages are out of order, or the span has fewer
    years than looks between.

    W02-W12 over 28-64: (0, W02), (29, W03), (33, W04), ..., (61, W11), (64, W12).
    """
    keys = list(WORDINGS)
    if first not in WORDINGS or last not in WORDINGS:
        raise ValueError(f"unknown look {first if first not in WORDINGS else last}")
    i, j = keys.index(first), keys.index(last)
    if i > j:
        raise ValueError("the first look must be younger than the last")
    if start >= end:
        raise ValueError("the first age must be below the last")
    if i == j:
        return ((0, first),)
    middle = keys[i + 1 : j]
    years = end - start - 1
    if years < len(middle):
        raise ValueError(f"{years} years between the ages cannot hold {len(middle)} looks")
    rows = [(0, first)]
    age = start + 1
    if middle:
        base, extra = divmod(years, len(middle))
        for n, key in enumerate(middle):
            rows.append((age, key))
            age += base + (1 if n < extra else 0)
    rows.append((end, last))
    return tuple(rows)


def band_ages(rows: tuple[tuple[int, str], ...]) -> list[tuple[str, int | None, int | None]]:
    """Each look of a table with its ages: (look, first age or None for "and under", last age or
    None for "and over")."""
    out = []
    for n, (first, key) in enumerate(rows):
        last = rows[n + 1][0] - 1 if n + 1 < len(rows) else None
        out.append((key, None if n == 0 else first, last))
    return out


def shift_table(firsts: Mapping[str, Any], delta: int) -> dict[str, Any]:
    """A table's first ages by look, each used one moved by `delta` years and kept within
    AGE_LIMITS; looks left out stay NOT_USED (All -1 / All +1, Phase 17l). The result is not
    checked: two ages pushed against a limit together no longer rise, and the settings refuse
    that by name."""
    low, high = AGE_LIMITS
    return {
        look: first if first == NOT_USED else min(high, max(low, int(first) + delta))
        for look, first in firsts.items()
    }
