"""Which release notes the What's new window shows, and when it opens by itself.

Plain records only: `web/whats_new.py` reads the bundled notes (kitshot/data/whats_new.toml) and
the last version the user saw, and keeps that state. Versions compare as numbers ("0.10.0" is
newer than "0.9.0"), so a downgrade or an unreadable version never opens the window.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

CATEGORIES = (
    "summary",
    "new",
    "improved",
    "changed",
    "fixed",
    "notes",
    "save_compatibility",
    "cloud_saves",
    "portraits",
    "amd_support",
)
"""The groups a release's notes are shown in, in this order."""
SHOWN = 3
"""Releases the window lists at most: the newest open, the others folded."""

Version = tuple[int, int, int]
_VERSION = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)$")


def parse_version(text: str | None) -> Version | None:
    """(1, 2, 3) for "1.2.3" or "v1.2.3"; None for anything else (a pre-release, say)."""
    m = _VERSION.match(text.strip()) if text else None
    return (int(m[1]), int(m[2]), int(m[3])) if m else None


@dataclass(frozen=True, slots=True)
class Release:
    version: str
    date: str | None
    notes: Mapping[str, Mapping[str, tuple[str, ...]]]
    """Language -> category -> lines."""

    def lines(self, lang: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
        """(category, lines) in CATEGORIES order, in `lang` or else English; empty groups left out."""
        notes = self.notes.get(lang) or self.notes.get("en") or {}
        return tuple((c, tuple(notes[c])) for c in CATEGORIES if notes.get(c))

    def has_notes(self) -> bool:
        return any(any(lines for lines in by_kind.values()) for by_kind in self.notes.values())


Action = Literal["none", "record", "show"]


@dataclass(frozen=True, slots=True)
class Plan:
    action: Action
    """"none": leave the state as it is; "record": note the current version as seen, quietly;
    "show": open the window with `releases`."""
    releases: tuple[Release, ...] = ()
    """Newest first, at most SHOWN."""
    more: bool = False
    """Skipped releases with notes beyond those shown (the full list is on GitHub)."""


def _sorted(releases: Iterable[Release], upto: Version) -> list[tuple[Version, Release]]:
    found = [(parse_version(r.version), r) for r in releases if r.has_notes()]
    kept = [(v, r) for v, r in found if v is not None and v <= upto]
    return sorted(kept, key=lambda vr: vr[0], reverse=True)


def plan(
    last_seen: str | None,
    current: str,
    releases: Iterable[Release],
    *,
    limit: int = SHOWN,
) -> Plan:
    """What to do on a page after this Kitshot starts (see the module docstring).

    A first install (nothing seen yet) is recorded without a window, so it does not stand in
    the way of setting up. An upgrade shows the releases after `last_seen` up to `current`
    that have notes; one without any is recorded quietly.
    """
    now = parse_version(current)
    if now is None:
        return Plan("none")
    seen = parse_version(last_seen)
    if seen is None:
        return Plan("record")
    if now <= seen:
        return Plan("none")
    newer = [r for v, r in _sorted(releases, now) if v > seen]
    if not newer:
        return Plan("record")
    return Plan("show", tuple(newer[:limit]), len(newer) > limit)


def recent(current: str, releases: Iterable[Release], *, limit: int = SHOWN) -> Plan:
    """The newest releases up to `current` with notes, for opening the window by hand."""
    now = parse_version(current)
    if now is None:
        return Plan("none")
    found = [r for _, r in _sorted(releases, now)]
    return Plan("show", tuple(found[:limit]), len(found) > limit) if found else Plan("none")
