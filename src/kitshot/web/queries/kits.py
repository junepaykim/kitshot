"""Web read models for kits."""

from __future__ import annotations

import sqlite3
import tomllib
from typing import Any

from kitshot.core.kit_values import COLOURS, PATTERNS, ClubKits, Kit, KitError, KitSource
from kitshot.core.settings_values import Settings
from kitshot.datasource import custom_kits, kits
from kitshot.persistence import player_queries

_KIT_SOURCE_MAP: dict[str, str] = {
    "custom": "custom",
    "pack": "pack",
    "table": "table",
    "game": "game_db",
    "catalog": "probe",
    "bundled": "bundled",
    "fallback": "fallback",
}
KIT_SOURCES = tuple(dict.fromkeys(_KIT_SOURCE_MAP.values()))
"""Kit provenance labels for the My Club kit strip."""


def old_kit_ranks(
    conn: sqlite3.Connection, career_id: int, settings: Settings, *, my_club: bool = False
) -> player_queries.KitCheck:
    """What the Old kit filter compares stored pictures with: the clubs' kit ranks, and the
    current custom and pack signatures for the affected portrait clubs."""
    data_dir, install_dir = settings.paths.data_dir, settings.paths.fm_install_dir
    home_clubs: set[int] = set()
    clubs, candidates, drawn_custom = player_queries.kit_check_clubs(
        conn, career_id, my_club=my_club, home_clubs=home_clubs
    )
    custom_kits_now = custom_kits.load_custom_kits(data_dir)
    custom = frozenset(clubs.intersection(custom_kits_now))
    packs = kits.selected_pack_kits(
        home_clubs - custom,
        graphics_dir=settings.paths.graphics_dir,
        data_dir=data_dir,
        install_dir=install_dir,
    )
    signatures = {}
    for club in sorted(custom | drawn_custom | packs.keys()):
        if club in custom:
            signatures[club] = custom_kits_now[club].signatures()
        elif club in packs and club not in drawn_custom:
            signatures[club] = (packs[club].signature(),)
        else:
            try:
                base, _ = kits.load_club_kit(
                    club,
                    data_dir=data_dir,
                    install_dir=install_dir,
                    prepare_worker_cache=False,
                )
            except (KitError, tomllib.TOMLDecodeError, OSError):
                base = ClubKits(Kit(("white",)), Kit(("green",), goalkeeper=True))
            signatures[club] = (
                (packs[club].signature(), base.goalkeeper.signature())
                if club in packs
                else base.signatures()
            )
    return player_queries.KitCheck(
        kits.club_kit_ranks(candidates, data_dir=data_dir, install_dir=install_dir),
        custom,
        signatures,
        frozenset(packs),
    )


def club_kits_with_source(club_id: int | None, settings: Settings) -> tuple[ClubKits, KitSource]:
    """Resolve the club colours and their provenance even when a kit catalog is unavailable."""
    try:
        return kits.load_club_kit(
            club_id,
            data_dir=settings.paths.data_dir,
            install_dir=settings.paths.fm_install_dir,
            prepare_worker_cache=False,
            graphics_dir=settings.paths.graphics_dir,
        )
    except (KitError, tomllib.TOMLDecodeError, OSError):
        return ClubKits(Kit(("white",)), Kit(("green",))), "fallback"


def managed_club_kit(club_id: int | None, settings: Settings) -> dict[str, Any]:
    """Summarize the managed club's home and goalkeeper kits for display and the editor."""
    shirts, source = club_kits_with_source(club_id, settings)
    home, gk = shirts.home, shirts.goalkeeper
    return {
        "club_id": club_id,
        "home_colours": list(home.shirt),
        "home_pattern": home.pattern,
        "home_trim": home.trim,
        "home_shorts": home.shorts,
        "gk_colours": list(gk.shirt),
        "gk_pattern": gk.pattern,
        "gk_trim": gk.trim,
        "gk_gloves": gk.gloves,
        "source": _KIT_SOURCE_MAP.get(source, "fallback"),
        "custom": source == "custom",
    }


KIT_EDITOR_PATTERNS = tuple(p for p in PATTERNS if p != "mixed")
"""Patterns the My Club kit editor offers: "mixed" only says an estimate's layout is unknown,
so a stored one is still shown and kept, but not offered for a new kit."""


def kit_editor() -> dict[str, Any]:
    """The vocabulary the My Club kit editor offers, with each pattern's colour counts."""
    return {
        "colours": list(COLOURS),
        "patterns": list(KIT_EDITOR_PATTERNS),
        "counts": {pattern: list(PATTERNS[pattern]) for pattern in PATTERNS},
    }
