"""The 건조폼 card of a person (FEAT-006): their name and their current club's colours.

Publication and the gallery both ask here, so a card looks the same in FM27 and in the app.
The colours follow the person's club now, not the club they were drawn at; a person without a
club, or whose club has only the fallback kit, gets the neutral frame. A kit source that cannot
be read gives the neutral frame too, never an error.
"""

from __future__ import annotations

import logging
import tomllib
from dataclasses import replace
from pathlib import Path

from kitshot.core.card import NEUTRAL, CardSpec, card_colours
from kitshot.core.kit_values import KitError, KitTable
from kitshot.datasource.kits import current_kits

logger = logging.getLogger(__name__)


def card_kits(data_dir: Path, install_dir: Path | None) -> KitTable | None:
    """The kit table for cards, or None (neutral frames) when it cannot be read."""
    try:
        return current_kits(data_dir, install_dir)
    except (KitError, tomllib.TOMLDecodeError, OSError) as exc:
        logger.warning("Kit colours for cards could not be read: %s", exc)
        return None


def card_spec(name: str | None, club_id: int | None, kits: KitTable | None) -> CardSpec:
    """A person's card: `name` as the save gives it and their club's home colours."""
    colours = NEUTRAL
    if kits is not None and club_id is not None:
        kit, source = (replace(kits, packs={}) if kits.packs else kits).kit_for(club_id, False)
        if source != "fallback":
            colours = card_colours(kit)
    return CardSpec(name or "", *colours)
