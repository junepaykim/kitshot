"""A person's 건조폼 card: their name and their current club's colours (FEAT-006)."""

from __future__ import annotations

from pathlib import Path

import pytest

from kitshot.core.card import CARD_RGB, NEUTRAL, CardSpec
from kitshot.core.kit_values import ClubKits, Kit, KitError, KitTable
from kitshot.pipeline import cards
from kitshot.pipeline.cards import card_kits, card_spec

RED = ClubKits(Kit(("red", "white")), Kit(("green",), goalkeeper=True))
GREY = ClubKits(Kit(("grey",)), Kit(("grey",), goalkeeper=True))
KITS = KitTable(clubs={5: RED}, fallback=GREY)


@pytest.mark.parametrize(
    ("club", "kits", "colours"),
    [
        (5, KITS, (CARD_RGB["red"], CARD_RGB["white"])),
        (6, KITS, NEUTRAL),  # only the fallback kit
        (None, KITS, NEUTRAL),
        (5, None, NEUTRAL),  # kits that could not be read
    ],
)
def test_card_spec_takes_the_home_colours_of_a_known_club(
    club: int | None, kits: KitTable | None, colours: tuple
) -> None:
    assert card_spec("Name", club, kits) == CardSpec("Name", *colours)
    assert card_spec(None, club, kits).name == ""


def test_card_kits_are_read_once_and_give_neutral_frames_when_unreadable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = card_kits(tmp_path, None)
    assert first is not None and card_kits(tmp_path, None) is first

    def broken(data_dir: Path, install_dir: Path | None) -> KitTable:
        raise KitError("bad kit table")

    monkeypatch.setattr(cards, "current_kits", broken)
    assert card_kits(tmp_path, None) is None
