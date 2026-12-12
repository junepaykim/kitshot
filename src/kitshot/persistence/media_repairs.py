"""Table declarations for unfinished FM media portrait ID repairs."""

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MediaIdRepair:
    """A one-off move of one media role's history to the next ID, the one FM27 shows.

    Databases from before the correction keyed these people by the ID stored in the save.
    `table` lists their published pictures still to move (pipeline/publish.py); that the
    table exists marks the database as corrected for the role.
    """

    table: str
    role: str
    """`players.media_role`."""


MEDIA_ID_REPAIRS = (
    MediaIdRepair("press_officer_pack_repairs", "press officer"),  # 2026-11-29
    MediaIdRepair("journalist_pack_repairs", "journalist"),  # 2026-12-01
)
