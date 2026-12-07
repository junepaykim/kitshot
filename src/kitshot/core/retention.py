"""Portrait retention policy for one identity in a career."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from kitshot.core.records import MediaRecord, PlayerRecord, StaffRecord

RETENTION_GRACE_DAYS = 30
RETENTION_GRACE_SECONDS = RETENTION_GRACE_DAYS * 86_400
ARCHIVE_WEBP_QUALITY = 94
MANAGER_HISTORY_LIMIT = 10

type CleanupAction = Literal["archive_version", "delete_version"]


def archive_player(
    player: PlayerRecord | StaffRecord | MediaRecord, managed_club_id: int | None
) -> bool:
    """The player's actual first team, including the playing club of an incoming loan."""
    return (
        isinstance(player, PlayerRecord)
        and managed_club_id is not None
        and player.club_id == managed_club_id
        and player.team_slot == 0
    )


def archive_outfit(cadence: int) -> bool:
    """The role's resolved outfit cadence, independent of the redraw setting."""
    return cadence > 0


def protected_selections(
    applied: Sequence[tuple[int, int]],
    current_id: int | None,
    *,
    manager: bool,
    upload_selected: bool,
    previous_uploads: Sequence[int],
) -> set[int]:
    """IDs of complete generated selections. Applied pairs are (sequence, ID), newest first."""
    keep = {current_id} if current_id is not None else set()
    previous = next((image for _, image in applied if image != current_id), None)
    if previous is not None:
        keep.add(previous)
    if manager:
        # When an upload covers the current AI picture, that AI picture is also offered in
        # recent history. Every other stored upload competes for one of the ten prior slots.
        mixed: list[tuple[int, int | None]] = [
            (seq, image) for seq, image in applied if upload_selected or image != current_id
        ]
        mixed.extend((seq, None) for seq in previous_uploads)
        mixed.sort(key=lambda entry: entry[0], reverse=True)
        keep.update(image for _, image in mixed[:MANAGER_HISTORY_LIMIT] if image is not None)
    return keep


@dataclass(frozen=True, slots=True)
class VersionFacts:
    applied: bool = False
    upload: bool = False
    selected_or_rollback: bool = False
    locked: bool = False
    draft: bool = False
    in_review: bool = False
    legacy_hold: bool = False


def retention_action(version: VersionFacts, *, archive: bool) -> CleanupAction | None:
    """None keeps every file of the version, including alternate picks and automatic masters."""
    if (
        version.upload
        or version.selected_or_rollback
        or version.locked
        or version.draft
        or version.in_review
        or version.legacy_hold
    ):
        return None
    return "archive_version" if archive and version.applied else "delete_version"
