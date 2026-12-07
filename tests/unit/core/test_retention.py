from dataclasses import replace

import pytest
from factories import MY_CLUB, RIVAL, player, staff_member

from kitshot.core.retention import (
    ARCHIVE_WEBP_QUALITY,
    RETENTION_GRACE_DAYS,
    RETENTION_GRACE_SECONDS,
    VersionFacts,
    archive_outfit,
    archive_player,
    protected_selections,
    retention_action,
)


@pytest.mark.parametrize(
    "reason", ["upload", "selected_or_rollback", "locked", "draft", "in_review", "legacy_hold"]
)
def test_each_protection_precedes_both_cleanup_actions(reason):
    for archive in (False, True):
        for applied in (False, True):
            retained = replace(VersionFacts(applied=applied), **{reason: True})
            assert retention_action(retained, archive=archive) is None


def test_unprotected_versions_follow_the_album_and_application_facts():
    assert retention_action(VersionFacts(applied=True), archive=True) == "archive_version"
    assert retention_action(VersionFacts(applied=True), archive=False) == "delete_version"
    for archive in (False, True):
        assert retention_action(VersionFacts(), archive=archive) == "delete_version"
    assert (RETENTION_GRACE_DAYS, RETENTION_GRACE_SECONDS, ARCHIVE_WEBP_QUALITY) == (
        30,
        2592000,
        94,
    )


def test_rollback_uses_actual_application_order_after_restoring_or_removing():
    applied = [(6, 2), (5, 5), (4, 4), (3, 3), (1, 1)]

    def keep(current):
        return protected_selections(
            applied, current, manager=False, upload_selected=False, previous_uploads=[]
        )

    assert keep(2) == {2, 5}
    assert keep(None) == {2}


def test_recent_manager_selection_merges_uploads_and_protects_ai_fallback():
    applied = [(i, i) for i in range(15, 0, -2)]
    uploads = list(range(14, 0, -2))
    assert protected_selections(
        applied, 15, manager=True, upload_selected=False, previous_uploads=uploads
    ) == {15, 13, 11, 9, 7, 5}
    # Current upload is excluded from previous uploads. Its underlying AI selection is
    # now one of the ten previous mixed entries, even when every entry is an upload.
    assert protected_selections(
        applied, 15, manager=True, upload_selected=True, previous_uploads=uploads
    ) == {15, 13, 11, 9, 7}
    assert protected_selections(
        applied, 15, manager=True, upload_selected=True, previous_uploads=list(range(20, 31))
    ) == {15, 13}


def test_player_album_membership_requires_direct_first_team_evidence():
    assert archive_player(player(1, loan_parent=RIVAL), MY_CLUB)
    assert not archive_player(replace(staff_member(2), team_slot=0), MY_CLUB)
    assert not archive_player(player(1, club_id=RIVAL, loan_parent=MY_CLUB), MY_CLUB)
    assert not archive_player(player(1, club_id=RIVAL, home_grown=(MY_CLUB,)), MY_CLUB)
    for slot in (1, 2, None):
        assert not archive_player(player(1, team_slot=slot), MY_CLUB)
    assert not archive_player(player(1, club_id=None), None)
    assert not archive_player(player(1), None)
    assert archive_outfit(2)
    assert not archive_outfit(0)
