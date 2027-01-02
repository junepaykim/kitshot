from __future__ import annotations

from dataclasses import replace
from datetime import date

import pytest

from kitshot.core.classify import Classification, Group, Why, classified
from kitshot.core.outfits import outfit_period
from kitshot.core.planner import (
    TIER_A,
    TIER_A_MY_CLUB,
    TIER_B,
    TIER_B_AGENT,
    TIER_C,
    Cancel,
    Enqueue,
    ImageState,
    JobState,
    PlayerPlanState,
    Update,
    desired_job,
    plan,
    plan_player,
    queue_position,
    reference_scale,
)
from kitshot.persistence.settings import Settings

A = Classification(Group.A, True, ("at my club",))
A_NEWGEN = Classification(Group.A, True, ("newgen, CA 160 > 155",))
B = Classification(Group.B, False, ("newgen, PA 160 > 155",))
B_TRACKED = Classification(Group.B, True, ("came through my academy",))
C = Classification(Group.C, False, ("newgen in my league, CA 120 > 115",))
NONE = Classification(None, False, ())


def state(c: Classification = B, **kw: object) -> PlayerPlanState:
    base: dict[str, object] = {
        "unique_id": 1,
        "classification": c,
        "club_id": 10,
        "age_band": "W04",
        "at_my_club": False,
        "club_since": date(2025, 7, 1),
        "pa": 160,
    }
    base.update(kw)
    return PlayerPlanState(**base)  # type: ignore[arg-type]


def job(kind: str = "initial", group: Group = Group.B, **kw: object) -> JobState:
    base: dict[str, object] = {
        "job_id": 99,
        "kind": kind,
        "group": group,
        "status": "queued",
        "manual": False,
        "tier": TIER_B,
        "rank": -160.0,
        "target_club_id": 10,
        "target_band": "W04",
    }
    base.update(kw)
    return JobState(**base)  # type: ignore[arg-type]


def kind_of(s: PlayerPlanState) -> str | None:
    want = desired_job(s)
    return want.kind if want else None


# --- desired job -------------------------------------------------------------------------------


def test_eligible_player_without_a_picture_gets_an_initial_one() -> None:
    want = desired_job(state())
    assert want is not None
    assert (want.kind, want.group, want.target_club_id, want.target_band) == (
        "initial",
        Group.B,
        10,
        "W04",
    )


@pytest.mark.parametrize(
    "days",
    [
        [date(2026, 8, 1), date(2027, 2, 1)],
        [date(2026, 8, 1), date(2026, 12, 1), date(2027, 4, 1)],
    ],
)
def test_one_look_in_each_season_period(days: list[date]) -> None:
    n = len(days)
    person = state(B, media=True)  # untracked press officer
    for i, day in enumerate(days):
        period = outfit_period(day, 8, n)
        person = replace(person, outfit_period=period)
        action = plan_player(person)
        assert isinstance(action, Enqueue)
        assert action.job.kind == ("initial" if i == 0 else "redraw")
        assert action.job.target_outfit == f"2026:{i}/{n}"
        if i:
            assert action.job.reason == f"season outfit {i + 1}/{n}"
        queued = job(action.job.kind, target_outfit=period)
        assert plan_player(replace(person, active_job=queued)) is None
        assert (
            plan_player(replace(person, last_failed_job=replace(queued, status="failed"))) is None
        )
        person = replace(person, image=ImageState(Group.B, 10, "W04", period))
        assert plan_player(person) is None


def test_outfits_skip_missed_periods_compare_cadences_and_respect_exclusions() -> None:
    img = ImageState(Group.B, 10, "W04", "2026:0/3")
    person = state(B, image=img, outfit_period="2026:2/3")
    want = desired_job(person)
    assert want and want.target_outfit == "2026:2/3" and want.reason == "season outfit 3/3"
    for earlier in ("2025:2/3", "2026:1/3", "2026:0/2"):
        assert (
            desired_job(
                replace(person, image=replace(img, outfit_period="2026:1/2"), outfit_period=earlier)
            )
            is None
        )
    assert desired_job(replace(person, custom_portrait=True)) is None
    assert desired_job(replace(person, automatic_photo_protection=True)) is None
    for why in ("my_club_manual", "pin_never", "outside_scope"):
        assert (
            desired_job(
                replace(
                    person, classification=classified(None, False, [Why(why, part="first_team")])
                )
            )
            is None
        )
    assert desired_job(replace(person, image=replace(img, outfit_period=None))) is None
    unknown = outfit_period(date(2026, 11, 1), None, 3)
    assert unknown is None and desired_job(replace(person, outfit_period=unknown)) is None
    assert isinstance(
        plan_player(
            replace(
                person,
                outfit_period=None,
                active_job=job("redraw", target_outfit=want.target_outfit),
            )
        ),
        Cancel,
    )


@pytest.mark.parametrize(("club", "band", "kind"), [(5, "W02", "kit"), (10, "W02", "age")])
def test_tracked_change_also_fulfils_new_outfit_period(club: int, band: str, kind: str) -> None:
    img = ImageState(Group.A, club, band, "2026:0/3")
    person = state(A, image=img, outfit_period="2026:1/3")
    want = desired_job(person)
    assert want and want.kind == kind and want.target_outfit == person.outfit_period
    drawn = ImageState(want.group, want.target_club_id, want.target_band, want.target_outfit)
    assert desired_job(replace(person, image=drawn)) is None


@pytest.mark.parametrize(
    ("classification", "image", "kind"),
    [
        (A, None, "initial"),
        (B, None, "initial"),
        (C, None, "initial"),
        (
            classified(Group.A, True, [Why("pin", group="a")]),
            ImageState(Group.B, 10, "W04"),
            "upgrade",
        ),
        (B_TRACKED, ImageState(Group.B, 5, "W04"), "kit"),
        (A, ImageState(Group.A, 10, "W02"), "age"),
    ],
)
def test_automatic_jobs_wait_for_a_known_age(
    classification: Classification, image: ImageState | None, kind: str
) -> None:
    player = state(classification, image=image)
    assert kind_of(player) == kind
    assert desired_job(replace(player, age_band=None)) is None


def test_free_agent_can_get_a_first_picture() -> None:
    assert kind_of(state(club_id=None)) == "initial"


def test_ineligible_player_needs_nothing() -> None:
    assert desired_job(state(NONE)) is None


def test_untracked_player_with_a_picture_is_drawn_once() -> None:
    img = ImageState(Group.B, club_id=5, age_band="W02")  # other club and band than now
    assert kind_of(state(B, image=img)) is None


def test_tracked_player_is_redrawn_on_a_club_change() -> None:
    img = ImageState(Group.A, club_id=5, age_band="W04")
    want = desired_job(state(A, image=img, club_id=10))
    assert want is not None and want.kind == "kit" and want.target_club_id == 10


def test_tracked_free_agent_waits_for_the_next_club() -> None:
    img = ImageState(Group.A, club_id=5, age_band="W02")
    assert kind_of(state(A, image=img, club_id=None, age_band="W04")) is None


def test_tracked_player_is_redrawn_on_a_new_age_band() -> None:
    img = ImageState(Group.A, club_id=10, age_band="W02")
    want = desired_job(state(A, image=img, age_band="W04"))
    assert want is not None and want.kind == "age"
    assert "W02 to W04" in want.reason


def test_custom_portrait_prevents_aging_and_supersedes_running_manual_requests() -> None:
    img = ImageState(Group.A, club_id=10, age_band="W02")
    locked = state(A, image=img, age_band="W04", custom_portrait=True)
    assert desired_job(locked) is None and plan_player(locked) is None
    for status in ("queued", "running"):
        for manual in (False, True):
            active = job("age", Group.A, status=status, manual=manual)
            assert plan_player(replace(locked, active_job=active)) == Cancel(
                active.job_id, locked.unique_id, "custom portrait", status
            )


def test_unknown_age_band_does_not_trigger_a_redraw() -> None:
    img = ImageState(Group.A, club_id=10, age_band="W02")
    assert kind_of(state(A, image=img, age_band=None)) is None
    img = ImageState(Group.A, club_id=10, age_band=None)
    assert kind_of(state(A, image=img, age_band="W04")) is None


def test_club_change_and_band_change_make_one_kit_job() -> None:
    img = ImageState(Group.A, club_id=5, age_band="W02")
    assert kind_of(state(A, image=img, age_band="W04")) == "kit"


def test_academy_newgen_in_group_b_follows_transfers() -> None:
    img = ImageState(Group.A, club_id=5, age_band="W04")
    want = desired_job(state(B_TRACKED, image=img))
    assert want is not None and (want.kind, want.group) == ("kit", Group.B)


def test_promotion_into_a_is_redrawn_at_a_quality() -> None:
    for old in (Group.B, Group.C):
        img = ImageState(old, club_id=10, age_band="W04")
        want = desired_job(state(A_NEWGEN, image=img))
        assert want is not None and (want.kind, want.group) == ("upgrade", Group.A)


def test_promotion_from_c_to_b_is_not_redrawn() -> None:
    img = ImageState(Group.C, club_id=10, age_band="W04")
    assert kind_of(state(B, image=img)) is None


def test_demotion_is_not_redrawn() -> None:
    img = ImageState(Group.A, club_id=10, age_band="W04")
    assert kind_of(state(C, image=img)) is None


def test_up_to_date_picture_needs_nothing() -> None:
    img = ImageState(Group.A, club_id=10, age_band="W04")
    assert kind_of(state(A, image=img)) is None


# --- queue order -----------------------------------------------------------------------------


def test_queue_tiers() -> None:
    assert queue_position(Group.A, True, date(2026, 1, 1), 100)[0] == TIER_A_MY_CLUB
    assert queue_position(Group.A, False, None, 100)[0] == TIER_A
    assert queue_position(Group.B, True, None, 100)[0] == TIER_B  # only A sorts by arrival
    assert queue_position(Group.C, False, None, 100)[0] == TIER_C


def test_my_club_newest_arrivals_first() -> None:
    old = queue_position(Group.A, True, date(2020, 7, 1), 190)
    new = queue_position(Group.A, True, date(2026, 2, 1), 90)
    unknown = queue_position(Group.A, True, None, 190)
    assert sorted([old, unknown, new]) == [new, old, unknown]


def test_b_and_c_by_pa_descending() -> None:
    low = queue_position(Group.B, False, None, 141)
    high = queue_position(Group.B, False, None, 180)
    none = queue_position(Group.B, False, None, None)
    assert sorted([low, none, high]) == [high, low, none]


# --- reconciling with the queue ----------------------------------------------------------------


def test_enqueue_when_nothing_is_queued() -> None:
    action = plan_player(state())
    assert isinstance(action, Enqueue) and action.job.kind == "initial"


def test_matching_queued_job_means_no_change() -> None:
    assert plan_player(state(active_job=job())) is None


def test_later_period_replaces_a_running_seasonal_claim() -> None:
    image = ImageState(Group.B, 10, "W04", "2026:0/3")
    running = job("redraw", status="running", target_outfit="2026:1/3")
    person = state(B, image=image, active_job=running, outfit_period="2026:2/3")
    actions = plan([person])
    assert [(c.job_id, c.status) for c in actions.cancel] == [(running.job_id, "running")]
    assert [e.job.target_outfit for e in actions.enqueue] == ["2026:2/3"]


def test_running_job_is_left_alone() -> None:
    assert plan_player(state(NONE, active_job=job(status="running"))) is None
    assert plan_player(state(A, active_job=job(status="running"))) is None


def test_queued_job_is_cancelled_when_the_player_no_longer_qualifies() -> None:
    action = plan_player(state(NONE, active_job=job()))
    assert action == Cancel(99, 1, "no longer qualifies")


def test_queued_automatic_job_is_cancelled_when_age_disappears() -> None:
    player = state(B, age_band=None, active_job=job())
    assert plan_player(player) == Cancel(99, 1, "age unknown")
    assert plan_player(replace(player, classification=NONE)) == Cancel(99, 1, "no longer qualifies")


def test_queued_job_is_cancelled_when_no_longer_needed() -> None:
    img = ImageState(Group.B, club_id=10, age_band="W04")
    action = plan_player(state(B, image=img, active_job=job(kind="kit")))
    assert action == Cancel(99, 1, "no longer needed")


def test_manual_job_keeps_intent_despite_automatic_group_change() -> None:
    assert plan_player(state(NONE, manual_band="W04", active_job=job(manual=True))) is None
    assert (
        plan_player(state(A, manual_band="W04", active_job=job(manual=True, group=Group.C))) is None
    )


def test_manual_targets_refresh_without_losing_priority_or_reason() -> None:
    active = job("reroll", manual=True, tier=0, rank=-123, reason="requested: new face")
    action = plan_player(state(club_id=11, manual_band="W09", active_job=active))
    assert isinstance(action, Update)
    assert (action.job.kind, action.job.group, action.job.tier, action.job.rank) == (
        "reroll",
        Group.B,
        0,
        -123,
    )
    assert (action.job.target_club_id, action.job.target_band, action.job.reason) == (
        11,
        "W09",
        "requested: new face",
    )


def test_manual_request_is_cancelled_when_player_is_out_of_scope() -> None:
    action = plan_player(state(manual_allowed=False, active_job=job(manual=True)))
    assert action == Cancel(99, 1, "player no longer eligible")


def test_queued_manual_job_is_cancelled_when_its_age_band_disappears() -> None:
    player = state(manual_band=None, active_job=job(manual=True))
    assert plan_player(player) == Cancel(99, 1, "age unknown")


def test_queued_job_follows_a_group_change() -> None:
    action = plan_player(state(A_NEWGEN, active_job=job()))
    assert isinstance(action, Update)
    assert (action.job_id, action.job.group, action.job.tier) == (99, Group.A, TIER_A)


def test_queued_job_follows_a_club_change() -> None:
    action = plan_player(state(club_id=11, active_job=job()))
    assert isinstance(action, Update) and action.job.target_club_id == 11


def test_queued_job_follows_a_new_rank() -> None:
    action = plan_player(state(pa=170, active_job=job()))
    assert isinstance(action, Update) and action.job.rank == -170.0


def test_failed_job_is_not_requeued_for_the_same_target() -> None:
    failed = job(status="failed")
    assert plan_player(state(last_failed_job=failed)) is None


def test_failed_job_does_not_block_a_new_target() -> None:
    failed = job(status="failed", target_club_id=5)
    assert isinstance(plan_player(state(last_failed_job=failed)), Enqueue)


def test_failed_unknown_age_job_is_requeued_when_age_becomes_known() -> None:
    failed = job(status="failed", target_band=None)
    action = plan_player(state(age_band="W02", last_failed_job=failed))
    assert isinstance(action, Enqueue)
    assert (action.job.kind, action.job.target_band) == ("initial", "W02")
    assert not action.job.same_target(failed)


def test_plan_collects_actions() -> None:
    states = [
        state(unique_id=1),
        state(NONE, unique_id=2, active_job=job(job_id=2)),
        state(A_NEWGEN, unique_id=3, active_job=job(job_id=3)),
        state(unique_id=4, active_job=job(job_id=4)),
        state(NONE, unique_id=5),
    ]
    p = plan(states)
    assert [a.unique_id for a in p.enqueue] == [1]
    assert [a.job_id for a in p.cancel] == [2]
    assert [a.job_id for a in p.update] == [3]
    assert not p.empty


def test_planning_the_result_again_changes_nothing() -> None:
    first = plan([state(unique_id=i, pa=150 + i) for i in range(5)])
    queued = [
        replace(
            state(unique_id=a.unique_id, pa=150 + a.unique_id),
            active_job=job(
                job_id=a.unique_id,
                kind=a.job.kind,
                group=a.job.group,
                tier=a.job.tier,
                rank=a.job.rank,
                target_club_id=a.job.target_club_id,
                target_band=a.job.target_band,
            ),
        )
        for a in first.enqueue
    ]
    assert plan(queued).empty


# --- reference picture ----------------------------------------------------------------------


def test_redraws_at_my_club_use_the_reference_by_default(settings: Settings) -> None:
    for kind in ("kit", "age", "upgrade", "redraw"):
        assert reference_scale(kind, True, settings.reference) == 0.1, kind


def test_first_pictures_and_new_faces_never_use_one(settings: Settings) -> None:
    for kind in ("initial", "reroll"):
        assert reference_scale(kind, True, settings.reference) is None, kind


def test_players_elsewhere_get_none_unless_switched_on(settings: Settings) -> None:
    assert reference_scale("kit", False, settings.reference) is None
    on = replace(settings.reference, other_clubs=True)
    assert reference_scale("kit", False, on) == 0.1


def test_switching_the_reference_off_stops_it_everywhere(settings: Settings) -> None:
    off = replace(settings.reference, enabled=False, other_clubs=True)
    for kind in ("kit", "age", "upgrade", "redraw"):
        assert reference_scale(kind, True, off) is None
        assert reference_scale(kind, False, off) is None


def test_another_age_band_redraws_only_the_tracked() -> None:
    """A picture keeps its face and gender; only a tracked player is re-drawn by age band."""
    same = state(A, age_band="W05", at_my_club=True, image=ImageState(Group.A, 10, "W05"))
    assert desired_job(same) is None
    want = desired_job(replace(same, age_band="W06"))
    assert want is not None and (want.kind, want.reason) == ("age", "age band W05 to W06")
    assert kind_of(state(B, age_band="W06", image=ImageState(Group.B, 10, "W05"))) is None


def test_a_regular_journalist_is_redrawn_without_a_club() -> None:
    """A journalist pinned to A is tracked (classify.py) though they have no club or kit."""
    regular = Classification(Group.A, True, ("pinned to A", "tracked: a regular at my club"))
    img = ImageState(Group.A, None, "W04")
    assert kind_of(state(regular, club_id=None, media=True, image=img)) is None
    want = desired_job(state(regular, club_id=None, media=True, image=img, age_band="W05"))
    assert want is not None and (want.kind, want.reason) == ("age", "age band W04 to W05")
    upgrade = state(regular, club_id=None, media=True, image=ImageState(Group.B, None, "W04"))
    assert kind_of(upgrade) == "upgrade"
    # A press officer's club makes no kit re-draw either.
    moved = state(
        regular, club_id=7, media=True, age_band="W04", image=ImageState(Group.A, 10, "W04")
    )
    assert kind_of(moved) is None
    # A player without a club still waits for one.
    assert (
        kind_of(state(A, club_id=None, age_band="W05", image=ImageState(Group.A, 10, "W04")))
        is None
    )


def test_portrait_lock_preserves_jobs_already_requested_or_running() -> None:
    person = state(A, portrait_locked=True, manual_band="W04")
    assert desired_job(person) is None
    automatic = job("redraw", target_outfit="2026:0/2")
    assert plan_player(replace(person, active_job=automatic)) == Cancel(99, 1, "portrait locked")
    assert plan_player(replace(person, active_job=replace(automatic, status="running"))) is None
    for status in ("queued", "running"):
        assert (
            plan_player(replace(person, active_job=job(manual=True, kind="reroll", status=status)))
            is None
        )


@pytest.mark.parametrize("role", ["agent", "intermediary"])
@pytest.mark.parametrize("group", [Group.A, Group.B])
def test_agent_initial_only_even_if_age_group_and_outfit_change(role: str, group: Group) -> None:
    c = classified(group, False, [Why(role)])
    person = state(c, media=True, media_role=role, club_id=None, outfit_period="2026:1")
    first = desired_job(person)
    assert first is not None
    assert first.kind == "initial"
    assert first.group is group
    assert first.target_outfit is None

    existing = replace(person, image=ImageState(group, None, "W04", "2026:1"))
    promoted = classified(Group.A, False, [Why("super_agent")])
    for changed in (
        replace(existing, age_band="W08"),
        replace(existing, outfit_period="2027:1"),
        replace(existing, classification=promoted),
        replace(existing, classification=promoted, age_band="W08", outfit_period="2027:1"),
    ):
        assert desired_job(changed) is None
        assert plan_player(changed) is None


@pytest.mark.parametrize("role", ["agent", "intermediary"])
def test_agent_toggle_cancels_automatic_queue_and_keeps_manual_intent(role: str) -> None:
    person = state(
        NONE,
        media=True,
        media_role=role,
        club_id=None,
        active_job=job(target_club_id=None, tier=TIER_B_AGENT),
    )
    assert plan_player(person) == Cancel(99, 1, "no longer qualifies")
    for kind in ("redraw", "reroll"):
        manual = replace(
            person,
            image=ImageState(Group.B, None, "W04"),
            manual_band="W04",
            active_job=job(kind, Group.A, tier=0, manual=True, target_club_id=None),
        )
        assert plan_player(manual) is None
        assert plan_player(replace(manual, manual_allowed=False)) == Cancel(
            99, 1, "player no longer eligible"
        )
        assert plan_player(replace(manual, custom_portrait=True)) == Cancel(
            99, 1, "custom portrait"
        )


def test_agent_manual_and_automatic_photo_protection() -> None:
    person = state(B, media=True, media_role="agent", club_id=None)
    assert desired_job(person) is not None
    for blocked in ("automatic_photo_protection", "custom_portrait", "portrait_locked"):
        assert desired_job(replace(person, **{blocked: True})) is None


def test_agent_queue_tiers_and_lexicographic_order() -> None:
    player_b = queue_position(Group.B, True, None, 1)
    reporter_b = queue_position(Group.B, False, None, None, media_role="journalist")
    player_c = queue_position(Group.C, False, None, 200)

    def agent_pos(
        group: Group, elite: int, priority: int, ca: int, role: str = "agent"
    ) -> tuple[int, float]:
        return queue_position(
            group,
            False,
            None,
            None,
            media_role=role,
            agent_elite_client_count=elite,
            agent_priority_client_count=priority,
            agent_max_client_ca=ca,
        )

    ranked_b = [
        agent_pos(Group.B, 0, 3, 1),
        agent_pos(Group.B, 0, 2, 200),
        agent_pos(Group.B, 0, 2, 150),
        agent_pos(Group.B, 0, 0, 0),
        agent_pos(Group.B, 0, 0, 0, "intermediary"),
    ]
    assert ranked_b == sorted(set(ranked_b))
    assert {tier for tier, _ in ranked_b} == {TIER_B_AGENT}
    assert player_b < reporter_b < ranked_b[0] < ranked_b[-1] < player_c

    ranked_a = [
        agent_pos(Group.A, 4, 0, 150),
        agent_pos(Group.A, 3, 5, 150),
        agent_pos(Group.A, 3, 5, 149),
        agent_pos(Group.A, 3, 4, 200),
        agent_pos(Group.A, 0, 200, 200),
        agent_pos(Group.A, 0, 0, 0, "intermediary"),
    ]
    assert ranked_a == sorted(set(ranked_a))
    assert {tier for tier, _ in ranked_a} == {TIER_A}
    assert ranked_a[-1] < player_b


def test_promoted_seasonal_redraw_retains_display_kind():
    from kitshot.core.domain import display_job_kind
    from kitshot.core.job_records import Job

    pending = Job(
        id=1,
        unique_id=1,
        kind="redraw",
        group="b",
        target_club_id=10,
        target_band="W04",
        name="Synthetic",
        at_my_club=True,
        goalkeeper=False,
        height_cm=None,
        strength=None,
        age=45,
        target_outfit="2026:1/3",
    )
    promoted = replace(pending, manual=True, reason="requested: prioritize")
    ordinary = replace(promoted, reason="requested: new picture")
    assert pending.season_outfit and promoted.season_outfit
    assert promoted.display_kind == "season_outfit"
    assert (
        display_job_kind(
            "redraw", True, reason=promoted.reason, target_outfit=promoted.target_outfit
        )
        == "season_outfit"
    )
    assert not ordinary.season_outfit and ordinary.display_kind == "redraw"
