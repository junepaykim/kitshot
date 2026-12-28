"""FEAT-021 model grouping in the SQLite queue."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import Mock

import pytest

from kitshot.core.job_records import Job, JobFilter
from kitshot.core.planner import TIER_A, TIER_A_MY_CLUB, TIER_B, TIER_B_AGENT, TIER_C, TIER_MANUAL
from kitshot.core.settings_values import StyleSettings
from kitshot.persistence import jobs
from kitshot.persistence.settings import load_settings, set_override
from kitshot.pipeline import settings_history
from kitshot.pipeline.worker import PRE_ENCODE_JOBS

MODELS = ("realvis", "animagine", "zimage_turbo")


@dataclass(frozen=True)
class Pending:
    uid: int
    rank: float
    staff: bool = False
    media_role: str | None = None
    at_my_club: bool = False
    tier: int = TIER_A
    group: str = "a"
    skipped: int = 0
    status: str = "queued"


@pytest.fixture
def queue(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.execute(
        "INSERT INTO careers (id, key, display_name, fingerprint, created_at, updated_at)"
        " VALUES (1, 'career', 'Club', '[]', 'now', 'now')"
    )
    return conn


def insert(conn: sqlite3.Connection, *entries: Pending) -> None:
    conn.executemany(
        "INSERT INTO players (career_id, unique_id, name, ca, is_newgen, in_scope,"
        " at_my_club, in_my_league, in_continental, academy, is_staff, media_role)"
        " VALUES (1, ?, ?, 100, 0, 1, ?, 0, 0, 0, ?, ?)",
        [
            (row.uid, f"Person {row.uid}", row.at_my_club, row.staff, row.media_role)
            for row in entries
        ],
    )
    conn.executemany(
        "INSERT INTO jobs (career_id, unique_id, kind, group_name, manual, tier, rank, skipped,"
        " status, reason, created_at, updated_at)"
        " VALUES (1, ?, 'initial', ?, ?, ?, ?, ?, ?, 'test', 'now', 'now')",
        [
            (
                row.uid,
                row.group,
                row.tier == TIER_MANUAL,
                row.tier,
                row.rank,
                row.skipped,
                row.status,
            )
            for row in entries
        ],
    )


def people(queued: list[Job]) -> list[int]:
    return [job.unique_id for job in queued]


@pytest.mark.parametrize("resident", [None, "animagine", "zimage_turbo"])
def test_role_model_grouping_looks_past_the_old_window_and_bounds_decoding(
    queue: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    resident: str | None,
) -> None:
    players = list(range(1, PRE_ENCODE_JOBS + 9))
    staff = [101, 102, 103]
    insert(
        queue,
        *(Pending(uid, rank=uid) for uid in players),
        Pending(staff[0], rank=101, staff=True),
        Pending(staff[1], rank=102, media_role="personal assistant"),
        Pending(staff[2], rank=103, media_role="press officer"),
    )
    decode = Mock(wraps=jobs.personality_from_json)
    monkeypatch.setattr(jobs, "personality_from_json", decode)
    result = jobs.queued_jobs(
        queue,
        1,
        JobFilter(),
        limit=PRE_ENCODE_JOBS,
        role_models=MODELS,
        resident_model=resident,
    )
    expected = staff + players if resident == "animagine" else players + staff
    assert people(result) == expected[:PRE_ENCODE_JOBS]
    assert decode.call_count == PRE_ENCODE_JOBS < len(expected)


def test_role_model_order_preserves_exact_skip_sequence_tiers_and_head_ties(
    queue: sqlite3.Connection,
) -> None:
    insert(
        queue,
        Pending(1, rank=5, staff=True),
        Pending(2, rank=0, media_role="journalist"),
        Pending(3, rank=0, staff=True),
        Pending(4, rank=0),
        Pending(5, rank=1),
        Pending(6, rank=0, tier=TIER_MANUAL, group="c"),
        Pending(7, rank=-9, tier=TIER_A_MY_CLUB, at_my_club=True),
        Pending(8, rank=-30, tier=TIER_B, group="b", staff=True),
        Pending(9, rank=-50, tier=TIER_C, group="c"),
        Pending(10, rank=0, tier=TIER_C, group="c", skipped=2),
        Pending(11, rank=0, tier=TIER_MANUAL, skipped=10, staff=True),
        Pending(12, rank=0, tier=TIER_C, group="c", skipped=2, staff=True),
        Pending(13, rank=0, staff=True),
    )
    cold = jobs.queued_jobs(queue, 1, JobFilter(), role_models=MODELS)
    # The Staff head's ID is 3 (rank 0). The earlier ID 1 belongs to a lower-ranked Staff job.
    assert people(cold) == [6, 7, 2, 3, 13, 1, 4, 5, 8, 9, 10, 12, 11]
    resident = jobs.queued_jobs(
        queue, 1, JobFilter(), role_models=MODELS, resident_model="animagine"
    )
    assert people(resident) == [6, 7, 3, 13, 1, 2, 4, 5, 8, 9, 12, 10, 11]

    reads: list[str] = []
    queue.set_trace_callback(reads.append)
    legacy = jobs.queued_jobs(queue, 1, JobFilter())
    assert people(legacy) == [6, 7, 2, 3, 4, 13, 5, 1, 8, 9, 10, 12, 11]
    assert (
        jobs.queued_jobs(
            queue, 1, JobFilter(), role_models=("realvis",) * 3, resident_model="animagine"
        )
        == legacy
    )
    queue.set_trace_callback(None)
    assert len(reads) == 2 and reads[0] == reads[1]


def test_role_model_group_heads_use_filtered_people_before_the_limit(
    queue: sqlite3.Connection,
) -> None:
    insert(
        queue,
        Pending(1, rank=0, tier=TIER_MANUAL, group="c"),
        Pending(2, rank=0, staff=True, tier=TIER_B, group="b"),
        Pending(3, rank=1, staff=True, at_my_club=True, tier=TIER_B, group="b"),
        Pending(4, rank=2, staff=True, at_my_club=True, tier=TIER_B, group="b"),
        Pending(5, rank=3, at_my_club=True, tier=TIER_B, group="b"),
        Pending(6, rank=4, staff=True, at_my_club=True, tier=TIER_B, group="b"),
        Pending(7, rank=5, at_my_club=True, tier=TIER_B, group="b"),
        Pending(8, rank=0, staff=True, at_my_club=True, tier=TIER_C, group="c"),
        Pending(9, rank=0, staff=True, at_my_club=True, tier=TIER_B, group="b", status="cancelled"),
    )
    queue.execute(
        "INSERT INTO custom_portraits(career_id, unique_id, digest, png)"
        " VALUES (1, 3, 'custom-portrait', X'01')"
    )
    selection = JobFilter(frozenset({"b"}), my_club_only=True, manual_always=True)
    assert jobs.queued_counts(queue, 1, selection) == {"b": 4, "c": 1}
    args = {"limit": 3, "exclude_people": (4,), "role_models": MODELS}
    assert people(jobs.queued_jobs(queue, 1, selection, **args)) == [1, 5, 7]
    assert people(jobs.queued_jobs(queue, 1, selection, resident_model="animagine", **args)) == [
        1,
        6,
        5,
    ]
    mine_without_manual = JobFilter(frozenset({"b"}), my_club_only=True)
    assert people(jobs.queued_jobs(queue, 1, mine_without_manual, **args)) == [5, 7, 6]
    only_manual = JobFilter(frozenset(), my_club_only=True, manual_always=True)
    assert people(jobs.queued_jobs(queue, 1, only_manual, **args)) == [1]


@pytest.mark.parametrize(
    ("staff_model", "journalist_model"),
    [("animagine", "zimage_turbo"), ("animagine", "animagine"), ("same", "animagine")],
)
def test_sql_queue_groups_match_the_role_resolver_when_roles_share_keys(
    queue: sqlite3.Connection, staff_model: str, journalist_model: str
) -> None:
    insert(
        queue,
        Pending(1, rank=0),
        Pending(2, rank=1, media_role="journalist"),
        Pending(3, rank=2, staff=True),
        Pending(4, rank=3, media_role="personal assistant"),
        Pending(5, rank=4),
        Pending(6, rank=5, media_role="press officer"),
        Pending(7, rank=6, staff=True, media_role="journalist"),
        Pending(8, rank=7, media_role="journalist"),
        Pending(9, rank=8, media_role="player liaison officer"),
        Pending(10, rank=9, media_role="supporter spokesperson"),
        Pending(11, rank=10, media_role="agent"),
        Pending(12, rank=11, media_role="intermediary"),
    )
    style = StyleSettings("realvis", staff_model=staff_model, journalist_model=journalist_model)
    eligible = jobs.queued_jobs(queue, 1, JobFilter())
    for job in eligible:
        if job.media_role in ("agent", "intermediary"):
            assert job.portrait_model(style) == style.role_models()[2]
    for resident in (None, *style.active_models()):
        groups: dict[str, list[Job]] = {}
        for job in eligible:
            groups.setdefault(job.portrait_model(style), []).append(job)
        expected = groups.pop(resident, []) if resident is not None else []
        expected += [job for batch in groups.values() for job in batch]
        assert (
            jobs.queued_jobs(
                queue, 1, JobFilter(), role_models=style.role_models(), resident_model=resident
            )
            == expected
        )


def test_role_model_selection_sees_priority_arrivals_and_still_revalidates_claims(
    queue: sqlite3.Connection,
) -> None:
    insert(queue, Pending(1, rank=0), Pending(2, rank=1, staff=True))
    selection = JobFilter()
    (selected,) = jobs.queued_jobs(
        queue, 1, selection, limit=1, role_models=MODELS, resident_model="animagine"
    )
    assert selected.unique_id == 2
    insert(queue, Pending(3, rank=0, tier=TIER_MANUAL))
    assert people(
        jobs.queued_jobs(
            queue, 1, selection, limit=1, role_models=MODELS, resident_model="animagine"
        )
    ) == [3]
    queue.execute("UPDATE jobs SET revision = revision + 1 WHERE id = ?", (selected.id,))
    with pytest.raises(jobs.JobGone, match="changed or is no longer queued"):
        jobs.claim(queue, 1, selected)

    reads: list[str] = []
    queue.set_trace_callback(reads.append)
    lookup = jobs.queued_jobs(
        queue, 1, selection, job_id=selected.id, role_models=MODELS, resident_model="realvis"
    )
    assert lookup == jobs.queued_jobs(queue, 1, selection, job_id=selected.id)
    queue.set_trace_callback(None)
    assert len(reads) == 2 and reads[0] == reads[1]
    assert people(lookup) == [2] and lookup[0].revision == selected.revision + 1
    assert jobs.claim(queue, 1, lookup[0]).revision == selected.revision + 2


def test_agent_b_tier_stays_after_player_and_journalist_b_even_with_model_grouping(
    queue: sqlite3.Connection,
) -> None:
    insert(
        queue,
        Pending(1, rank=-1, group="a", tier=TIER_A, media_role="agent"),
        Pending(2, rank=-1, group="b", tier=TIER_B),
        Pending(3, rank=-2, group="b", tier=TIER_B, media_role="journalist"),
        Pending(4, rank=-301, group="b", tier=TIER_B_AGENT, media_role="agent"),
        Pending(5, rank=-201, group="b", tier=TIER_B_AGENT, media_role="agent"),
        Pending(6, rank=-200, group="b", tier=TIER_B_AGENT, media_role="intermediary"),
        Pending(7, rank=-999, group="c", tier=TIER_C),
    )
    for model in (None, *MODELS):
        selected = jobs.queued_jobs(queue, 1, JobFilter(), role_models=MODELS, resident_model=model)
        assert selected[0].unique_id == 1
        assert {job.unique_id for job in selected[1:3]} == {2, 3}
        assert people(selected[3:]) == [4, 5, 6, 7]


def test_model_onboarding_changes_future_role_resolution_without_requeue(
    queue: sqlite3.Connection, config_file: Path
) -> None:
    insert(
        queue,
        Pending(1, rank=0),
        Pending(2, rank=1, staff=True),
        Pending(3, rank=2, media_role="journalist"),
    )
    set_override(queue, "style.staff_model", "realvis", config_file)
    before = queue.execute("SELECT * FROM jobs ORDER BY id").fetchall()
    original = load_settings(queue, config_file).style
    assert original.role_models() == ("animagine", "realvis", "animagine")
    chosen = settings_history.decide_model_onboarding(
        queue, "zimage_turbo", defaults_path=config_file
    )
    style = chosen.settings.style
    assert style.role_models() == ("zimage_turbo", "realvis", "zimage_turbo")
    selected = jobs.queued_jobs(queue, 1, JobFilter(), role_models=style.role_models())
    assert {job.unique_id: job.portrait_model(style) for job in selected} == {
        1: "zimage_turbo",
        2: "realvis",
        3: "zimage_turbo",
    }
    assert queue.execute("SELECT * FROM jobs ORDER BY id").fetchall() == before
