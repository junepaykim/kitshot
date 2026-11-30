"""One job-to-sheet mapping for preview and allocation (INV-09): a preview stores nothing, an
allocated sheet is the one previewed, and a stored sheet is reused, not sampled again."""

from __future__ import annotations

import os
import sqlite3
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from factories import PLAIN_PERSONALITY, media_person, player, snapshot, staff_member
from support.paths import ROOT

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.traits import BodyThresholds, sample_sheet
from kitshot.persistence import jobs
from kitshot.persistence.settings import Settings
from kitshot.persistence.sheet_store import (
    load_man_sheet,
    load_sheet,
    next_sheet_version,
    sheet_for,
)
from kitshot.pipeline.sync import run_sync
from kitshot.platform import procs

PLAYER, KEEPER, YOUTH_COACH, JOURNALIST = 701, 702, 704, 705
MANAGER = 708  # one whose sheet the manager flag changes (black hair, not silver)
LEANING = replace(PLAIN_PERSONALITY, pressure=20, ambition=20, controversy=20)
WEIGHT = 0  # personality off: at the default 2, both leaning people look otherwise
World = tuple[Career, Settings, dict[int, Job]]


@pytest.fixture
def world(conn: sqlite3.Connection, settings: Settings) -> World:
    """Five people queued, with body and personality settings off their defaults."""
    s = replace(
        settings,
        body=BodyThresholds(185, 195, 12, 19),
        personality=replace(settings.personality, weight=WEIGHT),
    )
    colours = {"nation": 5, "fm_skin_tone": 12, "fm_hair_colour": 11}
    people = snapshot(
        [replace(player(PLAYER, personality=LEANING), **colours), player(KEEPER, goalkeeper=True)],
        staff=[
            replace(staff_member(MANAGER, job="manager"), personality=LEANING, nation=5),
            staff_member(YOUTH_COACH, job="youth coach"),
        ],
        media=[replace(media_person(JOURNALIST), nation=5)],
    )
    run_sync(conn, people, s, save_file="career.fm")
    career = jobs.load_career(conn)
    assert career is not None
    queued = {j.unique_id: j for j in jobs.queued_jobs(conn, career.id, JobFilter())}
    assert sorted(queued) == [PLAYER, KEEPER, YOUTH_COACH, JOURNALIST, MANAGER]
    return career, s, queued


def contents(conn: sqlite3.Connection) -> tuple[int, dict[str, list[tuple]]]:
    tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    rows = {t: [tuple(r) for r in conn.execute(f"SELECT * FROM {t}")] for t in tables}
    return conn.total_changes, rows


def test_allocation_stores_the_previewed_sheets(
    conn: sqlite3.Connection, settings: Settings, world: World
) -> None:
    career, s, queued = world
    for uid, job in queued.items():
        version = next_sheet_version(conn, career.id, uid)
        before = contents(conn)
        sheet = jobs.preview_sheet(career.key, job, version, s)
        man = jobs.preview_man_sheet(career.key, job, version, s)
        assert contents(conn) == before
        # The mapping spelled out: only the first-team manager is sampled as a manager.
        shared = {
            "personality": job.personality,
            "personality_weight": WEIGHT,
            "fm_skin_tone": job.fm_skin_tone,
            "fm_hair_colour": job.fm_hair_colour,
        }
        body = {"height_cm": job.height_cm, "strength": job.strength, "body": s.body}
        manager = uid == MANAGER
        assert sheet == sample_sheet(career.key, uid, version, **body, **shared, manager=manager)
        assert man == sample_man_sheet(career.key, uid, version, nation=job.nation, **shared)
        running = jobs.claim(conn, career.id, job)
        assert jobs.allocate_sheet(conn, career, running, s.body, WEIGHT) == (version, sheet)
        assert jobs.allocate_man_sheet(conn, career, running, version, WEIGHT) == man
        assert load_sheet(conn, career.id, uid, version) == (version, sheet)
        assert load_man_sheet(conn, career.id, uid, version) == man
    # Allocated, not selected: a picture must pass its checks first.
    assert {r[0] for r in conn.execute("SELECT active_traits_version FROM players")} == {None}
    # For these people each input shows: the settings, and the manager's job.
    first, boss = queued[PLAYER], queued[MANAGER]
    for preview in (jobs.preview_sheet, jobs.preview_man_sheet):
        assert preview(career.key, first, 1, s) != preview(career.key, first, 1, settings)
    assert jobs.preview_sheet(career.key, boss, 1, s) != (
        jobs.preview_sheet(career.key, replace(boss, staff_job="youth coach"), 1, s)
    )


def test_a_stored_sheet_is_reused_not_sampled_again(
    conn: sqlite3.Connection, settings: Settings, world: World
) -> None:
    career, s, queued = world
    # A sheet stored before the job (an earlier picture's) is the job's sheet as it is.
    stored = sheet_for(conn, career.id, career.key, PLAYER, height_cm=200, strength=20)
    job = jobs.claim(conn, career.id, queued[PLAYER])
    assert stored[1] != jobs.preview_sheet(career.key, job, 1, s)
    assert jobs.allocate_sheet(conn, career, job, s.body, WEIGHT) == stored
    man = jobs.allocate_man_sheet(conn, career, job, 1, WEIGHT)
    # Interrupted, then drawn with other settings and facts: the assigned sheets stand.
    jobs.release(conn, job.id, "interrupted")
    again = jobs.queued_jobs(conn, career.id, JobFilter(), job_id=job.id)[0]
    again = replace(jobs.claim(conn, career.id, again), height_cm=150, nation=None)
    assert again.traits_version == 1
    changes = conn.total_changes
    weight = settings.personality.weight
    assert jobs.allocate_sheet(conn, career, again, settings.body, weight) == stored
    assert jobs.allocate_man_sheet(conn, career, again, 1, weight) == man
    assert conn.total_changes == changes
    assert conn.execute("SELECT COUNT(*) FROM traits").fetchone()[0] == 1


ORDERS = [
    ("kitshot.persistence.jobs", "kitshot.core.traits"),
    ("kitshot.core.traits", "kitshot.persistence.jobs"),
]


@pytest.mark.parametrize("modules", ORDERS)
def test_jobs_and_traits_import_cold_in_either_order(
    tmp_path: Path, modules: tuple[str, str]
) -> None:
    script = "".join(f"import {m}\n" for m in modules) + (
        "import sys\n"
        "from kitshot.persistence.jobs import preview_man_sheet, preview_sheet\n"
        "layers = ('kitshot.pipeline', 'kitshot.runtime', 'kitshot.web')\n"
        "assert not [m for m in sys.modules if m.startswith(layers)], 'loads a higher layer'\n"
    )
    result = procs.run_quiet(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
