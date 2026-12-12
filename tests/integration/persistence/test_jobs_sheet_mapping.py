"""One job-to-sheet mapping for preview and allocation (INV-09): a preview stores nothing, an
allocated sheet is the one previewed, and a stored sheet is reused, not sampled again."""

from __future__ import annotations

import os
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from threading import Barrier

import pytest
from factories import PLAIN_PERSONALITY, media_person, player, snapshot, staff_member
from support.paths import ROOT

from kitshot.core.body import BodyThresholds
from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.man_traits import sample_man_sheet
from kitshot.core.manager_prompt import default_appearance
from kitshot.core.manager_studio import GENDERS
from kitshot.core.traits import picture_seed, sample_sheet
from kitshot.persistence import db, jobs
from kitshot.persistence.settings import Settings, load_settings, set_override
from kitshot.persistence.sheet_store import (
    load_man_sheet,
    load_sheet,
    manager_appearance_defaults,
    next_sheet_version,
    select_sheet,
    sheet_for,
)
from kitshot.pipeline import manual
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
            "palette_mode": s.style.palette_mode,
            "banned_traits": s.my_club.banned_traits if job.at_my_club else frozenset(),
            "round_eyes": s.my_club.round_eyes if job.at_my_club else 0.0,
            "nation": job.nation,
        }
        body = {"height_cm": job.height_cm, "strength": job.strength, "body": s.body}
        manager = uid == MANAGER
        assert sheet == sample_sheet(career.key, uid, version, **body, **shared, manager=manager)
        assert man == sample_man_sheet(career.key, uid, version, **shared)
        if uid in (MANAGER, YOUTH_COACH, JOURNALIST):
            assert job.fm_hair_colour is None and job.fm_skin_tone is None
            for assigned in (sheet.appearance, man.appearance):
                assert (assigned.hair_origin, assigned.skin_origin) == ("fallback", "fallback")
                assert assigned.source_hair_code is None and assigned.source_skin_code is None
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


def test_unallocated_jobs_follow_current_mode_but_redraw_and_retry_keep_their_sheet(conn, world):
    career, settings, queued = world
    first = queued[PLAYER]
    assert jobs.preview_sheet(career.key, first, 1, settings).palette_mode == "faithful"
    current = set_override(conn, "style.palette_mode", "stylized")
    expected = jobs.preview_sheet(career.key, first, 1, current)
    expected_man = jobs.preview_man_sheet(career.key, first, 1, current, conn=conn)
    running = jobs.claim(conn, career.id, first)
    version, sheet = jobs.allocate_sheet(
        conn, career, running, current.body, current.personality.weight
    )
    assert (version, sheet) == (1, expected)
    select_sheet(conn, career.id, PLAYER, version)
    jobs.release(conn, running.id, "interrupted before male allocation")
    current = set_override(conn, "style.palette_mode", "free")
    conn.execute(
        "UPDATE players SET fm_skin_tone=0, fm_hair_colour=15 WHERE unique_id=?", (PLAYER,)
    )
    (retry,) = jobs.queued_jobs(conn, career.id, JobFilter(), job_id=running.id)
    before = contents(conn)
    assert jobs.preview_sheet(career.key, retry, version, current, conn=conn) == expected
    assert jobs.preview_man_sheet(career.key, retry, version, current, conn=conn) == expected_man
    assert contents(conn) == before
    running = jobs.claim(conn, career.id, retry)
    assert jobs.allocate_sheet(conn, career, running, current.body, 0) == (version, sheet)
    assert jobs.allocate_man_sheet(conn, career, running, version, 0) == expected_man
    jobs.finish(conn, running.id, "done", 1)

    def queue(kind):
        row = conn.execute(
            "SELECT * FROM players WHERE career_id=? AND unique_id=?", (career.id, PLAYER)
        ).fetchone()
        jobs.queue_manual(conn, career.id, row, kind, first.group, 0, kind, current)
        return next(
            j for j in jobs.queued_jobs(conn, career.id, JobFilter()) if j.unique_id == PLAYER
        )

    reroll = queue("reroll")
    version = next_sheet_version(conn, career.id, PLAYER)
    preview = jobs.preview_sheet(career.key, reroll, version, current)
    running = jobs.claim(conn, career.id, reroll)
    assert jobs.allocate_sheet(conn, career, running, current.body, current.personality.weight) == (
        2,
        preview,
    )
    assert preview.palette_mode == "free" and preview.source_skin_code == 0
    assert preview.base_seed != sheet.base_seed
    assert load_sheet(conn, career.id, PLAYER) == (1, sheet)
    jobs.finish(conn, running.id, "failed", 1)
    assert load_sheet(conn, career.id, PLAYER) == (1, sheet)
    assert next_sheet_version(conn, career.id, PLAYER) == 3
    current = set_override(conn, "style.palette_mode", "faithful")
    manual.retry(conn, career.id, PLAYER, current)
    retry = next(j for j in jobs.queued_jobs(conn, career.id, JobFilter()) if j.unique_id == PLAYER)
    assert retry.traits_version == 2
    running = jobs.claim(conn, career.id, retry)
    assert jobs.allocate_sheet(conn, career, running, current.body, 0) == (2, preview)
    jobs.finish(conn, running.id, "failed", 1)
    redraw = jobs.claim(conn, career.id, queue("redraw"))
    _, restored = jobs.allocate_sheet(
        conn, career, redraw, current.body, current.personality.weight
    )
    assert restored == sheet
    assert picture_seed(restored.base_seed, 7, 1, 2) == picture_seed(expected.base_seed, 7, 1, 2)


def test_racing_claims_and_preview_allocate_only_one_first_version(conn, world, tmp_path):
    career, _, queued = world
    first = queued[PLAYER]
    path = tmp_path / "concurrent.db"
    current = set_override(conn, "style.palette_mode", "free")
    with closing(db.connect(path)) as target:
        conn.backup(target)
    gate = Barrier(3)

    def race(preview):
        with closing(db.connect(path)) as other:
            gate.wait(timeout=10)
            if preview:
                return jobs.preview_man_sheet(career.key, first, 1, current, conn=other)

            def prepare(running):
                version, _ = jobs.allocate_sheet(
                    other, career, running, current.body, current.personality.weight
                )
                jobs.allocate_man_sheet(other, career, running, version, current.personality.weight)
                return replace(running, traits_version=version)

            try:
                return jobs.claim(other, career.id, first, prepare=prepare)
            except jobs.JobGone:
                return None

    with ThreadPoolExecutor(max_workers=3) as pool:
        preview, *claims = pool.map(race, (True, False, False))
    with closing(db.connect(path)) as final:
        [(version,)] = final.execute("SELECT version FROM traits")
        assert version == 1
        assert len([j for j in claims if j is not None and j.traits_version == version]) == 1
        assert load_man_sheet(final, career.id, PLAYER, version) == preview
        assert (
            final.execute("SELECT traits_version FROM jobs WHERE id=?", (first.id,)).fetchone()[0]
            == 1
        )


def test_unselected_first_reroll_does_not_become_the_default(conn, world):
    career, settings, queued = world
    first = queued[PLAYER]
    conn.execute("UPDATE jobs SET kind='reroll' WHERE id=?", (first.id,))
    (job,) = jobs.queued_jobs(conn, career.id, JobFilter(), job_id=first.id)
    running = jobs.claim(conn, career.id, job)
    version, sheet = jobs.allocate_sheet(conn, career, running, settings.body, 0)
    assert load_sheet(conn, career.id, PLAYER, version) == (1, sheet)
    assert load_sheet(conn, career.id, PLAYER) is None
    jobs.finish(conn, job.id, "failed", 1)
    assert load_sheet(conn, career.id, PLAYER) is None
    assert next_sheet_version(conn, career.id, PLAYER) == 2


def test_replacing_a_queued_reroll_cannot_select_its_abandoned_sheet(conn, world):
    career, settings, queued = world
    first = queued[PLAYER]
    conn.execute("UPDATE jobs SET kind='reroll' WHERE id=?", (first.id,))
    (reroll,) = jobs.queued_jobs(conn, career.id, JobFilter(), job_id=first.id)
    running = jobs.claim(conn, career.id, reroll)
    assert jobs.allocate_sheet(conn, career, running, settings.body, 0)[0] == 1
    jobs.release(conn, running.id, "interrupted")
    player_row = conn.execute(
        "SELECT * FROM players WHERE career_id=? AND unique_id=?", (career.id, PLAYER)
    ).fetchone()
    jobs.queue_manual(
        conn, career.id, player_row, "redraw", first.group, 0, "new picture", settings
    )
    assert load_sheet(conn, career.id, PLAYER) is None
    (replacement,) = jobs.queued_jobs(conn, career.id, JobFilter(), job_id=first.id)
    assert replacement.traits_version is None
    running = jobs.claim(conn, career.id, replacement)
    assert jobs.allocate_sheet(conn, career, running, settings.body, 0)[0] == 2


def test_allocation_accepts_the_previews_custom_defaults(conn, config_file, world):
    career, _, queued = world
    config_file.write_text(
        config_file.read_text(encoding="utf-8").replace(
            'palette_mode = "faithful"', 'palette_mode = "free"'
        ),
        encoding="utf-8",
    )
    custom = load_settings(conn, config_file)
    assert custom.style.palette_mode == "free"
    initial = queued[KEEPER]
    expected = jobs.preview_sheet(career.key, initial, 1, custom)
    running = jobs.claim(conn, career.id, initial)
    assert jobs.allocate_sheet(
        conn, career, running, custom.body, custom.personality.weight, settings=custom
    ) == (1, expected)


def test_selected_manager_defaults_preview_the_pinned_companion_without_storing_it(conn, world):
    career, _, _ = world
    sheet_for(
        conn,
        career.id,
        career.key,
        MANAGER,
        manager=True,
        nation=5,
        fm_hair_colour=17,
        fm_skin_tone=0,
        height_cm=None,
        strength=None,
        palette_mode="stylized",
    )
    before = contents(conn)
    original = manager_appearance_defaults(
        conn, career, MANAGER, age=45, nation=5, fm_hair_colour=17, fm_skin_tone=0
    )
    changed = manager_appearance_defaults(
        conn, career, MANAGER, age=45, nation=12, fm_hair_colour=4, fm_skin_tone=19
    )
    assert original == changed
    assert contents(conn) == before and load_man_sheet(conn, career.id, MANAGER, 1) is None
    assert "45 years old" in original["man"] and "45 years old" in original["woman"]


def test_manager_defaults_use_current_policy_for_a_first_face(conn, world):
    career, _, _ = world
    facts = {"age": 37, "nation": 5, "fm_hair_colour": 17, "fm_skin_tone": 12}
    policy = {"palette_mode": "stylized", "photo": False, "banned_traits": ("glasses", "clip")}
    before = contents(conn)
    defaults = manager_appearance_defaults(conn, career, MANAGER, **facts, **policy)
    assert defaults == {
        gender: default_appearance(gender, career.key, MANAGER, **facts, **policy)
        for gender in GENDERS
    }
    assert defaults != manager_appearance_defaults(conn, career, MANAGER, **facts)
    assert contents(conn) == before


def test_supplied_job_sheets_take_precedence_over_selected_studio_face(conn, world):
    career, _, _ = world
    facts = {"age": 37, "nation": 5, "fm_hair_colour": 17, "fm_skin_tone": 12}
    sheet_for(conn, career.id, career.key, MANAGER, height_cm=None, strength=None)
    selected = manager_appearance_defaults(conn, career, MANAGER, **facts)
    version = next_sheet_version(conn, career.id, MANAGER)
    sheet = replace(
        sample_sheet(career.key, MANAGER, version, palette_mode="free"), accessory="glasses"
    )
    man = replace(sample_man_sheet(career.key, MANAGER, version, palette_mode="free"), glasses=True)
    resolved = {
        "sheet": sheet,
        "man": man,
        "version": version,
        "palette_mode": "faithful",
        "photo": False,
    }
    before = contents(conn)
    suggested = manager_appearance_defaults(conn, career, MANAGER, **facts, **resolved)
    assert suggested != selected
    assert all("glasses" in value for value in suggested.values())
    hidden = manager_appearance_defaults(
        conn, career, MANAGER, **facts, **resolved, banned_traits=("glasses",)
    )
    assert all("glasses" not in value for value in hidden.values())
    assert hidden == {
        gender: default_appearance(
            gender, career.key, MANAGER, **facts, **resolved, banned_traits=("glasses",)
        )
        for gender in GENDERS
    }
    assert contents(conn) == before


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
