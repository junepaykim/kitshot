"""Reservations survive interruptions, folder rekeys and discarded lookahead."""

from __future__ import annotations

import sqlite3
from dataclasses import replace
from datetime import date

import pytest
from factories import player, snapshot
from support.portrait_io import portrait_io

from kitshot.core.classify import Group
from kitshot.core.job_records import JobFilter
from kitshot.core.planner import DesiredJob, Plan, Update
from kitshot.persistence import jobs
from kitshot.persistence.db import transaction
from kitshot.persistence.image_store import ImageStore, master_dir
from kitshot.persistence.portrait_versions import (
    move_logical_floor,
    peek_version,
    reserve_version,
    seed_image_floor,
)
from kitshot.persistence.settings import load_settings
from kitshot.persistence.sheet_store import load_sheet, select_sheet
from kitshot.pipeline.draw_files import SheetInputs, claim_and_prepare
from kitshot.pipeline.sync import run_sync


@pytest.fixture
def queued(conn, config_file):
    settings = load_settings(conn, config_file)
    career = run_sync(conn, snapshot([player(711)]), settings, save_file="career.fm").career
    (job,) = jobs.queued_jobs(conn, career.id, JobFilter())
    return career, job, SheetInputs.for_job(job, settings)


def test_claim_reserves_the_job_once_and_replacement_never_inherits(conn, queued, monkeypatch):
    career, job, inputs = queued
    data = inputs.settings.paths.data_dir
    store = ImageStore(conn, data, career)
    before = conn.total_changes
    with portrait_io(monkeypatch, data) as calls:
        assert store.next_version(job.unique_id) == store.next_version(job.unique_id) == 1
    assert calls == []
    assert conn.total_changes == before

    first = claim_and_prepare(conn, career, job, inputs)
    assert first.reserved_portrait_version == 1 and store.next_version(job.unique_id) == 2
    # The process can die after the encode but before the SQLite record exists.
    folder = master_dir(data, career.key, job.unique_id)
    folder.mkdir(parents=True)
    (folder / "v001.png").write_bytes(b"interrupted v1")
    jobs.release(conn, first.id, "interrupted")
    (retry,) = jobs.queued_jobs(conn, career.id, JobFilter())
    with portrait_io(monkeypatch, data) as calls:
        resumed = claim_and_prepare(conn, career, retry, inputs)
    assert calls == []
    assert resumed.reserved_portrait_version == 1

    jobs.release(conn, first.id, "interrupted")
    person = conn.execute("SELECT * FROM players WHERE unique_id=?", (job.unique_id,)).fetchone()
    jobs.queue_manual(conn, career.id, person, "redraw", job.group, 0, "redraw", inputs.settings)
    (replacement,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert replacement.id == first.id and replacement.reserved_portrait_version is None
    assert claim_and_prepare(conn, career, replacement, inputs).reserved_portrait_version == 2
    assert (folder / "v001.png").read_bytes() == b"interrupted v1"


def test_legacy_disk_conflict_is_deferred_then_skipped_without_scanning(conn, queued, monkeypatch):
    career, job, inputs = queued
    data = inputs.settings.paths.data_dir
    folder = master_dir(data, career.key, job.unique_id)
    folder.mkdir(parents=True)
    # A rekeyed owner left a higher-numbered file in the requested namespace. v001 is gone.
    conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
        "negative_prompt,seed,master_path,is_current,created_at) VALUES(?,?,40,'initial','b',"
        "'m','','',1,?,0,'')",
        (career.id, 9001, f"masters/old/{job.unique_id}/v040.png"),
    )
    conn.execute(
        """UPDATE portrait_retention_backfill SET pass='versions',upper_bounds='{"images":1,"career_images":{"1":[1,40]}}',
        cursor_key='{"after":0}'"""
    )
    # The next file is a separate v31 crash residue with no database row.
    orphan = folder / "v041-candidates"
    orphan.mkdir()
    with portrait_io(monkeypatch, data) as calls:
        assert (
            peek_version(conn, career.id, job.unique_id) == 1
        )  # provisional while the legacy floor is unknown
    assert calls == []
    with portrait_io(monkeypatch, data) as calls, pytest.raises(sqlite3.OperationalError):
        claim_and_prepare(conn, career, job, inputs)
    assert not any(op in ("listdir", "scandir") for op, _ in calls)
    assert tuple(conn.execute("SELECT status,reserved_portrait_version FROM jobs").fetchone()) == (
        "queued",
        None,
    )
    assert not list(conn.execute("SELECT * FROM portrait_version_floor"))
    # Another namespace already has logical history at the captured career ceiling.
    # It can reserve safely while the physical folder below still has an unknown floor.
    with transaction(conn):
        assert reserve_version(conn, career.id, 9001, output_occupied=lambda version: False) == 41
    with transaction(conn):
        seed_image_floor(conn, career.id, 9001, 40, f"masters/old/{job.unique_id}/v040.png", None)
        conn.execute("UPDATE portrait_retention_backfill SET pass='classify'")
    with portrait_io(monkeypatch, data) as calls:
        claimed = claim_and_prepare(conn, career, job, inputs)
    assert claimed.reserved_portrait_version == 42 and orphan.is_dir()
    assert not any(op in ("listdir", "scandir") for op, _ in calls)


def test_distinct_logical_and_physical_floors_include_both_paths(conn, queued):
    career, _, _ = queued
    with transaction(conn):
        seed_image_floor(
            conn, career.id, 10, 95, r"masters\old\20\v095.png", "masters/old/30/v095.png"
        )
        move_logical_floor(conn, career.id, 10, 11)
        assert reserve_version(conn, career.id, 11, folder_uid=30) == 96
        assert reserve_version(conn, career.id, 15, folder_uid=30) == 97
    floors = dict(conn.execute("SELECT folder_uid,last_version FROM portrait_version_floor"))
    assert floors == {10: 95, 20: 95, 30: 97, 11: 96, 15: 97}


def test_crowded_legacy_folder_releases_the_write_lock_before_more_probes(conn, queued):
    career, job, _ = queued
    seen = []

    def occupied(version):
        seen.append(version)
        return version < 21

    with pytest.raises(jobs.JobGone, match="retry claim"):
        jobs.claim(conn, career.id, job, output_occupied=occupied)
    assert 0 < len(seen) < 21 and not conn.in_transaction
    assert jobs.queued_jobs(conn, career.id, JobFilter()) == [job]
    with pytest.raises(jobs.JobGone):
        jobs.claim(conn, career.id, job, output_occupied=occupied)
    assert (
        jobs.claim(conn, career.id, job, output_occupied=occupied).reserved_portrait_version == 21
    )
    assert seen == list(range(1, 22))


def test_replanning_reuses_only_an_unchanged_target(conn, queued):
    career, job, inputs = queued
    running = claim_and_prepare(conn, career, job, inputs)
    jobs.release(conn, job.id, "interrupted before commit")
    reprioritised = DesiredJob(
        job.kind,
        Group(job.group),
        2,
        -100,
        job.target_club_id,
        job.target_band,
        "queue priority",
        job.target_outfit,
    )
    with transaction(conn):
        jobs.apply_plan(
            conn, career.id, Plan(update=(Update(job.id, job.unique_id, reprioritised),))
        )
    (same,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert same.reserved_portrait_version == running.reserved_portrait_version == 1
    with transaction(conn):
        jobs.apply_plan(
            conn,
            career.id,
            Plan(
                update=(Update(job.id, job.unique_id, replace(reprioritised, target_club_id=812)),)
            ),
        )
    (new_target,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert new_target.reserved_portrait_version is None
    assert claim_and_prepare(conn, career, new_target, inputs).reserved_portrait_version == 2


def test_recycled_uid_cannot_resume_previous_sheet_or_failed_reroll(conn, queued):
    career, job, inputs = queued
    old = claim_and_prepare(conn, career, job, inputs)
    assert old.traits_version == 1
    select_sheet(conn, career.id, job.unique_id, old.traits_version)
    jobs.finish(conn, old.id, "failed", 1)
    recycled = player(job.unique_id, name="Different person", birth_date=date(1997, 10, 2))
    run_sync(conn, snapshot([recycled]), inputs.settings, save_file="career.fm")
    assert load_sheet(conn, career.id, job.unique_id) is None
    assert load_sheet(conn, career.id, job.unique_id, old.traits_version) is not None
    person = conn.execute("SELECT * FROM players WHERE unique_id=?", (job.unique_id,)).fetchone()
    jobs.queue_manual(
        conn,
        career.id,
        person,
        "redraw",
        job.group,
        0,
        "requested: retry",
        inputs.settings,
    )
    (new,) = jobs.queued_jobs(conn, career.id, JobFilter())
    assert new.traits_version is None
    claimed = claim_and_prepare(conn, career, new, inputs)
    assert claimed.traits_version == claimed.reserved_portrait_version == 2


def test_no_pixel_terminal_failure_keeps_previous_rejection_on_review(conn, queued):
    career, job, _ = queued
    owner = conn.execute(
        "SELECT id FROM portrait_retention_owners WHERE career_id=? AND unique_id=?",
        (career.id, job.unique_id),
    ).fetchone()
    if owner is None:
        owner = conn.execute(
            "INSERT INTO portrait_retention_owners(career_id,unique_id) VALUES(?,?) RETURNING id",
            (career.id, job.unique_id),
        ).fetchone()
    for version in (1, 2):
        conn.execute(
            "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,"
            "model,prompt,negative_prompt,seed,master_path,is_current,created_at) "
            "VALUES(?,?,?,?,'initial','b','m','','',1,?,0,'')",
            (career.id, job.unique_id, owner[0], version, f"v{version:03d}-rejected.png"),
        )
    conn.execute(
        "INSERT INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at)"
        " SELECT id,'delete_version','waiting',1,2 FROM images"
    )
    assert jobs.send_to_review(conn, job.id, "driver failed")
    assert not jobs.send_to_review(conn, job.id, "duplicate")
    assert [
        tuple(r) for r in conn.execute("SELECT image_id,eligible_at FROM portrait_cleanup")
    ] == [(1, 1)]
