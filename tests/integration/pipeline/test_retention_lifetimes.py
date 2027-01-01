"""A shared FM UID never grants access to another career's or occupant's selections."""

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest
from factories import player, snapshot
from fakes import FakeRenderer, FakeTagger
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.datasource.kits import load_kits
from kitshot.persistence.jobs import load_career
from kitshot.persistence.settings import load_settings
from kitshot.pipeline import manual
from kitshot.pipeline.manual_common import ManualError
from kitshot.pipeline.publish import publish_active
from kitshot.pipeline.retention_cleanup import run_due_batch
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker
from kitshot.web.queries.players import player_detail

UID = 743


def sync_person(conn, settings, career_name, person):
    snap = snapshot([person], career=career_name, file_name=f"{career_name}.fm")
    report = run_sync(conn, snap, settings, save_file=snap.meta.file_name)
    return load_career(conn, report.career.key)


def draw(conn, settings, career, count):
    worker = Worker(
        conn,
        settings,
        load_kits(),
        career,
        renderer_factory=lambda _: FakeRenderer(),
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
    )
    ids = []
    for _ in range(count):
        jobs = [job for job in worker.runnable(JobFilter()) if job.unique_id == UID]
        if not jobs:
            manual.new_picture(conn, career.id, UID, settings)
            jobs = [job for job in worker.runnable(JobFilter()) if job.unique_id == UID]
        (job,) = jobs
        result = worker.run_job(job, publish=False)
        assert result.status == "done"
        ids.append(result.image_id)
    return ids


def history(conn, settings, career):
    return player_detail(conn, career.id, UID, settings.paths.data_dir)["images"]


def actions(conn):
    return dict(conn.execute("SELECT image_id,action FROM portrait_cleanup"))


def clean(conn, settings):
    publish_active(conn, settings)
    deadline = conn.execute("SELECT MAX(scheduled_at) FROM portrait_cleanup").fetchone()[0]
    for _ in range(len(actions(conn))):
        run_due_batch(
            conn,
            settings.paths.data_dir,
            fm_user_dir=settings.paths.fm_user_dir,
            clock=lambda: deadline,
        )
    assert not actions(conn)


def archive_bytes(settings, career, image):
    relative = Path(image["archive_path"])
    assert image["storage_state"] == "archived"
    assert relative.parent == Path("archives", career.key, str(image["retention_owner"]))
    path = settings.paths.data_dir / relative
    with Image.open(path) as webp:
        webp.load()
        assert webp.format == "WEBP"
    return path.read_bytes()


def test_same_uid_in_two_careers_has_independent_sequences_albums_and_cleanup(conn, config_file):
    settings = load_settings(conn, defaults_path=config_file)
    senior = player(UID)
    a = sync_person(conn, settings, "first", senior)
    a1, a2, a3 = draw(conn, settings, a, 3)
    b = sync_person(conn, settings, "second", replace(senior, team_slot=None))
    b1, b2, b3 = draw(conn, settings, b, 3)
    assert a.id != b.id
    assert actions(conn) == {a1: "archive_version", b1: "delete_version"}
    owners = {}
    for career in (a, b):
        rows = history(conn, settings, career)
        assert [(i["version"], i["apply_seq"]) for i in rows] == [(3, 3), (2, 2), (1, 1)]
        (owners[career.id],) = {i["retention_owner"] for i in rows}
    assert owners[a.id] != owners[b.id]
    clean(conn, settings)
    first_album = history(conn, settings, a)
    assert [i["id"] for i in first_album] == [a3, a2, a1]
    original_archive = archive_bytes(settings, a, first_album[-1])
    assert [i["id"] for i in history(conn, settings, b)] == [b3, b2]

    sync_person(conn, settings, "second", senior)
    (b4,) = draw(conn, settings, b, 1)
    assert actions(conn) == {b2: "archive_version"}
    clean(conn, settings)
    second_album = history(conn, settings, b)
    assert [i["id"] for i in second_album] == [b4, b3, b2]
    archive_bytes(settings, b, second_album[-1])
    assert archive_bytes(settings, a, history(conn, settings, a)[-1]) == original_archive
    assert dict(conn.execute("SELECT id,last_apply_seq FROM portrait_retention_owners")) == {
        owners[a.id]: 3,
        owners[b.id]: 4,
    }


def test_recycled_uid_finishes_old_album_and_starts_separate_standard_history(conn, config_file):
    settings = load_settings(conn, defaults_path=config_file)
    first = player(UID)
    career = sync_person(conn, settings, "first", first)
    old_ids = draw(conn, settings, career, 3)
    old_owner = history(conn, settings, career)[0]["retention_owner"]
    assert actions(conn) == {old_ids[0]: "archive_version"}
    replacement = replace(first, name="Second occupant", birth_date=date(2008, 3, 1), team_slot=1)
    assert sync_person(conn, settings, "first", replacement).id == career.id
    assert history(conn, settings, career) == []
    with pytest.raises(ManualError) as refused:
        manual.restore_picture(conn, career.id, career.key, UID, old_ids[-1], settings)
    assert refused.value.code == "no_image"
    new_ids = draw(conn, settings, career, 3)
    new_owner = history(conn, settings, career)[0]["retention_owner"]
    assert [
        tuple(r)
        for r in conn.execute(
            "SELECT id,current_identity,is_archive_tier FROM portrait_retention_owners ORDER BY id"
        )
    ] == [(old_owner, 0, 1), (new_owner, 1, 0)]
    # Closing the lifetime releases its former previous selection but preserves its last rollback.
    assert actions(conn) == {
        old_ids[0]: "archive_version",
        old_ids[1]: "archive_version",
        new_ids[0]: "delete_version",
    }
    clean(conn, settings)
    assert [i["id"] for i in history(conn, settings, career)] == [new_ids[2], new_ids[1]]
    old = conn.execute(
        "SELECT * FROM images WHERE retention_owner=? ORDER BY version", (old_owner,)
    ).fetchall()
    assert [r["id"] for r in old] == old_ids
    for image in old[:2]:
        archive_bytes(settings, career, image)
    assert old[-1]["storage_state"] == "full" and not old[-1]["is_current"]
