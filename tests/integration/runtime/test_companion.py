"""Exercise the CPU companion with independent SQLite owners and real RGB slot files."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager, nullcontext
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from threading import Event, Lock, get_ident
from unittest.mock import Mock

import pytest
from factories import MANUAL, MY_CLUB, NEWGEN, RIVAL, media_person, player, snapshot, staff_member
from fakes import FakeRenderer, FakeTagger, FakeZImageRenderer, figure
from PIL import Image

from kitshot.core.job_records import JobFilter
from kitshot.core.manager_studio import StudioSettings
from kitshot.core.planner import TIER_A
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, encode_journal, jobs, masks, publication
from kitshot.persistence.settings import load_paths, set_overrides
from kitshot.persistence.sheet_store import load_man_sheet, load_sheet
from kitshot.pipeline import draw_files, pack_files, publish
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.manager_portrait import draw_drafts
from kitshot.pipeline.manual import new_picture, pick_candidate, restore_picture
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import PRE_ENCODE_JOBS, Worker
from kitshot.runtime import companion, companion_postprocess
from kitshot.runtime.companion import Companion, claim_key, write_slot
from kitshot.runtime.companion_process import companion_client
from kitshot.runtime.companion_rpc import RemoteCompanion, Requests
from kitshot.runtime.companion_server import _report_state
from kitshot.runtime.locks import worker_lock
from kitshot.runtime.worker_process import WorkerProxy
from kitshot.runtime.worker_service import WorkerService
from kitshot.setup.hardware import Hardware


class Files:
    """GPU-side adapter for exercising the mmap protocol against the real engine."""

    def __init__(self, cpu, job):
        self.cpu = cpu
        self.claim = claim_key(job)

    def transfer(self, kind, image):
        name = self.cpu.slot(self.claim, kind, *image.size)
        write_slot(self.cpu.data_dir, name, image)
        return name

    def candidate(self, path, image, aspect):
        name = self.transfer("candidate", image)
        return self.cpu.candidate(self.claim, name, path, aspect)

    def master(self, record, image):
        slot = self.transfer("master", image) if image is not None else None
        self.cpu.master(self.claim, slot, draw_files.MasterRecord.from_wire(record.to_wire()))


@pytest.fixture
def world(config_file):
    paths = load_paths(config_file)
    paths.fm_user_dir.mkdir()
    with closing(db.connect(paths.db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                **MANUAL,
                "groups.a.candidates": 1,
                "groups.a.detail_size": "off",
                "picture.background": "studio",
            },
            config_file,
        )
        people = [player(NEWGEN + n) for n in (1, 2, 3)]
        run_sync(conn, snapshot(people), settings, save_file="career.fm")
        career = jobs.load_career(conn)
        assert career
        renderer = FakeRenderer()
        worker = Worker(
            conn,
            settings,
            load_kits(),
            career,
            renderer_factory=lambda _: renderer,
            tagger_factory=FakeTagger,
            log=lambda *_: None,
        )
        yield worker, config_file, renderer


@pytest.fixture
def cutout_world(world):
    worker, config, _ = world
    worker.settings = set_overrides(worker.conn, {"picture.background": "cutout"}, config)
    return world


def claim(cpu, worker):
    job = worker.runnable(JobFilter(), limit=1)[0]
    claimed = cpu.try_claim(worker.career, job)
    assert claimed is not None
    return claimed


def draw(cpu, worker, *, publish=True):
    job = claim(cpu, worker)
    worker.draw_claimed(job, [], Files(cpu, job), publish=publish)
    return job


def draw_and_wait(cpu, worker):
    released = cpu.state()["released"]
    job = draw(cpu, worker)
    cpu.ticket_released(released).result(timeout=5)
    return job


@pytest.mark.parametrize("background", ["studio", "cutout"])
def test_continuous_draws_batch_pngs_and_config_writes(world, monkeypatch, background):
    worker, config, _ = world
    worker.settings = set_overrides(worker.conn, {"picture.background": background}, config)
    people = [player(NEWGEN + n) for n in range(1, 13)]
    run_sync(worker.conn, snapshot(people), worker.settings, save_file="career.fm")

    def alpha(image):
        result = Image.new("L", image.size)
        result.putpixel((1, 1), 255)
        return result

    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    publisher = Mock(wraps=companion_postprocess.publish_pack)
    monkeypatch.setattr(companion_postprocess, "publish_pack", publisher)
    write = Mock(wraps=pack_files._write_atomic)
    monkeypatch.setattr(pack_files, "_write_atomic", write)
    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        for count in range(1, 13):
            draw_and_wait(cpu, worker)
            # Publish the first portrait, then the next ten as one batch.
            assert publisher.call_count == (1 if count <= 10 else 2)
        assert cpu.poll()["pack_due"]
        cpu.drain()
        assert not cpu.poll()["pack_due"]
        assert publisher.call_count == 3
    folder = pack_files.pack_dir(worker.settings.paths.fm_user_dir, worker.career.key)
    assert sum(call.args[0] == folder / "config.xml" for call in write.call_args_list) == 3
    xml = (folder / "config.xml").read_text()
    for person in people:
        assert (folder / f"{person.unique_id}.png").is_file()
        assert f'from="{person.unique_id}"' in xml
    assert worker.conn.execute(
        "SELECT count(*) FROM images WHERE published_background=?", (background,)
    ).fetchone()[0] == len(people)


def test_elapsed_cadence_publishes_the_whole_deferred_batch(world, monkeypatch):
    worker, config, _ = world
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    with closing(
        Companion(worker.settings.paths.db_path, config, publish_cadence_seconds=8)
    ) as cpu:
        draw_and_wait(cpu, worker)
        assert [report["written"] for report in cpu.poll()["published"]] == [1]
        clock.monotonic.return_value += 7
        draw_and_wait(cpu, worker)
        assert not cpu.poll()["published"]
        clock.monotonic.return_value += 1
        draw_and_wait(cpu, worker)
        assert [report["written"] for report in cpu.poll()["published"]] == [2]
        assert not publication.worker_due(worker.conn)


@pytest.mark.parametrize("trigger", ["queue_empty", "pause", "fm_running", "quit", "vram_wait"])
def test_service_flushes_deferred_draws_on_queue_and_control_transitions(world, trigger):
    worker, config, renderer = world
    fm_running = Mock(return_value=False)
    card_check = None
    if trigger == "vram_wait":
        worker.settings = set_overrides(worker.conn, {"style.model": "zimage_turbo"}, config)
        renderer = FakeZImageRenderer()
        card_check = Mock(
            return_value=Hardware(
                "Synthetic GPU",
                12 * 2**30,
                capability="8.9",
                device=2,
                native_bf16=True,
                free_bytes=8 * 2**30,
            )
        )
    with companion_client(worker.settings.paths.db_path, config) as cpu:
        service = WorkerService(
            worker.settings.paths.db_path,
            defaults_path=config,
            conn=worker.conn,
            renderer_factory=lambda _: renderer,
            tagger_factory=FakeTagger,
            clock=lambda: 100,
            fm_check=fm_running,
            card_check=card_check,
            companion=cpu,
        )
        count = 3 if trigger == "queue_empty" else 2
        for _ in range(count):
            assert service.step() == 0
            cpu.ticket_released().result(timeout=5)
        assert publication.worker_due(worker.conn)
        assert (
            worker.conn.execute(
                "SELECT count(*) FROM images WHERE published_path IS NOT NULL"
            ).fetchone()[0]
            == 1
        )

        if trigger == "quit":
            service.stop_now(lambda _: pytest.fail("between jobs"))
        else:
            if trigger == "pause":
                service.pause()
            if trigger == "fm_running":
                fm_running.return_value = True
            if trigger == "vram_wait":
                assert card_check is not None
                card_check.return_value = replace(card_check.return_value, free_bytes=5 * 2**30)
            service.step()
            if trigger == "vram_wait":
                assert service.status().zimage["mode"] == "waiting"
                assert (
                    worker.conn.execute(
                        "SELECT count(*) FROM jobs WHERE status='queued'"
                    ).fetchone()[0]
                    == 1
                )
            if cpu.poll()["pending"]:
                cpu.ticket_released().result(timeout=5)
            assert not publication.worker_due(worker.conn)
    assert not publication.worker_due(worker.conn)
    assert (
        worker.conn.execute(
            "SELECT count(*) FROM images WHERE published_path IS NOT NULL"
        ).fetchone()[0]
        == count
    )


@pytest.mark.parametrize("admission", ["runnable", "claim_settings_error", "claim_submit_error"])
def test_career_switch_flushes_the_previous_deferred_pack(world, admission, monkeypatch):
    worker, config, _ = world
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    log = Mock()
    with closing(Companion(worker.settings.paths.db_path, config, log=log)) as cpu:
        draw_and_wait(cpu, worker)
        deferred = draw_and_wait(cpu, worker)
        before = cpu.poll()
        assert before["pack_due"] and len(before["published"]) == 1
        new = run_sync(
            worker.conn,
            snapshot([player(NEWGEN + 10)], career="new"),
            worker.settings,
            save_file="new.fm",
            save_mtime=100,
        ).career
        if admission == "runnable":
            assert cpu.runnable(new.id, JobFilter(), 1)
        else:
            selected = jobs.queued_jobs(worker.conn, new.id, JobFilter(), limit=1)[0]
            inputs = draw_files.SheetInputs.for_job(selected, worker.settings)
            original_generation = publication.worker_generation(worker.conn, worker.career.id)
            with monkeypatch.context() as fault:
                target = (
                    (cpu, "_settings")
                    if admission == "claim_settings_error"
                    else (cpu._post, "submit")
                )
                fault.setattr(*target, Mock(side_effect=OSError("disk busy")))
                claimed = cpu.try_claim(new, selected, inputs)
            assert claimed is not None
            cpu.require_running(claimed)
            before = cpu.poll()
            assert before["pending"] == 1 and not before["errors"]
            assert before["active_error"] == before["error"] == "Publishing failed: disk busy"
            log.assert_called_once_with("Publishing failed: disk busy", "error")
            assert original_generation is not None
            assert (
                publication.worker_generation(worker.conn, worker.career.id) == original_generation
            )
            assert not cpu.retry_publish()
            clock.monotonic.return_value += companion.FM_POLL_SECONDS
            assert cpu.retry_publish()
        cpu.ticket_released(before["released"]).result(timeout=5)
        state = cpu.poll()
        assert state["active_error"] is None
        (report,) = state["published"]
        assert not report["active"] and report["mapped"] == 0 and report["written"] == 1
        assert publication.worker_generation(worker.conn, worker.career.id) is None
        folder = pack_files.pack_dir(worker.settings.paths.fm_user_dir, worker.career.key)
        assert (folder / f"{deferred.unique_id}.png").is_file()
        assert "graphics/pictures/person" not in (folder / "config.xml").read_text()
        if admission != "runnable":
            cpu.require_running(claimed)
            cpu.abort(claim_key(claimed))


def test_external_publish_resets_the_deferred_draw_count(world):
    worker, config, _ = world
    with closing(Companion(worker.settings.paths.db_path, config, publish_batch_size=2)) as cpu:
        draw_and_wait(cpu, worker)
        draw_and_wait(cpu, worker)
        assert cpu.poll()["pack_due"]
        assert worker.publish().written == 1
        assert not cpu.state()["pack_due"]
        draw_and_wait(cpu, worker)
        state = cpu.poll()
        assert state["pack_due"] and not state["published"]
        cpu.drain()
        assert not cpu.state()["pack_due"]
        assert [report["written"] for report in cpu.poll()["published"]] == [1]


def test_new_generation_during_batch_publication_still_flushes_at_drain(world, monkeypatch):
    worker, config, _ = world
    people = [player(NEWGEN + n) for n in range(1, 5)]
    run_sync(worker.conn, snapshot(people), worker.settings, save_file="career.fm")
    staged, resume = Event(), Event()
    stage_pictures = publish.stage_pictures

    def hold_after_staging(*args, **kwargs):
        result = stage_pictures(*args, **kwargs)
        staged.set()
        assert resume.wait(5)
        return result

    with closing(Companion(worker.settings.paths.db_path, config, publish_batch_size=2)) as cpu:
        draw_and_wait(cpu, worker)
        draw_and_wait(cpu, worker)
        assert [report["written"] for report in cpu.poll()["published"]] == [1]
        monkeypatch.setattr(publish, "stage_pictures", hold_after_staging)
        before = cpu.state()["released"]
        draw(cpu, worker)
        try:
            assert staged.wait(5)
            draw(cpu, worker)
            cpu.ticket_released(before).result(timeout=5)
        finally:
            resume.set()
        cpu.drain()
        assert len(cpu.poll()["published"]) == 2
        assert not publication.worker_due(worker.conn)
        assert worker.conn.execute(
            "SELECT count(*) FROM images WHERE published_path IS NOT NULL"
        ).fetchone()[0] == len(people)


@pytest.mark.parametrize("warm", [False, True], ids=["cold", "cadence_elapsed"])
def test_second_draw_committed_during_publish_waits_for_drain(world, monkeypatch, warm):
    worker, config, _ = world
    staged, resume = Event(), Event()
    stage_pictures = publish.stage_pictures

    def hold_first_stage(*args, **kwargs):
        result = stage_pictures(*args, **kwargs)
        staged.set()
        assert resume.wait(10)
        return result

    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    publisher = Mock(wraps=companion_postprocess.publish_pack)
    monkeypatch.setattr(companion_postprocess, "publish_pack", publisher)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        if warm:
            draw_and_wait(cpu, worker)
            publisher.reset_mock()
            clock.monotonic.return_value += companion.PUBLISH_CADENCE_SECONDS
        monkeypatch.setattr(publish, "stage_pictures", hold_first_stage)
        draw(cpu, worker)
        try:
            assert staged.wait(5)
            draw(cpu, worker)
            cpu.master_ready().result(timeout=5)
            assert publication.worker_generation(worker.conn, worker.career.id) == 2
            assert cpu.state()["pending"] == 2
        finally:
            resume.set()
        cpu._post.join()
        publisher.assert_called_once()
        state = cpu.poll()
        assert state["completed"] == (3 if warm else 2)
        assert state["pending"] == 0 and state["pack_due"]
        assert cpu._deferred_draw_counts[worker.career.id] == 1
        cpu.drain()
        assert publisher.call_count == 2
        assert not publication.worker_due(worker.conn)
        assert not cpu.state()["pack_due"]


def test_explicit_publish_deferral_remains_under_the_callers_control(world):
    worker, config, _ = world
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        draw_and_wait(cpu, worker)
        assert [report["written"] for report in cpu.poll()["published"]] == [1]
        selected = worker.runnable(JobFilter())[0]
        claimed = cpu.try_claim(worker.career, selected, defer_publish=True)
        assert claimed is not None
        worker.draw_claimed(claimed, [], Files(cpu, claimed))
        cpu.drain()
        assert not cpu.poll()["published"]
    assert publication.worker_due(worker.conn)


def test_deferred_cutout_flushes_after_external_publish_of_its_studio_master(cutout_world):
    worker, config, _ = cutout_world
    masking, resume = Event(), Event()

    def alpha(image):
        masking.set()
        assert resume.wait(5)
        result = Image.new("L", image.size)
        result.putpixel((1, 1), 255)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        resume.set()
        draw_and_wait(cpu, worker)
        masking.clear()
        resume.clear()
        second = draw(cpu, worker)
        try:
            assert masking.wait(5)
            assert worker.publish().written == 1
            assert not cpu.state()["pack_due"]
        finally:
            resume.set()
        cpu.drain()
        assert not publication.worker_due(worker.conn)
        assert (
            worker.conn.execute(
                "SELECT published_background FROM images WHERE unique_id=?", (second.unique_id,)
            ).fetchone()[0]
            == "cutout"
        )


def test_replacement_cleans_reference_left_by_an_interrupted_gpu(world):
    from kitshot.persistence.image_store import master_dir, worker_temp_path

    worker, config, _ = world
    path = worker.settings.paths.db_path
    with closing(Companion(path, config)) as cpu:
        job = claim(cpu, worker)
        folder = master_dir(worker.data_dir, worker.career.key, job.unique_id)
        folder.mkdir(parents=True)
        reference = folder / "v001-reference.webp"
        partial = worker_temp_path(reference)
        with encode_journal.generated_output(worker.data_dir):
            encode_journal.register(reference, partial)
            partial.write_bytes(b"incomplete")
        cpu.fence()
    with closing(Companion(path, config)):
        assert not partial.exists()


@pytest.mark.parametrize("reject", [False, True])
def test_master_encoding_overlaps_next_render_and_commits_as_a_unit(world, monkeypatch, reject):
    from kitshot.render.picture import crop_to_aspect

    worker, config, renderer = world
    save = draw_files.save_master
    entered, resume = Event(), Event()
    png_calls = 0
    render = renderer.render
    expected_pixels = {}

    def marked_render(prompt, seed, reference=None, *, size):
        original = render(prompt, seed, reference, size=size)
        original.putpixel((7, 9), (seed & 255, (seed >> 8) & 255, (seed >> 16) & 255))
        expected_pixels[seed] = crop_to_aspect(original).convert("RGB").tobytes()
        return original

    monkeypatch.setattr(renderer, "render", marked_render)

    def block_first(data_dir, record, image):
        nonlocal png_calls
        png_calls += 1
        if png_calls == 1:
            entered.set()
            assert resume.wait(10)
        save(data_dir, record, image)

    monkeypatch.setattr(draw_files, "save_master", block_first)
    if reject:
        worker._tagger = FakeTagger(default="two")
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        monkeypatch.setattr(cpu._post, "cutout_idle", lambda: True)
        a = draw(cpu, worker, publish=False)
        try:
            assert entered.wait(5)
            assert not cpu.state()["retire_ready"]
            assert cpu.skip(a) is None  # handed off, even while the job row is running
            assert not worker.conn.execute("SELECT * FROM images").fetchall()
            assert not worker.conn.execute("SELECT * FROM image_masks").fetchall()
            with db.transaction(worker.conn):
                assert (
                    worker.conn.execute("SELECT status FROM jobs WHERE id=?", (a.id,)).fetchone()[0]
                    == "running"
                )
            b = claim(cpu, worker)
            assert cpu.try_claim(worker.career, worker.runnable(JobFilter())[0]) is None
            # The second renderer reaches its master handoff before A's PNG is released.
            b_ready = Event()
            files = Files(cpu, b)
            submit = files.master

            def b_master(record, image):
                b_ready.set()
                submit(record, image)

            files.master = b_master
            with ThreadPoolExecutor(1) as gpu:
                rendering = gpu.submit(worker.draw_claimed, b, [], files, publish=False)
                try:
                    assert b_ready.wait(5)
                    assert not cpu.state()["retire_ready"]
                    assert len(renderer.calls) >= 2
                finally:
                    resume.set()
                rendering.result()
        finally:
            resume.set()
        cpu.drain()
        status = cpu.poll()
        assert (status["done"], status["failed"]) == ((0, 2) if reject else (2, 0))
        assert status["completed"] == status["done"]
        assert status["pending"] == 0 and len(status["outcomes"]) == 2
        assert not status["retire_ready"]
        next_poll = cpu.poll()
        assert next_poll["retire_ready"] and not next_poll["outcomes"]
        for row in worker.conn.execute(
            "SELECT master_path, is_current, seed, check_result FROM images"
        ):
            assert bool(row[1]) != reject
            assert row[0].endswith("-rejected.png") == reject
            assert (worker.data_dir / row[0]).is_file()
            candidates = json.loads(row[3])["candidates"]
            # Width is one. The passing first candidate or earliest tied rejection wins.
            assert row[2] == candidates[0]["seed"]
            with Image.open(worker.data_dir / row[0]) as master:
                assert master.convert("RGB").tobytes() == expected_pixels[candidates[0]["seed"]]
        assert not worker.conn.execute("SELECT * FROM worker_pack_due").fetchall()
        assert not list((cpu.data_dir / "worker-slots").iterdir())


@pytest.mark.parametrize("change", ["cancel", "custom", "transfer", "I/O error"])
def test_finalization_revalidates_the_claim_and_keeps_failed_paths_unreferenced(
    world, monkeypatch, change
):
    worker, config, _ = world
    save = draw_files.save_master
    encoded, resume = Event(), Event()

    def after_encode(*args):
        if change != "I/O error":
            save(*args)
        encoded.set()
        assert resume.wait(10)
        if change == "I/O error":
            raise OSError("disk full")

    monkeypatch.setattr(draw_files, "save_master", after_encode)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        job = draw(cpu, worker, publish=False)
        try:
            assert encoded.wait(5)
            if change == "cancel":
                worker.conn.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (job.id,))
            elif change == "custom":
                raw = BytesIO()
                figure().save(raw, format="PNG")
                set_portrait(
                    worker.conn,
                    worker.settings,
                    worker.career.id,
                    job.unique_id,
                    normalize_picture(raw.getvalue()),
                )
            elif change == "transfer":
                people = [player(NEWGEN + n) for n in (1, 2, 3)]
                run_sync(
                    worker.conn,
                    snapshot(
                        [
                            replace(p, club_id=RIVAL, ca=199, pa=199)
                            if p.unique_id == job.unique_id
                            else p
                            for p in people
                        ]
                    ),
                    worker.settings,
                    save_file="career.fm",
                )
        finally:
            resume.set()
        cpu.drain()
        status = cpu.poll()
        images = worker.conn.execute("SELECT * FROM images").fetchall()
        if change == "transfer":
            assert status["done"] == 1 and len(images) == 1
            assert worker.conn.execute(
                "SELECT id FROM jobs WHERE unique_id=? AND kind='kit' AND status='queued'",
                (job.unique_id,),
            ).fetchone()
        else:
            assert not images and status["done"] == 0
        if change == "I/O error":
            assert "disk full" in status["errors"][0]["error"]
            assert (
                worker.conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0]
                == "queued"
            )
        else:
            assert not status["errors"]


def test_cutout_is_serial_with_two_tickets_and_survives_interrupted_gpu(cutout_world):
    worker, config, _ = cutout_world
    entered, resume = Event(), Event()

    def block_mask(image):
        entered.set()
        assert resume.wait(10)
        alpha = Image.new("L", image.size, 0)
        alpha.putpixel((1, 1), 128)
        return alpha

    proc = MaskProcessor(lambda _: block_mask, lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        a = draw(cpu, worker)
        try:
            assert entered.wait(5)
            before = worker.conn.execute(
                "SELECT revision FROM image_masks WHERE status='running'"
            ).fetchone()[0]
            b = claim(cpu, worker)
            # B rendered a candidate and died after reserving its next slot.
            files = Files(cpu, b)
            path = f"masters/{worker.career.key}/{b.unique_id}/v001-candidates/a0c0-10.webp"
            assert files.candidate(path, figure(), "3:4").result().relative_path == path
            incomplete = files.transfer("candidate", figure())
            full = cpu.poll()
            assert full["pending"] == 2
            release = cpu.ticket_released(full["released"])
            assert not release.done()
            assert not cpu.try_claim(worker.career, worker.runnable(JobFilter())[0])
            assert cpu.skip(a) is None
            cpu.fence()
            assert release.done()
            # A release between the GPU's poll and its wait request must also wake it.
            assert cpu.ticket_released(full["released"]).done()
            assert not (cpu.data_dir / incomplete).exists()
            state = cpu.poll()
            assert state["pending"] == 1 and state["stage"] == "cutout"
            assert (
                worker.conn.execute(
                    "SELECT revision FROM image_masks WHERE status='running'"
                ).fetchone()[0]
                == before
            )
            b_next = claim(cpu, worker)
            assert (
                b_next.id == b.id
                and b_next.traits_version == b.traits_version
                and b_next.revision != b.revision
            )
            assert cpu.skip(b) is None
            worker.draw_claimed(b_next, [], Files(cpu, b_next))
            cpu.fence()
            assert not cpu.try_claim(worker.career, worker.runnable(JobFilter())[0])
            assert not cpu.admit_mask(worker.career.id)
        finally:
            resume.set()
        cpu.drain()
        status = cpu.poll()
        assert status["done"] == 2 and not status["errors"] and status["pending"] == 0
        assert masks.batch_status(worker.conn, 1, masks.MODEL, worker.data_dir).done == 2
        assert {r[0] for r in worker.conn.execute("SELECT published_background FROM images")} == {
            "cutout"
        }


def test_publication_crash_and_newer_generation_are_retried(world, monkeypatch):
    worker, config, _ = world
    path = worker.settings.paths.db_path
    with closing(Companion(path, config)) as cpu:

        def crash(*_):
            raise OSError("interrupted before ack")

        with monkeypatch.context() as m:
            m.setattr(publication, "clear_worker_due", crash)
            draw(cpu, worker)
            cpu.drain()
        state = cpu.poll()
        assert state["done"] == 1 and not state["errors"] and "before ack" in state["error"]
        assert state["completed"] == 0
        assert publication.worker_generation(worker.conn, 1) == 1
        assert not cpu.retry_publish()  # backoff releases the ticket
        dest = worker.conn.execute("SELECT published_path FROM images").fetchone()[0]
        with Image.open(dest) as image:
            assert image.mode == "RGB"

    with closing(Companion(path, config)) as recovered:
        assert recovered.state()["pack_due"]  # surviving intent from the previous session
        stage = publish.stage_pictures

        def changed_while_staging(*args, **kwargs):
            staged = stage(*args, **kwargs)
            with db.transaction(worker.conn):
                publication.mark_worker_due(worker.conn, 1)
            return staged

        with monkeypatch.context() as m:
            m.setattr(publish, "stage_pictures", changed_while_staging)
            assert recovered.retry_publish()
            recovered.drain()
        assert publication.worker_generation(worker.conn, 1) == 2
        assert recovered.state()["pack_due"]  # only the older generation was covered
        assert recovered.retry_publish()
        recovered.drain()
        assert publication.worker_generation(worker.conn, 1) is None
        assert not recovered.state()["pack_due"]
        assert len(recovered.poll()["published"]) == 2 and not recovered.retry_publish()
        assert recovered.state()["completed"] == 2


def test_pack_conflicts_back_off_without_a_worker_error(world, monkeypatch):
    worker, config, _ = world
    career_id = worker.career.id
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    log = Mock()
    write_config = publish.write_config

    def edit_pin_during_write(*args, **kwargs):
        changed = write_config(*args, **kwargs)
        with db.transaction(worker.conn):
            worker.conn.execute(
                "UPDATE players SET pin = CASE pin WHEN 'a' THEN 'b' ELSE 'a' END"
                " WHERE career_id=?",
                (career_id,),
            )
        return changed

    with closing(Companion(worker.settings.paths.db_path, config, log=log)) as cpu:
        with db.transaction(worker.conn):
            publication.mark_pending(worker.conn)
        with monkeypatch.context() as conflict:
            conflict.setattr(publish, "_MAX_ATTEMPTS", 3)
            writer = Mock(side_effect=edit_pin_during_write)
            conflict.setattr(publish, "write_config", writer)
            draw(cpu, worker)
            cpu.drain()
        assert writer.call_count == 3
        state = cpu.poll()
        assert state["pack_due"] and state["pending"] == 0 and not state["published"]
        assert state["error"] is None and state["active_error"] is None and not state["errors"]
        log.assert_not_called()
        assert publication.worker_generation(worker.conn, career_id) == 1
        assert publication.pending(worker.conn)
        assert not cpu.retry_publish()
        clock.monotonic.return_value += companion.FM_POLL_SECONDS
        assert cpu.retry_publish()
        cpu.drain()
        assert len(cpu.poll()["published"]) == 1
        assert not publication.worker_due(worker.conn)


def test_publish_completion_resets_backoff_while_next_draw_holds_a_ticket(world, monkeypatch):
    worker, config, _ = world
    path = worker.settings.paths.db_path
    proxy = WorkerProxy([], db_path=path)
    proxy._companion_failure()
    publishing, resume = Event(), Event()
    publish = companion_postprocess.publish_pack

    def hold_publish(*args, **kwargs):
        publishing.set()
        assert resume.wait(10)
        return publish(*args, **kwargs)

    monkeypatch.setattr(companion_postprocess, "publish_pack", hold_publish)
    with closing(Companion(path, config)) as cpu:
        draw(cpu, worker)
        try:
            assert publishing.wait(5)
            second = claim(cpu, worker)
            before = cpu.poll()
            assert (before["done"], before["pending"], before["completed"]) == (1, 2, 0)
            proxy._accept_poll(before)
            assert proxy.status().cpu_pack_due
            assert proxy._cpu_failures == 1
        finally:
            resume.set()
        cpu.ticket_released(before["released"]).result(timeout=5)
        after = cpu.state()
        assert (after["done"], after["pending"], after["completed"]) == (1, 1, 1)
        proxy._observe(after)
        assert not proxy.status().cpu_pack_due
        assert proxy._cpu_failures == 0
        cpu.abort(claim_key(second))
        assert cpu.poll()["completed"] == 1


@pytest.mark.parametrize("publisher", ["companion", "worker", "active"])
def test_new_portrait_waits_for_publication_backoff(world, monkeypatch, publisher):
    worker, config, _ = world
    career = worker.career.id
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    companion_publish = Mock(
        wraps=companion_postprocess.publish_pack, side_effect=OSError("pack locked")
    )
    monkeypatch.setattr(companion_postprocess, "publish_pack", companion_publish)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        monkeypatch.setattr(cpu._post, "cutout_idle", lambda: True)
        draw(cpu, worker)
        cpu.drain()
        companion_publish.assert_called_once()
        assert publication.worker_generation(worker.conn, career) == 1
        companion_publish.side_effect = None
        draw(cpu, worker)
        cpu.drain()
        companion_publish.assert_called_once()
        assert publication.worker_generation(worker.conn, career) == 2
        assert "pack locked" in cpu.state()["active_error"]
        assert cpu.state()["pending"] == 0 and cpu.state()["pack_due"]

        assert not cpu.poll()["retire_ready"]
        assert not cpu.poll()["retire_ready"]  # retries and durable pack intent survive
        if publisher == "companion":
            clock.monotonic.return_value += companion.FM_POLL_SECONDS
            assert cpu.retry_publish()
            cpu.drain()
            assert companion_publish.call_count == 2 and cpu.poll()["published"][0]["written"] == 2
        else:
            report = (
                worker.publish()
                if publisher == "worker"
                else publish.publish_active(worker.conn, worker.settings)
            )
            assert report is not None and report.written == 2
            assert not cpu.state()["pack_due"]
            state = cpu.poll()
            assert not state["pack_due"] and state["active_error"] is None
            assert not state["published"]
            clock.monotonic.return_value += companion.FM_POLL_SECONDS
            assert not cpu.retry_publish()
            companion_publish.assert_called_once()
        assert publication.worker_generation(worker.conn, career) is None
        assert cpu.state()["active_error"] is None
        assert "pack locked" in cpu.state()["error"]
        assert not cpu.state()["pack_due"]
        assert cpu.poll()["retire_ready"]


def test_cpu_status_timer_unloads_idle_masker_on_the_inference_thread(cutout_world, monkeypatch):
    worker, config, _ = cutout_world
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion_postprocess, "time", clock)
    inference_threads = []
    unload_threads = []

    def alpha(image):
        inference_threads.append(get_ident())
        result = Image.new("L", image.size)
        result.putpixel((1, 1), 255)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    unload = proc.unload

    def record_unload():
        unload_threads.append(get_ident())
        unload()

    monkeypatch.setattr(proc, "unload", record_unload)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:

        def tick():
            # Run one tick of the CPU child's independent timer, then wait for serial work.
            stop = Event()
            _report_state(cpu, Mock(send=lambda _: stop.set()), "session", stop)
            cpu._post._executor.submit(lambda: None).result(timeout=5)

        for _ in range(2):
            draw(cpu, worker, publish=False)
            cpu.drain()
            clock.monotonic.return_value += companion_postprocess.IDLE_UNLOAD_SECONDS - 1
            tick()
            assert proc.loaded and not unload_threads
            assert not cpu.poll()["retire_ready"]

        clock.monotonic.return_value += 1
        tick()
        tick()
        assert not proc.loaded
        assert cpu.poll()["retire_ready"]
        assert len(unload_threads) == 1 and inference_threads == unload_threads * 2


def test_delayed_cpu_state_cannot_overwrite_newer_poll(world):
    worker, config, _ = world
    path = worker.settings.paths.db_path
    proxy = WorkerProxy([], db_path=path)
    with closing(Companion(path, config)) as cpu:
        job = claim(cpu, worker)
        delayed = cpu.state()
        assert delayed["pending"] == 1
        cpu.abort(claim_key(job))
        current = cpu.poll()
        assert current["revision"] > delayed["revision"] and current["pending"] == 0
        proxy._accept_poll(current)
        proxy._observe(delayed)
        assert proxy.status().cpu_pending == 0


def test_scoped_publish_retry_waits_for_its_career_and_clears_its_error(world, monkeypatch):
    worker, config, _ = world
    first = worker.career.id
    second = run_sync(
        worker.conn, snapshot(career="new"), worker.settings, save_file="new.fm"
    ).career.id
    clock = Mock()
    clock.monotonic.return_value = 100
    monkeypatch.setattr(companion, "time", clock)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        with monkeypatch.context() as failing:
            failing.setattr(
                companion_postprocess, "publish_pack", Mock(side_effect=OSError("disk full"))
            )
            assert cpu.retry_publish(first)
            cpu.drain()
        error = cpu.state()["active_error"]
        assert error and "disk full" in error

        with db.transaction(worker.conn):
            publication.mark_worker_due(worker.conn, second)
        assert not cpu.retry_publish(first)
        assert cpu.retry_publish()
        cpu.drain()
        assert publication.worker_generation(worker.conn, second) is None
        assert publication.worker_generation(worker.conn, first) is not None
        assert cpu.state()["active_error"] == error

        clock.monotonic.return_value += companion.FM_POLL_SECONDS
        assert cpu.retry_publish(first)
        cpu.drain()
        assert publication.worker_generation(worker.conn, first) is None
        assert cpu.state()["active_error"] is None
        assert cpu.state()["error"] == error


def test_skip_interrupts_a_waiting_slot_and_all_admitted_candidates_settle(world, monkeypatch):
    worker, config, _ = world
    entrance = [Event(), Event()]
    release = [Event(), Event()]
    saved = draw_files.save_candidate

    def hold(data, path, image, aspect):
        index = int(path[-6])
        entrance[index].set()
        assert release[index].wait(10)
        if index == 0:
            raise OSError("candidate I/O failed")
        return saved(data, path, image, aspect)

    monkeypatch.setattr(draw_files, "save_candidate", hold)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        job = claim(cpu, worker)
        files = Files(cpu, job)
        folder = f"masters/{worker.career.key}/{job.unique_id}/v001-candidates"
        px = figure()
        futures = []
        try:
            for i in range(2):
                future = files.candidate(f"{folder}/a0c{i}-{i}.webp", px, "3:4")
                assert entrance[i].wait(2)
                futures.append(future)
            waiting = cpu.request_slot(claim_key(job), "candidate", *px.size)
            assert not waiting.done()
            assert cpu.skip(job) == "queued"
            with pytest.raises(jobs.JobGone):
                waiting.result(2)
            release[0].set()
            with pytest.raises(OSError, match="candidate I/O"):
                futures[0].result(2)
            with ThreadPoolExecutor(1) as io:
                settling = io.submit(cpu.fence)
                try:
                    assert not settling.done()
                finally:
                    release[1].set()
                settling.result()
        finally:
            for gate in release:
                gate.set()
        name = futures[1].result().relative_path
        assert encode_journal.candidate_staging_path(worker.data_dir, name).is_file()
        assert not (worker.data_dir / name).exists()
        assert not list((cpu.data_dir / "worker-slots").glob("**/*.rgb"))
        assert (
            worker.conn.execute("SELECT status FROM jobs WHERE id=?", (job.id,)).fetchone()[0]
            == "queued"
        )
        assert not worker.conn.execute("SELECT * FROM images").fetchall()


def test_skip_during_rgb_slot_wait_crosses_rpc_as_job_gone(world):
    worker, config, _ = world
    selected = worker.runnable(JobFilter())[0]
    inputs = draw_files.SheetInputs.for_job(selected, worker.settings)
    with companion_client(worker.settings.paths.db_path, config) as cpu:
        job = cpu.try_claim(worker.career, selected, inputs)
        assert job is not None
        args = {"claim": claim_key(job), "kind": "candidate", "width": 16, "height": 16}
        assert cpu.call("slot", **args) != cpu.call("slot", **args)
        waiting = cpu.requests.request("slot", **args)
        # FIFO dispatch of poll confirms the third slot request reached the allocator.
        assert cpu.poll()["pending"] == 1 and not waiting.done()
        assert cpu.skip(job) == "queued"
        with pytest.raises(jobs.JobGone, match="RGB transfer interrupted"):
            waiting.result(5)
        cpu.abort(job)


def test_tagger_offloads_only_when_the_companion_runs_out_of_rgb_slots(world, monkeypatch):
    worker, config, _ = world
    selected = worker.runnable(JobFilter())[0]
    inputs = draw_files.SheetInputs.for_job(selected, worker.settings)
    reply_arrived, deliver_reply, offloaded = Event(), Event(), Event()
    with companion_client(worker.settings.paths.db_path, config) as cpu:
        job = cpu.try_claim(worker.career, selected, inputs)
        assert job is not None
        files = cpu.files(job, on_backpressure=offloaded.set)
        receive = cpu.requests.receive

        def receive_after_pipe_poll(message):
            if not reply_arrived.is_set() and str(message.get("result")).endswith(".rgb"):
                reply_arrived.set()
                assert deliver_reply.wait(5)
            receive(message)

        monkeypatch.setattr(cpu.requests, "receive", receive_after_pipe_poll)
        pixels = figure()
        with ThreadPoolExecutor(1) as gpu:
            first = gpu.submit(files._transfer, "candidate", pixels)
            try:
                assert reply_arrived.wait(5)
                # Two Windows pipe polls can exceed the former 50 ms offload threshold.
                assert not offloaded.wait(0.15)
            finally:
                deliver_reply.set()
            first_slot = first.result(5)
            files._transfer("candidate", pixels)
            assert not offloaded.is_set()

            third = gpu.submit(files._transfer, "candidate", pixels)
            try:
                assert offloaded.wait(5)
                assert not third.done()
            finally:
                path = f"masters/{worker.career.key}/{job.unique_id}/v001-candidates/a0c0-0.webp"
                cpu.call(
                    "candidate", claim=claim_key(job), slot=first_slot, path=path, aspect="3:4"
                )
            assert third.result(5) == first_slot
        cpu.abort(job)


def test_failed_mask_publishes_studio_and_missing_fm_folder_retains_intent(cutout_world):
    worker, config, _ = cutout_world
    path = worker.settings.paths.db_path
    repaired = False

    def alpha(im):
        result = Image.new("L", im.size)
        if repaired:
            result.putpixel((1, 1), 255)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    worker.settings.paths.fm_user_dir.rmdir()
    with closing(Companion(path, config, mask_processor=proc)) as cpu:
        draw(cpu, worker)
        cpu.drain()
        state = cpu.poll()
        assert state["done"] == 1 and not state["errors"] and "subject boundary" in state["error"]
        assert state["pending"] == 0 and state["pack_due"]
        assert state["completed"] == 0
        assert state["active_error"] == state["error"]
        assert publication.worker_generation(worker.conn, 1) == 1
        assert not cpu.retry_publish()
        assert not worker.settings.paths.fm_user_dir.exists()
        worker.settings.paths.fm_user_dir.mkdir()
        assert cpu.retry_publish()
        cpu.drain()
        status = cpu.poll()
        assert status["published"][0]["written"] == 1
        assert not status["pack_due"]
        assert status["active_error"] == state["error"]
        assert not publication.worker_generation(worker.conn, 1)
        assert (
            worker.conn.execute("SELECT published_background FROM images").fetchone()[0] == "studio"
        )
        repaired = True
        # B's successful cutout must leave A's failed-mask alert visible.
        draw(cpu, worker)
        cpu.drain()
        assert [
            row[0]
            for row in worker.conn.execute("SELECT published_background FROM images ORDER BY id")
        ] == ["studio", "cutout"]
        assert cpu.state()["active_error"] == state["error"]
        assert masks.enqueue_batch(worker.conn, worker.career.id, masks.MODEL, worker.data_dir) == 1
        assert cpu.admit_mask(worker.career.id)
        cpu.drain()
        assert cpu.state()["active_error"] is None and cpu.state()["error"] == state["error"]


def test_redraw_and_restore_reconcile_current_cutout_errors(cutout_world):
    worker, config, _ = cutout_world
    proc = MaskProcessor(lambda _: lambda im: Image.new("L", im.size), lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        first = draw(cpu, worker)
        cpu.drain()
        first_error = cpu.state()["active_error"]
        assert first_error and "subject boundary" in first_error
        first_image = worker.conn.execute("SELECT id FROM images WHERE is_current=1").fetchone()[0]
        second = draw(cpu, worker)
        cpu.drain()
        last_error = cpu.state()["error"]
        assert last_error and last_error != first_error

        # Studio replacements do not queue a mask that could clear the old alert.
        worker.settings = set_overrides(worker.conn, {"picture.background": "studio"}, config)
        for job, expected in ((first, last_error), (second, None)):
            new_picture(worker.conn, worker.career.id, job.unique_id, worker.settings)
            assert draw(cpu, worker, publish=False).unique_id == job.unique_id
            cpu.drain()
            assert cpu.state()["active_error"] == expected
            assert cpu.state()["error"] == last_error

        restore_picture(
            worker.conn,
            worker.career.id,
            worker.career.key,
            first.unique_id,
            first_image,
            worker.settings,
        )
        state = cpu.poll()
        assert state["active_error"] == first_error and state["error"] == last_error


def test_custom_portrait_hides_cutout_failure_until_the_ai_master_is_used_again(cutout_world):
    worker, config, _ = cutout_world
    path = worker.settings.paths.db_path
    broken = MaskProcessor(lambda _: lambda im: Image.new("L", im.size), lambda _: True)
    with closing(Companion(path, config, mask_processor=broken)) as cpu:
        job = draw(cpu, worker)
        cpu.drain()
        error = cpu.poll()["active_error"]
        assert error and "subject boundary" in error

        raw = BytesIO()
        figure().save(raw, format="PNG")
        args = (worker.conn, worker.settings, worker.career.id, job.unique_id)
        set_portrait(*args, normalize_picture(raw.getvalue()))
        state = cpu.poll()
        assert state["active_error"] is None and state["error"] == error

    with closing(Companion(path, config)) as restarted:
        assert restarted.state()["active_error"] is None
        clear_portrait(*args)
        assert restarted.poll()["active_error"] == error


def test_picking_a_candidate_reconciles_the_selected_masters_cutout_error(cutout_world):
    worker, config, _ = cutout_world
    worker.settings = set_overrides(worker.conn, {"groups.a.candidates": 2}, config)
    proc = MaskProcessor(lambda _: lambda im: Image.new("L", im.size), lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        job = draw(cpu, worker)
        cpu.drain()
        error = cpu.poll()["active_error"]
        assert error and "subject boundary" in error

        image_id, chosen = worker.conn.execute(
            "SELECT id, json_extract(check_result, '$.chosen.index') FROM images WHERE is_current=1"
        ).fetchone()
        pick_candidate(
            worker.conn,
            worker.career.id,
            worker.career.key,
            job.unique_id,
            0,
            1 - chosen,
            worker.settings,
        )
        assert (
            worker.conn.execute("SELECT id FROM images WHERE is_current=1").fetchone()[0]
            == image_id
        )
        state = cpu.poll()
        assert state["active_error"] is None and state["error"] == error
        pick_candidate(
            worker.conn,
            worker.career.id,
            worker.career.key,
            job.unique_id,
            0,
            chosen,
            worker.settings,
        )
        assert cpu.poll()["active_error"] == error
        assert masks.enqueue_batch(worker.conn, worker.career.id, masks.MODEL, worker.data_dir) == 1
        assert cpu.poll()["active_error"] is None


@pytest.fixture
def mask_batch(world):
    worker, config, _ = world
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        for _ in range(3):
            draw(cpu, worker, publish=False)
            cpu.drain()
    set_overrides(worker.conn, {"picture.background": "cutout"}, config)
    assert masks.enqueue_batch(worker.conn, worker.career.id, masks.MODEL, worker.data_dir) == 3
    return world


@pytest.mark.parametrize("publishing", [False, True], ids=["no-tickets", "one-ticket"])
def test_publish_retry_leaves_a_ticket_for_a_ready_draw_while_masks_are_queued(
    mask_batch, tmp_path, publishing
):
    import sys

    from support.paths import TESTS

    from kitshot.pipeline.publish import publish_lock
    from kitshot.platform import procs
    from kitshot.runtime.companion_process import CompanionChild

    worker, config, renderer = mask_batch
    career_id = worker.career.id
    older = run_sync(
        worker.conn, snapshot(career="older"), worker.settings, save_file="older.fm", save_mtime=1
    ).career
    people = [player(NEWGEN + n) for n in range(1, 5)]
    run_sync(worker.conn, snapshot(people), worker.settings, save_file="career.fm", save_mtime=2)
    publication.mark_worker_due(worker.conn, career_id)
    (tmp_path / "fake-cutouts").touch()
    (tmp_path / "release").touch()
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(tmp_path)],
        "companion",
        config=config,
    )
    path = worker.settings.paths.db_path
    with closing(CompanionChild(command, path)) as child:
        svc = WorkerService(
            path,
            defaults_path=config,
            conn=worker.conn,
            companion=child.remote,
            renderer_factory=lambda _: renderer,
            tagger_factory=FakeTagger,
            fm_check=lambda: False,
        )
        before = renderer.renders
        with publish_lock(worker.data_dir):
            if publishing:
                assert child.remote.retry_publish(older.id)
            assert svc.step() == 0
            assert renderer.renders > before
            assert child.remote.poll()["pending"] == 2
            assert not worker.conn.execute(
                "SELECT 1 FROM image_masks WHERE status='running'"
            ).fetchone()
            assert not worker.runnable(JobFilter())


def test_restarted_companion_restores_only_current_cutout_failures(mask_batch):
    worker, config, _ = mask_batch
    career_id = worker.career.id
    path = worker.settings.paths.db_path
    broken = MaskProcessor(lambda _: lambda im: Image.new("L", im.size), lambda _: True)
    with closing(Companion(path, config, mask_processor=broken)) as cpu:
        for _ in range(3):
            assert cpu.admit_mask(career_id)
            cpu.drain()
        warning = cpu.state()["error"]
        assert "subject boundary" in warning

    # One image has since been replaced; another has a new master for the same image ID.
    ids = [row[0] for row in worker.conn.execute("SELECT id FROM images ORDER BY id")]
    worker.conn.execute("UPDATE images SET is_current=0 WHERE id=?", (ids[0],))
    worker.conn.execute("UPDATE images SET master_path='replacement.png' WHERE id=?", (ids[1],))

    def repaired(image):
        alpha = Image.new("L", image.size)
        alpha.putpixel((0, 0), 255)
        return alpha

    with closing(
        Companion(path, config, mask_processor=MaskProcessor(lambda _: repaired, lambda _: True))
    ) as resumed:
        assert resumed.state()["active_error"] == warning
        assert masks.enqueue_batch(worker.conn, career_id, masks.MODEL, worker.data_dir) == 1
        assert resumed.admit_mask(career_id)
        resumed.drain()
        assert resumed.poll()["active_error"] is None
    with closing(Companion(path, config)) as cpu:
        assert cpu.state()["active_error"] is None


@pytest.mark.parametrize("control", ["pause", "quit"])
@pytest.mark.parametrize("claim", ["locked", "committed"])
def test_controls_cancel_standalone_mask_admission(
    mask_batch, tmp_path, monkeypatch, control, claim
):
    import sys

    from support.paths import TESTS

    from kitshot.platform import procs
    from kitshot.runtime.companion_process import CompanionChild

    worker, config, _ = mask_batch
    path = worker.settings.paths.db_path
    (tmp_path / "fake-cutouts").touch()
    (tmp_path / "release").touch()
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(tmp_path)],
        "companion",
        config=config,
    )
    with closing(CompanionChild(command, path)) as child, ThreadPoolExecutor(1) as pool:
        cpu = child.remote
        svc = WorkerService(
            path,
            defaults_path=config,
            conn=worker.conn,
            companion=cpu,
            renderer_factory=FakeRenderer,
            tagger_factory=FakeTagger,
            fm_check=lambda: False,
            mask_processor=MaskProcessor(available=lambda _: True),
        )
        cpu.poll()
        sent = Event()
        request_id = None
        send, receive = cpu.requests.send, cpu.requests.receive

        def interrupt():
            if control == "pause":
                svc.pause()
            else:
                svc.stop_now(lambda _: pytest.fail("no GPU job is active"))

        def on_send(request):
            nonlocal request_id
            if request["method"] == "admit_mask":
                request_id = request["id"]
            send(request)
            if request["method"] == "admit_mask":
                sent.set()

        def on_receive(reply):
            if claim == "committed" and reply["id"] == request_id and reply.get("result"):
                interrupt()  # The claim won the write lock before the GPU received its reply.
            receive(reply)

        monkeypatch.setattr(cpu.requests, "send", on_send)
        monkeypatch.setattr(cpu.requests, "receive", on_receive)
        if claim == "locked":
            locked, paused = Event(), Event()

            def hold_write_lock():
                with closing(db.connect(path)) as sync, db.transaction(sync):
                    locked.set()
                    assert sent.wait(5)
                    probe = cpu.requests.request("poll")
                    with pytest.raises(TimeoutError):
                        probe.result(0.15)
                    interrupt()
                    assert probe.result(2)["pending"] == 0  # while sync still holds SQLite
                    if control == "pause":
                        assert paused.wait(3)

            holding = pool.submit(hold_write_lock)
            assert locked.wait(5)
        assert svc.step() == 0
        if claim == "locked":
            if control == "pause":
                assert svc.step() > 0 and svc.status().state == "paused"
                paused.set()
            holding.result(5)
        cpu.drain()
        assert cpu.poll()["pending"] == 0
        assert masks.queued_count(worker.conn, worker.career.id) == 3
        revision = worker.conn.execute(
            "SELECT revision FROM image_masks ORDER BY image_id"
        ).fetchone()[0]
        assert revision == (2 if claim == "committed" else 0)


@pytest.mark.parametrize(
    ("control", "statement"), [("pause", "BEGIN IMMEDIATE"), ("quit", "COMMIT")]
)
def test_inline_mask_claim_observes_controls_at_the_write_lock_and_commit(
    mask_batch, control, statement
):
    worker, config, _ = mask_batch
    path = worker.settings.paths.db_path
    proc = MaskProcessor(available=lambda _: True)
    svc = WorkerService(
        path,
        defaults_path=config,
        conn=worker.conn,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        fm_check=lambda: False,
        mask_processor=proc,
    )
    exit_now = Mock()
    interrupted = False

    def interrupt(sql):
        nonlocal interrupted
        if sql == statement and not interrupted:
            interrupted = True
            if control == "pause":
                svc.pause(exit_now)
            else:
                svc.stop_now(exit_now)

    worker.conn.execute("PRAGMA busy_timeout=200")
    with (
        closing(db.connect(path)) as sync,
        db.transaction(sync) if statement == "BEGIN IMMEDIATE" else nullcontext(),
    ):
        worker.conn.set_trace_callback(interrupt)
        try:
            assert svc.step() == 0
        finally:
            worker.conn.set_trace_callback(None)
    assert interrupted and not proc.loaded
    exit_now.assert_not_called()
    revision = worker.conn.execute("SELECT revision FROM image_masks ORDER BY image_id").fetchone()[
        0
    ]
    assert revision == (2 if statement == "COMMIT" else 0)
    assert masks.queued_count(worker.conn, worker.career.id) == 3


def test_fence_releases_reserved_masks_and_drains_already_admitted_work(mask_batch):
    worker, config, _ = mask_batch
    career_id = worker.career.id
    started, proceed = Event(), Event()

    def alpha(image):
        started.set()
        assert proceed.wait(5)
        result = Image.new("L", image.size)
        result.putpixel((0, 0), 255)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        assert cpu.admit_mask(career_id, ticket="first") and cpu.start_mask("first")
        try:
            assert started.wait(5)
            assert cpu.admit_mask(career_id, ticket="second")
            cpu.fence()
            assert not cpu.start_mask("second")
            assert cpu.poll()["ticket_ids"] == ["first"]
        finally:
            proceed.set()
        cpu.drain()
        assert masks.queued_count(worker.conn, career_id) == 2 and cpu.poll()["converted"] == 1


@pytest.mark.parametrize("flush", ["idle", "drain", "inactive_career", "unavailable_masker"])
def test_standalone_masks_publish_one_pack_at_idle_or_drain(mask_batch, flush, monkeypatch):
    worker, config, _ = mask_batch
    career_id = worker.career.id
    publish = Mock(wraps=companion_postprocess.publish_pack)
    monkeypatch.setattr(companion_postprocess, "publish_pack", publish)

    def alpha(im):
        result = Image.new("L", im.size, 255)
        result.putpixel((1, 1), 0)
        return result

    available = Mock(return_value=True)
    proc = MaskProcessor(lambda _: alpha, available)
    publication.finish(worker.conn)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        converted = 3 if flush == "idle" else 2
        for generation in range(1, converted + 1):
            released = cpu.state()["released"]
            assert cpu.admit_mask(career_id)
            cpu.ticket_released(released).result(timeout=5)
            state = cpu.state()
            assert state["done"] == 0 and state["converted"] == state["completed"] == generation
            assert publication.worker_generation(worker.conn, career_id) == generation
            assert not publication.pending(worker.conn)
            if generation < 3:
                assert not cpu.retry_publish()
            publish.assert_not_called()

        if flush == "inactive_career":
            run_sync(worker.conn, snapshot(career="next"), worker.settings, save_file="next.fm")
            assert db.active_career_id(worker.conn) != career_id
        elif flush == "unavailable_masker":
            available.return_value = False
        if flush != "drain":
            assert cpu.retry_publish()
        cpu.drain()
        publish.assert_called_once()
        assert publication.worker_generation(worker.conn, career_id) is None
        masked = worker.conn.execute(
            "SELECT COUNT(*) FROM images WHERE published_background='cutout'"
        ).fetchone()[0]
        assert masked == converted


@pytest.mark.parametrize("models_missing", [False, True], ids=["no-draws", "models-missing"])
@pytest.mark.parametrize("finish_early", [False, True], ids=["during-wait", "before-poll"])
def test_mask_tickets_wake_scheduler_after_admission_declines(
    mask_batch, models_missing, finish_early, monkeypatch
):
    from concurrent.futures import Future

    from kitshot.runtime.companion_server import _dispatch

    worker, config, renderer = mask_batch
    career_id = worker.career.id
    if models_missing:
        people = [player(NEWGEN + n) for n in range(1, 5)]
        run_sync(worker.conn, snapshot(people), worker.settings, save_file="career.fm")
    assert bool(worker.runnable(JobFilter())) == models_missing
    release = Event()

    def alpha(im):
        assert release.wait(10)
        result = Image.new("L", im.size, 255)
        result.putpixel((1, 1), 0)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    publish = Mock(wraps=companion_postprocess.publish_pack)
    monkeypatch.setattr(companion_postprocess, "publish_pack", publish)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        try:
            assert cpu.admit_mask(career_id) and cpu.admit_mask(career_id)

            def finish_both():
                release.set()
                while (status := cpu.state())["pending"]:
                    cpu.ticket_released(status["released"]).result(timeout=5)

            def request(method, **args):
                result = _dispatch(cpu, method, args)
                if method == "admit_mask":
                    assert result is False
                    if finish_early:
                        finish_both()
                if isinstance(result, Future):
                    return result
                reply = Future()
                reply.set_result(result)
                return reply

            svc = WorkerService(
                worker.settings.paths.db_path,
                defaults_path=config,
                conn=worker.conn,
                renderer_factory=lambda _: renderer,
                tagger_factory=FakeTagger,
                fm_check=lambda: False,
                companion=RemoteCompanion(Mock(request=request), worker.data_dir),
                mask_processor=proc,
                models_ready=lambda _: not models_missing,
                generate_now=True,
            )
            delay = svc.step()
            if finish_early:
                assert delay == 0
            else:
                assert delay is None or delay > 0
                assert not svc._wake.is_set()
                finish_both()
                assert svc._wake.wait(1)
        finally:
            release.set()
        assert masks.queued_count(worker.conn, career_id) == 1
        assert cpu.state()["pending"] == 0
        publish.assert_not_called()
        assert cpu.admit_mask(career_id)
        cpu.drain()
        publish.assert_called_once()


@pytest.mark.parametrize("draw_waiting", [False, True], ids=["conversions-only", "models-missing"])
def test_missing_cutout_weights_do_not_report_fm_as_blocker(mask_batch, draw_waiting):
    worker, config, renderer = mask_batch
    if draw_waiting:
        people = [player(NEWGEN + n) for n in range(1, 5)]
        run_sync(worker.conn, snapshot(people), worker.settings, save_file="career.fm")
    fm_running = Mock(return_value=True)
    missing = MaskProcessor(available=lambda _: False)
    with companion_client(worker.settings.paths.db_path, config) as cpu:
        service = WorkerService(
            worker.settings.paths.db_path,
            defaults_path=config,
            conn=worker.conn,
            renderer_factory=lambda _: renderer,
            tagger_factory=FakeTagger,
            fm_check=fm_running,
            mask_processor=missing,
            companion=cpu,
            models_ready=lambda _: False,
        )
        service.step()
        cpu.drain()
        service.step()
        assert service.status().reason == ("models_missing" if draw_waiting else "queue_empty")
        assert masks.queued_count(worker.conn, worker.career.id) == 3
        fm_running.assert_not_called()


def test_no_publish_leaves_preexisting_intent_untouched_even_after_mask_success(cutout_world):
    worker, config, _ = cutout_world

    def alpha(im):
        result = Image.new("L", im.size, 255)
        result.putpixel((1, 1), 0)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    with db.transaction(worker.conn):
        publication.mark_worker_due(worker.conn, worker.career.id)
        publication.finish(worker.conn)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        draw(cpu, worker, publish=False)
        cpu.drain()
        assert publication.worker_generation(worker.conn, 1) == 1
        assert not publication.pending(worker.conn)
        assert masks.batch_status(worker.conn, 1, masks.MODEL, worker.data_dir).done == 1
        assert not cpu.poll()["published"] and not list(worker.settings.paths.fm_user_dir.iterdir())


def test_admitted_old_career_commits_and_publishes_without_active_mappings(world, monkeypatch):
    worker, config, _ = world
    entered, resume = Event(), Event()
    save = draw_files.save_master

    def hold(*args):
        entered.set()
        assert resume.wait(10)
        save(*args)

    monkeypatch.setattr(draw_files, "save_master", hold)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        first = draw(cpu, worker)
        try:
            assert entered.wait(5)
            active = run_sync(
                worker.conn,
                snapshot(career="new", file_name="new.fm"),
                worker.settings,
                save_file="new.fm",
                save_mtime=100,
            ).career.id
            assert active != worker.career.id
            with pytest.raises(jobs.JobGone):
                cpu.try_claim(worker.career, worker.runnable(JobFilter())[0])
        finally:
            resume.set()
        cpu.drain()
        result = cpu.poll()
        (report,) = result["published"]
        assert result["done"] == 1 and not report["active"] and report["mapped"] == 0
        assert report["written"] == 1 and not publication.worker_generation(
            worker.conn, worker.career.id
        )
        pack = worker.settings.paths.fm_user_dir / "graphics" / "kitshot" / worker.career.key
        assert (pack / f"{first.unique_id}.png").is_file()
        assert "graphics/pictures/person" not in (pack / "config.xml").read_text()


def test_mask_publication_setting_is_read_on_mask_connection_in_finish_transaction(
    cutout_world, monkeypatch
):
    worker, config, _ = cutout_world
    entered, resume = Event(), Event()

    def alpha(im):
        entered.set()
        assert resume.wait(10)
        result = Image.new("L", im.size, 255)
        result.putpixel((1, 1), 0)
        return result

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    with closing(Companion(worker.settings.paths.db_path, config, mask_processor=proc)) as cpu:
        observed = []
        read = cpu._settings

        def capture(conn):
            settings = read(conn)
            if conn is cpu._post.conn and conn.in_transaction:
                observed.append(settings.picture.background)
            return settings

        monkeypatch.setattr(cpu, "_settings", capture)
        draw(cpu, worker, publish=False)
        try:
            assert entered.wait(5)
            set_overrides(worker.conn, {"picture.background": "studio"}, config)
        finally:
            resume.set()
        cpu.drain()
        assert observed == ["studio"]
        assert worker.conn.execute("SELECT published_path FROM images").fetchone()[0] is None
        assert masks.batch_status(worker.conn, 1, masks.MODEL, worker.data_dir).done == 1


def test_resuming_an_interrupted_poll_collects_its_completion_events(world):
    from concurrent.futures import Future

    worker, config, _ = world
    requests = Mock()
    reply = requests.request.return_value = Future()
    remote = RemoteCompanion(requests, worker.data_dir)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        job = draw(cpu, worker, publish=False)
        assert remote.poll(wait=lambda _: False) is None
        cpu.drain()
        reply.set_result(cpu.poll())
        event = remote.poll()
        assert [item["job"]["id"] for item in event["outcomes"]] == [job.id]
        requests.request.assert_called_once_with("poll")


def test_stalled_rpc_returns_control_for_keyboard_interrupt(tmp_path):
    requests = Mock()
    reply = requests.request.return_value
    reply.done.return_value = False
    reply.result.side_effect = [TimeoutError(), KeyboardInterrupt()]
    cpu = RemoteCompanion(requests, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        cpu.poll()
    requests.request.assert_called_once_with("poll")
    assert len(reply.result.call_args_list) == 2
    assert all(0 < call.kwargs["timeout"] <= 0.2 for call in reply.result.call_args_list)


def test_abort_interrupts_only_the_matching_claim_under_sqlite_contention(world, monkeypatch):
    worker, config, _ = world
    job = worker.runnable(JobFilter())[0]
    inputs = draw_files.SheetInputs.for_job(job, worker.settings)
    with (
        companion_client(worker.settings.paths.db_path, config) as cpu,
        ThreadPoolExecutor(1) as gpu,
    ):
        cpu.poll()  # finish startup recovery before holding the write lock
        sent = Event()
        send = cpu.requests.send

        def observe(request):
            send(request)
            if request["method"] == "try_claim":
                sent.set()

        monkeypatch.setattr(cpu.requests, "send", observe)
        with db.transaction(worker.conn):
            claiming = gpu.submit(cpu.try_claim, worker.career, job, inputs)
            assert sent.wait(2)
            unrelated = cpu.requests.request("abort", claim=f"{job.id}:{job.revision}")
            with pytest.raises(TimeoutError):
                unrelated.result(0.15)
            matching = cpu.requests.request("abort", claim=f"{job.id}:{job.revision + 1}")
            with pytest.raises(jobs.JobGone, match="interrupted"):
                claiming.result(2)
            matching.result(2)
            assert cpu.poll()["pending"] == 0
            assert worker.runnable(JobFilter())[0] == job

        resumed = cpu.try_claim(worker.career, job, inputs)
        assert resumed is not None and resumed.traits_version is not None
        cpu.abort(resumed)


def test_remote_claim_allocates_the_same_sheet_the_gpu_previewed(world):
    worker, config, _ = world
    # The GPU took its per-job settings snapshot before a UI edit. Both sides must
    # still use that snapshot to allocate and draw this portrait.
    worker.settings = set_overrides(
        worker.conn,
        {"style.player_gender": "male", "body.short_below_cm": 185},
        config,
    )
    job = worker.runnable(JobFilter())[0]
    preview = worker.preview(JobFilter(), 1)[0]
    assert preview.sheet.height == "short" and preview.man is not None
    set_overrides(
        worker.conn, {"style.player_gender": "female", "body.short_below_cm": 170}, config
    )
    worker._tagger_factory = lambda: FakeTagger(default="boy")
    summary = worker.run(JobFilter(), generate_now=True, limit=1, publish=False)
    (outcome,) = summary.done
    assert outcome.job.id == job.id
    assert load_sheet(worker.conn, worker.career.id, job.unique_id) == (1, preview.sheet)
    assert load_man_sheet(worker.conn, worker.career.id, job.unique_id, 1) == preview.man


@pytest.mark.parametrize("fault_stage", [None, "tagger", "offload"])
def test_remote_draw_only_leaves_blocked_encoders_for_the_fatal_fault_fence(
    world, monkeypatch, fault_stage
):
    worker, config, _ = world
    encoding, failed, release = Event(), Event(), Event()
    save = draw_files.save_candidate
    fault = RuntimeError("CUDA error: illegal memory access")
    tag_error = fault if fault_stage == "tagger" else RuntimeError("tagger failed")

    def blocked_save(*args):
        encoding.set()
        assert release.wait(10)
        return save(*args)

    def fail_tagging(images):
        assert encoding.wait(5)
        failed.set()
        raise tag_error

    monkeypatch.setattr(draw_files, "save_candidate", blocked_save)
    monkeypatch.setattr(worker, "_tagger_factory", lambda: fail_tagging)
    if fault_stage == "offload":
        monkeypatch.setattr(worker, "offload_tagger", Mock(side_effect=fault))
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        job = claim(cpu, worker)
        remote = Mock()
        remote.files.return_value = Files(cpu, job)
        remote.abort.side_effect = lambda job, message: cpu.abort(claim_key(job), message)
        with ThreadPoolExecutor(max_workers=1) as gpu:
            drawing = gpu.submit(worker.handoff, job, [], remote, fence_on_exit=True)
            try:
                assert failed.wait(5)
                if fault_stage:
                    with pytest.raises(RuntimeError) as raised:
                        drawing.result(timeout=2)
                    assert raised.value is fault
                    remote.abort.assert_not_called()
                    assert cpu.poll()["pending"] == 1
                else:
                    with pytest.raises(TimeoutError):
                        drawing.result(timeout=0.05)
            finally:
                release.set()
            if fault_stage:
                cpu.fence()
            else:
                with pytest.raises(RuntimeError) as raised:
                    drawing.result(timeout=5)
                assert raised.value is tag_error
                remote.abort.assert_called_once_with(job, str(tag_error))
        assert cpu.poll()["pending"] == 0 and worker.runnable(JobFilter())[0].id == job.id


@pytest.mark.parametrize("publish", [False, True])
@pytest.mark.parametrize(
    "error", [RuntimeError("CUDA error: illegal memory access"), KeyboardInterrupt()]
)
def test_interrupted_batch_finishes_admitted_work_under_companion_shutdown(
    world, monkeypatch, publish, error
):
    worker, _, renderer = world
    first, second = worker.runnable(JobFilter(), limit=2)
    render = renderer.render

    def fault_after_first(*args, **kwargs):
        if renderer.renders:
            raise error
        return render(*args, **kwargs)

    sync_drain = Mock(side_effect=AssertionError("unbounded drain before shutdown"))
    monkeypatch.setattr(RemoteCompanion, "drain", sync_drain)
    monkeypatch.setattr(renderer, "render", fault_after_first)
    with pytest.raises(type(error)) as raised:
        worker.run(JobFilter(), limit=2, publish=publish, generate_now=True)
    assert raised.value is error
    sync_drain.assert_not_called()
    assert worker.runnable(JobFilter())[0].id == second.id
    assert (
        worker.conn.execute("SELECT status FROM jobs WHERE id=?", (first.id,)).fetchone()[0]
        == "done"
    )
    pack = worker.settings.paths.fm_user_dir / "graphics" / "kitshot" / worker.career.key
    assert (pack / f"{first.unique_id}.png").exists() is publish


def test_batch_interrupt_reaps_a_stuck_encoder_and_releases_locks(world, tmp_path, monkeypatch):
    import sys

    from support.paths import TESTS

    from kitshot.platform import procs
    from kitshot.runtime import companion_process
    from kitshot.runtime.locks import gpu_lock, worker_lock

    worker, config, _ = world
    (tmp_path / "stall-encoder-once").touch()
    child = None
    command = procs.cli_command(
        [sys.executable, str(TESTS / "companion_child.py"), str(tmp_path)],
        "companion",
        config=config,
    )

    class StuckEncoder(companion_process.CompanionChild):
        def __init__(self, _, *args, **kwargs):
            nonlocal child
            super().__init__(command, *args, **kwargs)
            child = self.process

        def close(self, **kwargs):
            return super().close(timeout=0.2, **kwargs)

    def interrupt(images):
        raise KeyboardInterrupt

    monkeypatch.setattr(companion_process, "CompanionChild", StuckEncoder)
    monkeypatch.setattr(worker, "_tagger_factory", lambda: interrupt)
    with ThreadPoolExecutor(max_workers=1) as thread:
        batch = thread.submit(worker.run, JobFilter(), limit=1, generate_now=True)
        try:
            with pytest.raises(KeyboardInterrupt) as caught:
                batch.result(timeout=5)
            assert any("TimeoutError" in note for note in caught.value.__notes__)
            assert (tmp_path / "encoding").exists() and child.poll() is not None
            with worker_lock(worker.data_dir), gpu_lock(worker.data_dir):
                pass
        finally:
            (tmp_path / "release").touch()


def test_remote_draw_checks_the_local_revision_between_gpu_stages(world, monkeypatch):
    worker, config, renderer = world
    worker.settings = set_overrides(worker.conn, {"groups.a.detail_size": "x1.5"}, config)
    path = worker.settings.paths.db_path
    with companion_client(path, config) as cpu, closing(db.connect(path)) as writer:
        selected = worker.runnable(JobFilter())[0]
        job = cpu.try_claim(
            worker.career, selected, draw_files.SheetInputs.for_job(selected, worker.settings)
        )
        assert job is not None
        worker.conn.execute("PRAGMA query_only=ON")
        request = Mock(wraps=cpu.requests.request)
        monkeypatch.setattr(cpu.requests, "request", request)
        detail = renderer.detail

        def replace_revision(*args, **kwargs):
            pixels = detail(*args, **kwargs)
            writer.execute("UPDATE jobs SET revision=revision+1 WHERE id=?", (job.id,))
            return pixels

        monkeypatch.setattr(renderer, "detail", replace_revision)
        with pytest.raises(jobs.JobGone):
            worker.handoff(job, [], cpu)
        assert renderer.details == 1
        assert [call.args[0] for call in request.call_args_list] == ["slot", "candidate", "abort"]
        assert writer.execute("SELECT status,revision FROM jobs WHERE id=?", (job.id,)).fetchone()[
            :
        ] == ("running", job.revision + 1)


def test_failed_second_sheet_retains_the_first_allocation_and_exact_error(world, monkeypatch):
    worker, config, _ = world
    settings = set_overrides(worker.conn, {"style.player_gender": "male"}, config)
    selected = worker.runnable(JobFilter())[0]
    inputs = draw_files.SheetInputs.for_job(selected, settings)
    store_sheet = jobs.man_sheet_for
    busy = sqlite3.OperationalError("sheet storage busy")
    busy.sqlite_errorcode = sqlite3.SQLITE_BUSY

    def fail_after_insert(*args, **kwargs):
        store_sheet(*args, **kwargs)
        raise busy

    with closing(Companion(settings.paths.db_path, config)) as cpu:
        with monkeypatch.context() as disk:
            disk.setattr(jobs, "man_sheet_for", fail_after_insert)
            with pytest.raises(sqlite3.OperationalError) as failure:
                cpu.try_claim(worker.career, selected, inputs, cancelled=Event())
        assert failure.value is busy and cpu.state()["pending"] == 0
        ready = worker.runnable(JobFilter())[0]
        assert ready.revision == selected.revision + 1 and ready.traits_version == 1
        assert load_sheet(worker.conn, worker.career.id, selected.unique_id, 1)
        assert load_man_sheet(worker.conn, worker.career.id, selected.unique_id, 1) is None
        resumed = cpu.try_claim(worker.career, ready, inputs)
        assert resumed is not None and resumed.traits_version == ready.traits_version
        cpu.abort(claim_key(resumed))


@pytest.mark.parametrize("stage", ["draw", "finalize"])
def test_batch_limit_refunds_a_job_cancelled_after_admission(world, monkeypatch, stage):
    from kitshot.runtime.companion_rpc import RemoteFiles

    worker, _, renderer = world
    first, second, third = worker.runnable(JobFilter())

    def cancel_first():
        worker.conn.execute("UPDATE jobs SET status='cancelled' WHERE id=?", (first.id,))

    if stage == "draw":
        render = renderer.render

        def cancel_during_draw(*args, **kwargs):
            if not renderer.renders:
                cancel_first()
            return render(*args, **kwargs)

        monkeypatch.setattr(renderer, "render", cancel_during_draw)
    else:
        master = RemoteFiles.master

        def cancel_after_handoff(files, record, image):
            if record.job.id == first.id:
                # Keep the finalizer outside its write transaction until cancellation commits.
                with db.transaction(worker.conn):
                    master(files, record, image)
                    cancel_first()
            else:
                master(files, record, image)

        monkeypatch.setattr(RemoteFiles, "master", cancel_after_handoff)
    summary = worker.run(JobFilter(), limit=1, publish=False, generate_now=True)
    assert [outcome.job.id for outcome in summary.done] == [second.id]
    assert not summary.failed
    assert renderer.renders == 2
    assert worker.runnable(JobFilter()) == [third]


def test_batch_offloads_while_waiting_then_rechecks_fm_before_claiming(world, monkeypatch):
    from kitshot.runtime.companion_rpc import RemoteCompanion

    worker, _, renderer = world
    queue = worker.runnable(JobFilter())
    calls = []
    wait = Mock()
    wait.done.return_value = False

    def wait_for_ticket(*, timeout):
        assert 0 < timeout <= 0.2
        calls.append("wait for ticket")
        if calls.count("wait for ticket") == 1:
            raise TimeoutError

    wait.result.side_effect = wait_for_ticket
    monkeypatch.setattr(RemoteCompanion, "ticket_released", lambda _: wait)

    def at_capacity(*args, **kwargs):
        assert "claim" not in calls
        calls.append("claim")

    monkeypatch.setattr(RemoteCompanion, "try_claim", at_capacity)
    monkeypatch.setattr(worker, "offload_tagger", lambda: calls.append("offload"))

    def fm_check():
        calls.append("FM check")
        return calls.count("FM check") == 2

    worker.fm_check = fm_check
    summary = worker.run(JobFilter(), publish=False)
    assert calls == [
        "FM check",
        "claim",
        "offload",
        "wait for ticket",
        "wait for ticket",
        "FM check",
    ]
    assert summary.stopped and "FM27 is running" in summary.stopped
    assert renderer.renders == 0 and worker.runnable(JobFilter()) == queue


def test_companion_releases_held_draw_without_postprocessing(world, monkeypatch):
    from kitshot.pipeline.manual import lock_portrait
    from kitshot.runtime.worker_results import decode_outcome

    worker, config, _ = world
    cid = worker.career.id
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        uid = draw_and_wait(cpu, worker).unique_id
        first = decode_outcome(cpu.poll()["outcomes"][0])
        new_picture(worker.conn, cid, uid, worker.settings)
        claimed = claim(cpu, worker)
        assert claimed.unique_id == uid
        lock_portrait(worker.conn, cid, uid, first.image_id, worker.settings)
        worker.settings = set_overrides(worker.conn, {"picture.background": "cutout"}, config)
        monkeypatch.setattr(cpu.masker, "ready", lambda: True)
        submit = Mock(wraps=cpu._post.submit)
        monkeypatch.setattr(cpu._post, "submit", submit)
        worker.draw_claimed(claimed, [], Files(cpu, claimed))
        cpu.drain()
        event = cpu.poll()
        (held,) = map(decode_outcome, event["outcomes"])
        assert held.held == "locked" and held.status == "done" and not held.mask_queued
        assert event["completed"] == 2 and not event["ticket_ids"]
        assert not event["pack_due"] and not event["published"]
        submit.assert_not_called()
        assert publication.worker_generation(worker.conn, cid) is None


def test_companion_finishes_studio_job_without_mask_or_publication(world, monkeypatch):
    from kitshot.runtime.worker_results import decode_outcome

    worker, config, renderer = world
    uid = 3410
    conn, career = worker.conn, worker.career
    worker.settings = set_overrides(
        conn, {"picture.background": "cutout", "style.staff_gender": "female"}, config
    )
    run_sync(
        conn,
        snapshot(staff=[staff_member(uid, human=True)]),
        worker.settings,
        save_file="career.fm",
    )
    draw_drafts(conn, career.id, uid, StudioSettings("woman", "청색 재킷"), 1, worker.settings)
    with closing(Companion(worker.settings.paths.db_path, config)) as cpu:
        monkeypatch.setattr(cpu.masker, "ready", lambda: True)
        job = draw_and_wait(cpu, worker)
        assert job.drafts == 1
        cpu.drain()
        event = cpu.poll()
        (result,) = map(decode_outcome, event["outcomes"])
        assert result.job.drafts == 1 and result.held == "studio" and not result.mask_queued
        assert not event["pack_due"] and not event["published"]
    assert len(renderer.render_sizes) == 1
    assert tuple(
        conn.execute("SELECT is_current,held FROM images WHERE id=?", (result.image_id,)).fetchone()
    ) == (0, "studio")
    assert publication.worker_generation(conn, career.id) is None


@pytest.mark.parametrize("gender", ["man", "woman"])
def test_custom_config_preview_inline_and_companion_replay_one_portrait(world, gender):
    import json

    from kitshot.core.settings_values import IMAGE_MODELS

    worker, config, renderer = world
    config.write_text(
        config.read_text(encoding="utf8").replace(
            'palette_mode = "faithful"', 'palette_mode = "free"'
        ),
        encoding="utf8",
    )
    settings = worker.settings = set_overrides(
        worker.conn,
        {
            "style.player_gender": "male" if gender == "man" else "female",
            "groups.a.candidates": 2,
            "groups.a.detail_size": "x1.5",
        },
        config,
    )
    worker.conn.execute("UPDATE players SET fm_hair_colour=15, fm_skin_tone=0")
    worker._tagger = FakeTagger(default="boy" if gender == "man" else "pass")
    preview, upcoming = worker.preview(JobFilter(), limit=2)
    assert preview.shot and preview.prompt and preview.sheet.appearance_schema == 2
    assert preview.sheet.palette_mode == "free"
    inputs = draw_files.SheetInputs.for_job(preview.job, settings)
    snapshot = draw_files.SheetInputs.from_wire(json.loads(json.dumps(inputs.to_wire())))
    assert snapshot == inputs and snapshot.settings.defaults_path == config

    def evidence(conn):
        found = load_sheet(conn, worker.career.id, preview.job.unique_id)
        assert found == (1, preview.sheet)
        assert load_man_sheet(conn, worker.career.id, preview.job.unique_id, 1) == preview.man
        row = conn.execute(
            "SELECT prompt, negative_prompt, seed, render FROM images WHERE unique_id=?",
            (preview.job.unique_id,),
        ).fetchone()
        assert (row["prompt"], row["negative_prompt"]) == (
            preview.prompt.positive,
            preview.prompt.negative,
        )
        record = json.loads(row["render"])
        assert {k: record["shot"][k] for k in preview.shot.context()} == preview.shot.context()
        a = (preview.man or preview.sheet).appearance
        for key in (
            "swatch_id",
            "skin_step",
            "source_hair_code",
            "source_skin_code",
            "hair_origin",
            "skin_origin",
            "palette_mode",
            "palette_revision",
        ):
            assert record["appearance"][key] == getattr(a, key)
        spec = IMAGE_MODELS[settings.style.model]
        assert record["capabilities"] == {
            "model": settings.style.model,
            "dialect": spec.dialect,
            "photo": spec.photo,
            "reference": spec.reference,
            "negative": spec.negative,
        }
        assert record["effective"]["eyes"] in row["prompt"]
        assert record["requested"]["palette_mode"] == "free" and record["role"] == "player"
        return (
            row["seed"],
            record["appearance"],
            record["effective"],
            record["shot"],
            record["substitutions"],
        )

    # Replay the same unallocated job on two independent DBs. A later settings write
    # must not change the policy attached to the in-flight claim on either transport.
    set_overrides(worker.conn, {"style.palette_mode": "stylized"}, config)
    with closing(db.connect(":memory:")) as conn:
        worker.conn.backup(conn)
        inline_renderer = FakeRenderer()
        inline = Worker(
            conn,
            replace(settings, paths=replace(settings.paths, data_dir=config.parent / "inline")),
            worker.kits,
            worker.career,
            renderer_factory=lambda _: inline_renderer,
            tagger_factory=lambda: FakeTagger(default="boy" if gender == "man" else "pass"),
        )
        assert inline.run_job(preview.job, [upcoming.job], publish=False).status == "done"
        expected = evidence(conn)

    with companion_client(settings.paths.db_path, config) as cpu:
        claimed = cpu.try_claim(worker.career, preview.job, inputs)
        assert claimed and claimed.traits_version == 1
        worker.handoff(claimed, [upcoming.job], cpu, publish=False)
        cpu.drain()
    assert evidence(worker.conn) == expected
    assert renderer.calls == inline_renderer.calls
    assert renderer.trips == inline_renderer.trips == [[preview.prompt, upcoming.prompt]]
    assert renderer.prompts == inline_renderer.prompts == [preview.prompt] * 2
    first, second, detail = renderer.calls
    assert first[1] != second[1] and detail[0] == "detail" and detail[1] in (first[1], second[1])


def test_sheet_inputs_transmit_the_typed_allocation_policy(world):
    import json

    worker, _, _ = world
    job = worker.runnable(JobFilter())[0]
    s = worker.settings
    policy = replace(
        s,
        style=replace(s.style, palette_mode="stylized"),
        body=replace(s.body, short_below_cm=156),
        my_club=replace(s.my_club, round_eyes=1.0, banned_traits=frozenset({"glasses"})),
        personality=replace(s.personality, weight=0),
    )
    inputs = draw_files.SheetInputs.for_job(job, policy)
    restored = draw_files.SheetInputs.from_wire(json.loads(json.dumps(inputs.to_wire())))
    assert restored.gender == inputs.gender
    assert restored.settings.body == policy.body
    assert restored.settings.personality == policy.personality
    assert restored.settings.style.palette_mode == "stylized"
    assert restored.settings.my_club == policy.my_club


@pytest.mark.parametrize("companion_writer", [False, True], ids=["direct", "companion"])
@pytest.mark.parametrize("file_format", ["WEBP", "PNG"], ids=["candidate", "master"])
def test_restart_recovers_partial_pre_db_encoder_output(
    world, monkeypatch, companion_writer, file_format
):
    from pathlib import Path

    from kitshot.persistence.image_store import direct_encode_session

    worker, config, _ = world
    conn = worker.conn
    paths = worker.settings.paths
    partials = []
    save, unlink = Image.Image.save, Path.unlink

    def interrupt_encoding(image, path, **options):
        if options.get("format") == file_format:
            partials.append(path)
            path.write_bytes(b"partial pixels")
            raise OSError("interrupted encoding")
        return save(image, path, **options)

    def sharing_violation(path, **options):
        if path in partials:
            raise PermissionError("encoder still owns the file")
        return unlink(path, **options)

    def session():
        if companion_writer:
            return closing(Companion(paths.db_path, config))
        return direct_encode_session(paths.data_dir, paths.fm_user_dir, conn)

    with session() as cpu, monkeypatch.context() as patch:
        patch.setattr(Image.Image, "save", interrupt_encoding)
        patch.setattr(Path, "unlink", sharing_violation)
        if not companion_writer:
            with pytest.raises(OSError, match="interrupted encoding"):
                worker.run_job(worker.runnable(JobFilter(), limit=1)[0], publish=False)
        elif file_format == "WEBP":
            with pytest.raises(OSError, match="interrupted encoding"):
                draw(cpu, worker, publish=False)
        else:
            draw(cpu, worker, publish=False)
            cpu.drain()
            assert "interrupted encoding" in cpu.poll()["errors"][0]["error"]
    assert conn.execute("SELECT count(*) FROM images").fetchone()[0] == 0
    assert len(partials) == 1 and partials[0].read_bytes() == b"partial pixels"
    assert partials[0].suffix == ".part"
    # An old worker could leave an unattributed scratch file elsewhere in the portrait tree.
    old = paths.data_dir / "masters/old/7/.kitshot-encode-00000000000000000000000000000000.part"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"unregistered")
    assert encode_journal.pending(paths.data_dir)
    with session():
        assert not partials[0].exists()
        assert not encode_journal.pending(paths.data_dir)
        assert old.read_bytes() == b"unregistered"


def test_encode_recovery_and_writers_respect_fm_folder_inside_candidate_staging(world):
    from kitshot.persistence.image_store import begin_encode_session
    from kitshot.platform.fm_paths import UnsafeOutputPath

    worker, _, _ = world
    data = worker.data_dir
    job = worker.runnable(JobFilter(), limit=1)[0]
    name = f"masters/{worker.career.key}/{job.unique_id}/v001-candidates/a0c0-1.webp"
    target = encode_journal.candidate_staging_path(data, name)
    fm = target.parent
    fm.mkdir(parents=True)
    target.write_bytes(b"preserve")
    worker.settings = replace(worker.settings, paths=replace(worker.settings.paths, fm_user_dir=fm))
    with pytest.raises(UnsafeOutputPath):
        worker.run_job(job, publish=False)
    with pytest.raises(UnsafeOutputPath):
        begin_encode_session(data, fm, database=worker.conn)
    assert target.read_bytes() == b"preserve"
    assert list(fm.iterdir()) == [target]


def test_role_model_runnable_round_trips_through_the_companion_process(config_file: Path) -> None:
    paths = load_paths(config_file)
    paths.fm_user_dir.mkdir()
    players = [NEWGEN + n for n in range(1, PRE_ENCODE_JOBS + 9)]
    coach, assistant, press, journalist = (NEWGEN + n for n in range(101, 105))
    with closing(db.connect(paths.db_path)) as conn:
        settings = set_overrides(
            conn,
            {
                **MANUAL,
                "style.model": "realvis",
                "style.staff_model": "animagine",
                "style.journalist_model": "zimage_turbo",
            },
            config_file,
        )
        run_sync(
            conn,
            snapshot(
                [player(uid) for uid in players],
                staff=[staff_member(coach)],
                media=[
                    media_person(assistant, role="personal assistant", club_id=MY_CLUB),
                    media_person(press, role="press officer", club_id=MY_CLUB),
                    media_person(journalist),
                ],
            ),
            settings,
            save_file="career.fm",
        )
        career = jobs.load_career(conn)
        assert career is not None
        # Put all roles in the same tier and push the Staff model beyond the old window.
        conn.execute(
            "UPDATE jobs SET tier = ?, rank = unique_id, group_name = 'a' WHERE career_id = ?",
            (TIER_A, career.id),
        )
        selection = JobFilter(frozenset({"a"}), manual_always=True)
        roles = settings.style.role_models()
        mixed = {"role_models": roles, "resident_model": "animagine"}

        with companion_client(paths.db_path, config_file) as cpu:
            ready = cpu.runnable(career.id, selection, PRE_ENCODE_JOBS, **mixed)
            assert ready == jobs.queued_jobs(
                conn, career.id, selection, limit=PRE_ENCODE_JOBS, **mixed
            )
            assert [job.unique_id for job in ready] == [
                coach,
                assistant,
                press,
                *players[: PRE_ENCODE_JOBS - 3],
            ]
            assert [job.media_role for job in ready[:3]] == [
                None,
                "personal assistant",
                "press officer",
            ]

            cold = cpu.runnable(career.id, selection, PRE_ENCODE_JOBS, role_models=roles)
            assert cold == jobs.queued_jobs(
                conn, career.id, selection, limit=PRE_ENCODE_JOBS, role_models=roles
            )
            assert [job.unique_id for job in cold] == players[:PRE_ENCODE_JOBS]
            media = cpu.runnable(
                career.id, selection, 2, role_models=roles, resident_model="zimage_turbo"
            )
            assert [job.unique_id for job in media] == [journalist, players[0]]
            only_my_club = JobFilter(frozenset({"a"}), my_club_only=True)
            media = cpu.runnable(
                career.id, only_my_club, 2, role_models=roles, resident_model="zimage_turbo"
            )
            assert [job.unique_id for job in media] == players[:2]
            legacy = cpu.call(
                "runnable",
                career_id=career.id,
                limit=2,
                groups=["a"],
                my_club_only=False,
                manual_always=True,
            )
            assert [row["unique_id"] for row in legacy] == players[:2]

            admitted = cpu.try_claim(
                career, ready[0], draw_files.SheetInputs.for_job(ready[0], settings)
            )
            assert admitted is not None
            # The DB can make work runnable again while the companion still holds the ticket.
            jobs.release(conn, admitted.id, "interrupted", revision=admitted.revision)
            conn.execute("UPDATE jobs SET rank = 0 WHERE id = ?", (admitted.id,))
            assert (
                jobs.queued_jobs(conn, career.id, selection, limit=1, role_models=roles)[
                    0
                ].unique_id
                == coach
            )

            cold = cpu.runnable(career.id, selection, 2, role_models=roles)
            assert [job.unique_id for job in cold] == players[:2]
            resident = cpu.runnable(career.id, selection, 2, **mixed)
            assert [job.unique_id for job in resident] == [assistant, press]
            assert resident == jobs.queued_jobs(
                conn, career.id, selection, limit=2, exclude_people=(coach,), **mixed
            )

            conn.execute("UPDATE jobs SET revision = revision + 1 WHERE id = ?", (resident[0].id,))
            with pytest.raises(jobs.JobGone, match="changed or is no longer queued"):
                cpu.try_claim(
                    career, resident[0], draw_files.SheetInputs.for_job(resident[0], settings)
                )
            cpu.abort(admitted)
            assert cpu.runnable(career.id, selection, 1, **mixed)[0].unique_id == coach


@contextmanager
def _supervised_cpu(world, tmp_path):
    worker, config, _ = world
    db_path = worker.settings.paths.db_path
    clock = tmp_path / "clock"
    clock.write_text("0")
    calls = tmp_path / "mask-calls"
    imports = tmp_path / "unexpected-import"
    # Exercise the real CPU dispatcher, status reporter, subprocess reaping and
    # session locks. Only the clock and the weights are replaced.
    child = """
import os, sys
from pathlib import Path
from types import SimpleNamespace
clock, calls, imports, config = map(Path, sys.argv[1:])
class Sentinel:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'onnxruntime'}:
            imports.write_text(fullname)
            raise AssertionError(fullname)
sys.meta_path.insert(0, Sentinel())
from PIL import Image
from kitshot.runtime import companion, companion_postprocess, companion_server
from kitshot.runtime.companion_server import serve_companion
from kitshot.pipeline.masking import MaskProcessor
def alpha(image):
    with calls.open('a') as stream:
        print(os.getpid(), os.getppid(), os.environ['TEST_MODEL_EPOCH'], file=stream)
    mask = Image.new('L', image.size)
    mask.putpixel((0, 0), 255)
    return mask
# Files let a GPU test stop the actual CPU encoder/finalizer at an ownership boundary.
import time
from kitshot.pipeline import draw_files
def gated(fn):
    def run(*args, **kwargs):
        hold = clock.parent / ("hold-" + fn.__name__)
        if hold.exists():
            (clock.parent / "entered").touch()
            deadline = time.monotonic() + 10
            while hold.exists() and time.monotonic() < deadline:
                time.sleep(0.01)
        return fn(*args, **kwargs)
    return run
for name in ("save_candidate", "save_master", "finalize_master"):
    setattr(draw_files, name, gated(getattr(draw_files, name)))
companion_postprocess.time = SimpleNamespace(monotonic=lambda: float(clock.read_text()))
companion.MaskProcessor = lambda factory: MaskProcessor(lambda _: alpha, lambda _: True)
answer = companion_server._answer
def inject_reply(link, request, future):
    broken = clock.parent / "break-replies"
    if request["method"] == "poll" and broken.exists():
        broken.unlink()
        link.send({"type": "cpu-reply", "session": request["session"], "id": True,
                   "result": None})
    else:
        answer(link, request, future)
companion_server._answer = inject_reply
serve_companion(Path(os.environ['KITSHOT_COMPANION_DB']), config, sys.stdin, sys.stdout)
"""
    env = {**os.environ, "TEST_MODEL_EPOCH": "first"}
    proxy = WorkerProxy(
        [],
        db_path=db_path,
        companion_command=[sys.executable, "-c", child, *map(str, (clock, calls, imports, config))],
        environment=lambda: env,
    )
    proxy._session = "gpu"
    proxy._child = Mock()
    relay_lock = Lock()

    def send(message):
        # The supervisor's GPU stdout reader dispatches one message at a time.
        with relay_lock:
            proxy._relay(message)

    requests = Requests(send, "gpu")
    remote = RemoteCompanion(requests, db_path.parent)
    proxy._send_to = lambda child, cmd, **fields: requests.receive(fields)

    def advance(seconds):
        staged = clock.with_suffix(".next")
        staged.write_text(str(seconds))
        staged.replace(clock)

    with worker_lock(db_path.parent):
        try:
            yield proxy, remote, advance, calls, env
        finally:
            proxy._close_cpu()
    assert not imports.exists()


def _poll_until_retired(proxy, remote):
    for _ in range(5):
        remote.poll()
        if proxy._cpu is None:
            return
    pytest.fail("warmed companion remained alive")


def test_mask_only_idle_retires_and_next_mask_runs_in_cold_session(mask_batch, tmp_path):
    worker, _, _ = mask_batch
    career_id = worker.career.id
    with _supervised_cpu(mask_batch, tmp_path) as (proxy, remote, advance, calls, env):
        assert not remote.poll()["retire_ready"]
        first = proxy._cpu
        advance(1200)
        assert not remote.poll()["retire_ready"] and proxy._cpu is first
        assert remote.admit_mask(career_id)
        remote.drain()
        report = remote.poll()
        assert len(report["published"]) == report["converted"] == 1
        advance(1499)
        assert not remote.poll()["retire_ready"]
        # A new reservation between the reporter's hint and the decisive
        # poll is owned by this session. Cancel releases exactly one ticket.
        advance(1500)
        assert remote.call("admit_mask", career_id=career_id, ticket="hold")
        assert remote.poll()["pending"] == 1 and proxy._cpu is first
        remote.call("cancel_mask", ticket="hold")
        env["TEST_MODEL_EPOCH"] = "replacement"
        _poll_until_retired(proxy, remote)
        assert first.process.returncode == 0 and not proxy._cpu_dead.is_set()
        assert proxy._child.kill.call_count == 0 and not proxy.status().paused
        assert remote._released == 0 and remote._cpu_session is None
        # Teardown polls consume no events and do not create a fresh host.
        proxy._paused = True
        remote.drain()
        assert remote.poll()["released"] == 0 and proxy._cpu is None
        proxy._paused = False
        # Subscribe before any replacement poll. This must wait for real work.
        pending_release = remote.ticket_released()
        assert not pending_release.done()
        second = proxy._cpu
        assert second.requests.session != first.requests.session
        advance(3000)
        assert not remote.poll()["retire_ready"] and proxy._cpu is second
        assert (
            not pending_release.done()
        )  # the cold CPU dispatched the subscription before this poll
        assert remote.admit_mask(career_id)
        remote.drain()
        assert pending_release.result(timeout=5) is None
        assert remote.poll()["converted"] == 1
        assert not remote.poll()["published"]
        initial, replacement = calls.read_text().splitlines()
        for line, host, epoch in (
            (initial, first, "first"),
            (replacement, second, "replacement"),
        ):
            pid, parent, observed = line.split()
            assert observed == epoch
            # A Windows venv launcher can be the interpreter's parent.
            assert int(pid) == host.process.pid or (
                os.name == "nt" and int(parent) == host.process.pid
            )
        assert masks.queued_count(worker.conn, career_id) == 1


def _remote_claim(remote, worker):
    selected = remote.runnable(worker.career.id, JobFilter(), 1)[0]
    job = remote.try_claim(
        worker.career, selected, draw_files.SheetInputs.for_job(selected, worker.settings)
    )
    assert job is not None
    return job


def test_supervised_studio_draw_keeps_cold_companion_past_deadline(world, tmp_path):
    worker, _, _ = world
    with _supervised_cpu(world, tmp_path) as (proxy, remote, advance, calls, _):
        job = _remote_claim(remote, worker)
        child = proxy._cpu
        worker.handoff(job, [], remote, publish=False)
        remote.drain()
        advance(1200)
        first = remote.poll()
        assert len(first["outcomes"]) == first["done"] == 1
        for _ in range(3):
            assert not remote.poll()["retire_ready"]
        assert proxy._cpu is child and child.process.poll() is None and not calls.exists()


@pytest.mark.parametrize("stage", ["save_candidate", "save_master", "finalize_master"])
def test_supervised_mixed_work_cannot_retire_before_writer_and_outcome_settle(
    cutout_world, tmp_path, stage
):
    worker, config, _ = cutout_world
    notices = []
    with _supervised_cpu(cutout_world, tmp_path) as (proxy, remote, advance, calls, _):
        proxy._on_portrait_commit = lambda: notices.append(proxy.status().done)
        first = _remote_claim(remote, worker)
        worker.handoff(first, [], remote)
        remote.drain()
        initial = remote.poll()
        assert len(initial["published"]) == len(initial["outcomes"]) == initial["done"] == 1
        assert len(calls.read_text().splitlines()) == 1
        child = proxy._cpu
        worker.settings = set_overrides(worker.conn, {"picture.background": "studio"}, config)
        second = _remote_claim(remote, worker)
        hold = tmp_path / ("hold-" + stage)
        hold.touch()
        with ThreadPoolExecutor(1) as gpu:
            draw = gpu.submit(worker.handoff, second, [], remote, publish=False)
            try:
                deadline = time.monotonic() + 5
                while not (tmp_path / "entered").exists():
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                advance(301)
                busy = remote.poll()
                assert busy["pending"] == 1 and not busy["retire_ready"] and proxy._cpu is child
            finally:
                hold.unlink()
            draw.result()
        remote.drain()
        finished = remote.poll()
        assert not finished["retire_ready"] and finished["done"] == 2
        assert [item["job"]["id"] for item in finished["outcomes"]] == [second.id]
        observed = list(notices)
        _poll_until_retired(proxy, remote)
        assert child.process.returncode == 0 and proxy.status().done == 2
        assert not remote.poll()["outcomes"] and not remote.poll()["published"]
        assert proxy.status().done == 2 and notices == observed
        assert (
            worker.conn.execute("SELECT count(*) FROM images WHERE is_current=1").fetchone()[0] == 2
        )


@pytest.mark.parametrize("failure", ["eof", "malformed-reply"])
def test_supervised_child_death_recovers_claim_and_fences_previous_gpu_epoch(
    cutout_world, tmp_path, failure
):
    from kitshot.runtime.companion_rpc import CompanionDisconnected

    worker, _, _ = cutout_world
    with _supervised_cpu(cutout_world, tmp_path) as (proxy, remote, advance, _, _):
        worker.handoff(_remote_claim(remote, worker), [], remote)
        remote.drain()
        first = remote.poll()
        assert first["done"] == 1 and len(first["published"]) == 1
        old_cpu = proxy._cpu
        interrupted = _remote_claim(remote, worker)
        advance(301)
        state = remote.poll()
        assert not state["retire_ready"]
        proxy._child.poll.return_value = None
        pending = [
            old_cpu.requests.request("ticket_released", since=state["released"]) for _ in range(3)
        ]
        # A FIFO poll proves the companion has admitted the three subscriptions.
        remote.poll()
        assert all(not future.done() for future in pending)
        if failure == "eof":
            old_cpu.process.kill()
        else:
            (tmp_path / "break-replies").touch()
            pending.append(old_cpu.requests.request("poll"))
        old_cpu._reader.join(5)
        assert not old_cpu._reader.is_alive()
        assert all(isinstance(f.exception(timeout=0), CompanionDisconnected) for f in pending)
        assert proxy._cpu_dead.is_set()
        proxy._child.kill.assert_called_once()
        proxy._companion_failure(time.monotonic() + 2)
        assert old_cpu.process.returncode is not None
        assert not old_cpu._sender.is_alive()
        assert proxy._cpu is None and proxy._cpu_failures == 1
        proxy._session = remote.requests.session = "replacement-gpu"
        proxy._relay({"session": "gpu", "method": "poll", "args": {}, "id": 999})
        assert proxy._cpu is None  # stale GPU request cannot create a CPU session
        new = _remote_claim(remote, worker)
        assert new.id == interrupted.id and new.revision > interrupted.revision
        assert proxy._cpu.requests.session != old_cpu.requests.session
        assert (
            worker.conn.execute(
                "SELECT count(*) FROM images WHERE unique_id=?", (new.unique_id,)
            ).fetchone()[0]
            == 0
        )
        current = proxy._cpu.requests
        subscribed = remote.ticket_released()
        # An obsolete CPU reply may have a matching numeric request ID.
        current.receive({"session": old_cpu.requests.session, "id": current._next, "result": None})
        assert not subscribed.done()
        worker.handoff(new, [], remote)
        remote.drain()
        subscribed.result(timeout=5)
        state = remote.poll()
        assert [item["job"]["id"] for item in state["outcomes"]] == [new.id]
        assert len(state["published"]) == 1 and not state["pack_due"]
        assert not publication.worker_due(worker.conn)
        assert (
            proxy.status().done == 2
            and worker.conn.execute("SELECT count(*) FROM images").fetchone()[0] == 2
        )


def test_cpu_reader_settles_malformed_replies_and_reaps_broken_channel(tmp_path):
    from kitshot.runtime.companion_process import CompanionChild
    from kitshot.runtime.companion_rpc import CompanionDisconnected

    program = """
import json, sqlite3, sys, time
requests = [json.loads(sys.stdin.readline()) for _ in range(6)]
def reply(index, **fields):
    req = requests[index]
    print(json.dumps(dict(type="cpu-reply", session=req["session"], id=req["id"]) | fields),
          flush=True)
reply(0, error_type="ValueError")
reply(1, error_type="ValueError", error="bad", notes=[1])
reply(2, result="foreign", session="foreign")
reply(2, result=None)
reply(2, result="duplicate")
reply(3, error_type="OperationalError", error="busy", sqlite_errorcode=sqlite3.SQLITE_BUSY,
      notes=["retry"])
reply(4, id=True, result=None)
time.sleep(30)
"""
    lost = Event()
    child = CompanionChild([sys.executable, "-c", program], tmp_path / "db", disconnected=lost.set)
    try:
        missing, notes, valid, busy, *pending = [child.requests.request("poll") for _ in range(6)]
        assert lost.wait(5)
        for future in (missing, notes):
            assert isinstance(future.exception(timeout=0), ValueError)
        assert valid.result(timeout=0) is None
        with pytest.raises(sqlite3.OperationalError, match="busy") as caught:
            busy.result(timeout=0)
        assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
        assert caught.value.__notes__ == ["retry"]
        for future in pending:
            assert isinstance(future.exception(timeout=0), CompanionDisconnected)
    finally:
        with pytest.raises(BrokenPipeError):
            child.close(timeout=1)
    assert child.process.returncode is not None
    assert not child._reader.is_alive() and not child._sender.is_alive()


@pytest.mark.parametrize("fail", [False, True])
def test_companion_initialization_reconciliation_transaction(world, monkeypatch, fail):
    from io import StringIO

    from kitshot.core.records import HUMAN_MANAGER_JOB
    from kitshot.persistence import settings as persisted_settings
    from kitshot.pipeline import reclassification
    from kitshot.runtime import companion_server

    worker, config, _ = world
    conn = worker.conn
    manager_uid = NEWGEN + 1
    stale_uid = NEWGEN + 2
    mask_job = next(job for job in worker.runnable(JobFilter()) if job.unique_id == NEWGEN + 3)
    worker.run_job(mask_job, publish=False)
    image_id, master = conn.execute(
        "SELECT id,master_path FROM images WHERE unique_id=? AND is_current=1",
        (mask_job.unique_id,),
    ).fetchone()
    with db.transaction(conn):
        masks.enqueue_new(conn, image_id, master)
        conn.execute("UPDATE image_masks SET status='running' WHERE image_id=?", (image_id,))
    conn.execute(
        "UPDATE players SET is_staff=1, staff_job=? WHERE unique_id=?",
        (HUMAN_MANAGER_JOB, manager_uid),
    )
    conn.execute("DELETE FROM jobs WHERE unique_id=?", (manager_uid,))
    conn.execute("UPDATE jobs SET status='running' WHERE unique_id=?", (stale_uid,))
    publication.mark_pending(conn)
    set_overrides(conn, {"staff.include_human_manager": True}, config)
    calls = []
    recover = masks.recover
    manager = reclassification.reconcile_human_managers
    packs = reclassification.reconcile_facepacks
    baseline = []
    load = persisted_settings.load_settings

    def read_settings(connection=None, defaults_path=None):
        settings = load(connection, defaults_path)
        if connection is not None and connection.in_transaction:
            calls.append(("settings", connection, settings))
        return settings

    monkeypatch.setattr(persisted_settings, "load_settings", read_settings)

    def recover_masks(connection):
        assert connection.in_transaction
        assert (
            connection.execute(
                "SELECT status FROM jobs WHERE unique_id=?", (stale_uid,)
            ).fetchone()[0]
            == "queued"
        )
        baseline.extend(connection.iterdump())
        calls.append(("masks", connection))
        recover(connection)
        assert tuple(
            connection.execute(
                "SELECT status,revision FROM image_masks WHERE image_id=?", (image_id,)
            ).fetchone()
        ) == ("queued", 1)

    def managers(connection, settings):
        assert connection.in_transaction and calls[-2] == ("masks", connection)
        assert calls[-1][0] == "settings"
        assert calls[-1][1] is connection and calls[-1][2] is settings
        assert settings.staff.include_human_manager
        calls.append(("manager", connection, settings))
        manager(connection, settings)

    def facepacks(connection, settings):
        assert connection.in_transaction and calls[-1][0] == "manager"
        assert calls[-1][1] is connection and calls[-1][2] is settings
        calls.append("packs")
        packs(connection, settings)
        if fail:
            raise RuntimeError("injected reconciliation failure")

    monkeypatch.setattr(masks, "recover", recover_masks)
    monkeypatch.setattr(reclassification, "reconcile_human_managers", managers)
    monkeypatch.setattr(reclassification, "reconcile_facepacks", facepacks)
    monkeypatch.setenv(companion_server.SESSION_ENV, "synthetic")
    # Supply EOF without starting the orphan watchdog when intentionally failing startup.
    if fail:
        monkeypatch.setattr(
            companion_server,
            "_read_cpu_requests",
            lambda commands, inbox, stopped, session: inbox.put(None),
        )
    output = StringIO()
    if fail:
        with pytest.raises(RuntimeError, match="injected reconciliation failure"):
            companion_server.serve_companion(worker.settings.paths.db_path, config, [], output)
        assert list(conn.iterdump()) == baseline
    else:
        companion_server.serve_companion(worker.settings.paths.db_path, config, [], output)
        assert (
            conn.execute("SELECT status FROM jobs WHERE unique_id=?", (manager_uid,)).fetchone()[0]
            == "queued"
        )
        assert json.loads(output.getvalue().splitlines()[-1])["type"] == "drained"
    assert [calls[0][0], calls[1][0], calls[2][0], calls[3]] == [
        "masks",
        "settings",
        "manager",
        "packs",
    ]
    assert publication.pending(conn)
    assert tuple(
        conn.execute(
            "SELECT status,revision FROM image_masks WHERE image_id=?", (image_id,)
        ).fetchone()
    ) == (("running", 0) if fail else ("queued", 1))
    with db.transaction(conn):
        assert conn.in_transaction
