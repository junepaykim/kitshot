"""Checked RGB masters can gain an alpha mask independently of diffusion and publishing."""

from __future__ import annotations

from contextlib import closing
from functools import partial
from io import StringIO
from pathlib import Path

import pytest
from factories import player, snapshot
from fakes import FakeRenderer, FakeTagger
from PIL import Image
from support.tagger import TaggerBackend

from kitshot import cli
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db, encode_journal, masks, publication
from kitshot.persistence.settings import load_paths, load_settings, set_overrides
from kitshot.pipeline.custom_portraits import clear_portrait, normalize_picture, set_portrait
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.sync import run_sync
from kitshot.pipeline.worker import Worker
from kitshot.runtime.worker_service import WorkerService


def alpha(image):
    mask = Image.new("L", image.size)
    mask.paste(255, (1, 1, image.width - 1, image.height - 1))
    return mask


@pytest.fixture
def source(conn, config_file):
    settings = load_settings(conn, config_file)
    run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
    data = settings.paths.data_dir
    master = data / "masters" / "example" / "v001.png"
    master.parent.mkdir(parents=True)
    Image.new("RGB", (35, 45), "red").save(master)
    image_id = conn.execute(
        "INSERT INTO images (career_id,unique_id,version,reason,group_name,model,prompt,"
        " negative_prompt,seed,master_path,check_result,is_current,created_at)"
        " VALUES(1,1001,1,'initial','a','example','p','',1,?,'{\"passed\":true}',1,'now')",
        (master.relative_to(data).as_posix(),),
    ).lastrowid
    conn.execute("UPDATE jobs SET status='done'")
    return data, master, image_id


@pytest.mark.parametrize("override", ["generate now", "while FM runs"])
def test_batch_is_explicit_deduplicated_and_masks_without_rendering(
    conn, config_file, source, override
):
    data, master, image_id = source

    def no_generation(*_):
        pytest.fail("A mask-only batch must not load diffusion or the tagger")

    proc = MaskProcessor(lambda _: alpha, lambda _: True)
    svc = WorkerService(
        data / "facegen.db",
        defaults_path=config_file,
        conn=conn,
        kits=load_kits(),
        renderer_factory=no_generation,
        tagger_factory=no_generation,
        mask_processor=proc,
        models_ready=no_generation,
        fm_check=lambda: True,
    )
    status = lambda: masks.batch_status(conn, 1, masks.MODEL, data)
    assert svc.step() > 0 and status().eligible == 1
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 0
    svc.pause()
    assert svc.step() > 0 and status().queued == 1
    svc.resume()
    assert svc.step() > 0 and status().queued == 1 and svc.status().reason == "fm_running"
    assert not proc.loaded
    # Even with FM open and inference held back, the RGB copy was published on the CPU.
    dest = conn.execute("SELECT published_path FROM images WHERE id=?", (image_id,)).fetchone()[0]
    with Image.open(Path(dest)) as plain:
        assert plain.mode == "RGB"
    if override == "generate now":
        assert svc.generate_now()
    else:
        set_overrides(conn, {"schedule.generate_while_fm_running": True}, config_file)
    assert svc.step() == 0 and status().done == 1
    mask = data / masks.mask_path(conn, image_id, master.relative_to(data).as_posix(), masks.MODEL)
    with Image.open(mask) as im:
        assert im.mode == "L" and im.size == (35, 45) and im.getextrema() == (0, 255)
    with Image.open(master) as im:
        assert im.mode == "RGB" and im.getpixel((0, 0)) == (255, 0, 0)
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 0
    mask.unlink()
    assert status().eligible == 1 and status().done == 0
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1


def test_generate_now_for_previous_career_cannot_process_active_careers_mask(
    conn, config_file, source
):
    data, _, _ = source
    settings = load_settings(conn, config_file)
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    first = run_sync(
        conn, snapshot(career="two", file_name="two.fm"), settings, save_file="two.fm", save_mtime=1
    ).career.id
    masker = MaskProcessor(lambda _: alpha, lambda _: True)
    service = WorkerService(
        settings.paths.db_path,
        defaults_path=config_file,
        conn=conn,
        kits=load_kits(),
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        mask_processor=masker,
        fm_check=lambda: True,
    )
    assert service.generate_now(first)
    active = run_sync(
        conn, snapshot([player(1001)]), settings, save_file="career.fm", save_mtime=2
    ).career.id
    assert active == 1 and active != first

    assert service.step() > 0
    assert service.status().reason == "fm_running" and not service.status().generate_now
    assert masks.batch_status(conn, active, masks.MODEL, data).queued == 1
    assert not masker.loaded
    assert service.generate_now(active)
    assert service.step() == 0
    assert masks.batch_status(conn, active, masks.MODEL, data).done == 1


def test_interrupt_resume_and_pick_during_mask_never_attaches_to_another_source(conn, source):
    data, master, image_id = source
    masks.enqueue_batch(conn, 1, masks.MODEL, data)
    old = masks.claim(conn, 1)
    masks.recover(conn)
    task = masks.claim(conn, 1)
    assert old.revision < task.revision
    picked = master.with_name("v001-pick-a0c1.png")
    Image.new("RGB", (35, 45), "blue").save(picked)

    def pick_during_inference(image):
        conn.execute(
            "UPDATE images SET master_path=? WHERE id=?",
            (picked.relative_to(data).as_posix(), image_id),
        )
        return alpha(image)

    proc = MaskProcessor(lambda _: pick_during_inference, lambda _: True)
    proc.process(conn, 1, data, task, lambda: True, lambda *_: None)
    assert masks.batch_status(conn, 1, masks.MODEL, data) == masks.MaskBatchStatus(1, 0, 0, 0, 0)
    assert not conn.execute("SELECT * FROM image_masks").fetchall()


def test_custom_portrait_defers_the_ai_mask_even_if_registered_during_inference(
    conn, config_file, source, monkeypatch
):
    settings = load_settings(conn, config_file)
    data, master, image_id = source
    png = normalize_picture(master.read_bytes())
    batch = masks._batch

    def register_before_enqueue(*args):
        candidates = batch(*args)
        set_portrait(conn, settings, 1, 1001, png)
        return candidates

    with monkeypatch.context() as patcher:
        patcher.setattr(masks, "_batch", register_before_enqueue)
        assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 0
    clear_portrait(conn, settings, 1, 1001)
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    stale = masks.claim(conn, 1, image_id)
    assert stale

    def register_during_inference(image):
        set_portrait(conn, settings, 1, 1001, png)
        return alpha(image)

    proc = MaskProcessor(lambda _: register_during_inference)
    proc.process(conn, 1, data, stale, lambda: True, lambda *_: None)
    assert not masks.has_work(conn, 1) and masks.queued_count(conn, 1) == 0
    assert masks.claim(conn, 1, image_id) is None
    assert masks.batch_status(conn, 1, masks.MODEL, data) == masks.MaskBatchStatus(0, 0, 0, 0, 0)
    assert not (data / "masks").exists()

    clear_portrait(conn, settings, 1, 1001)
    assert masks.has_work(conn, 1) and masks.queued_count(conn, 1) == 1
    assert not masks.is_running(conn, stale)
    task = masks.claim(conn, 1)
    assert task and task.revision > stale.revision
    proc = MaskProcessor(lambda _: alpha)
    proc.process(conn, 1, data, task, lambda: True, lambda *_: None)
    assert masks.batch_status(conn, 1, masks.MODEL, data).done == 1


def test_missing_or_failed_mask_does_not_enqueue_a_redraw(conn, source):
    data, _, _ = source
    masks.enqueue_batch(conn, 1, masks.MODEL, data)
    proc = MaskProcessor(lambda _: lambda im: Image.new("L", im.size, 255), lambda _: True)
    proc.process(conn, 1, data, masks.claim(conn, 1), lambda: True, lambda *_: None)
    assert masks.batch_status(conn, 1, masks.MODEL, data) == masks.MaskBatchStatus(1, 0, 0, 0, 1)
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    assert not conn.execute("SELECT id FROM jobs WHERE status='queued'").fetchall()


def test_standalone_mask_requests_publication_from_sync(conn, source):
    data, _, _ = source
    publication.finish(conn)
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    task = masks.claim(conn, 1)
    assert task is not None
    proc = MaskProcessor(lambda _: alpha)
    assert proc.process(conn, 1, data, task, lambda: True, lambda *_: None)
    assert publication.pending(conn)
    assert publication.worker_generation(conn, 1) is None


def test_mask_registers_and_commits_under_symlinked_parent(conn, source, tmp_path_factory):
    data, master, image_id = source
    link = tmp_path_factory.mktemp("linked-mask") / "workspace"
    try:
        link.symlink_to(data.parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"Cannot create test link: {exc}")
    linked_data = link / data.name
    assert masks.enqueue_batch(conn, 1, masks.MODEL, linked_data) == 1
    task = masks.claim(conn, 1, image_id)
    assert task is not None

    def before_commit():
        assert encode_journal.pending(linked_data)
        return False

    processor = MaskProcessor(lambda _: alpha)
    assert processor.process(conn, 1, linked_data, task, before_commit, lambda *_: None)
    assert not encode_journal.pending(linked_data)
    name = masks.mask_path(conn, image_id, master.relative_to(data).as_posix(), masks.MODEL)
    with Image.open(data / name) as matte:
        assert matte.mode == "L" and matte.getextrema() == (0, 255)


@pytest.mark.parametrize("available", [False, True])
def test_new_passed_portrait_masks_only_when_requested_and_installed(
    conn, config_file, available, tmp_path, monkeypatch
):
    settings = set_overrides(
        conn, {"picture.background": "cutout", "render.tagger_keep_on_gpu": True}, config_file
    )
    run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
    tagger = TaggerBackend(monkeypatch, tmp_path)
    tagger_devices_during_mask = []

    claim = masks.claim

    def claim_with_tagger_offloaded(conn, career_id, image_id=None):
        assert tagger.device == "cpu"
        return claim(conn, career_id, image_id)

    monkeypatch.setattr(masks, "claim", claim_with_tagger_offloaded)

    def make_mask(image):
        tagger_devices_during_mask.append(tagger.device)
        return alpha(image)

    proc = MaskProcessor(lambda _: make_mask, lambda _: available)
    service = WorkerService(
        settings.paths.db_path,
        defaults_path=config_file,
        conn=conn,
        kits=load_kits(),
        renderer_factory=FakeRenderer,
        tagger_factory=tagger.load,
        mask_processor=proc,
        models_ready=lambda _: True,
        fm_check=lambda: False,
    )
    for completed in (1, 2):
        assert service.step() == 0
        status = masks.batch_status(conn, 1, masks.MODEL, settings.paths.data_dir)
        assert status.done == (completed if available else 0)
    assert tagger_devices_during_mask == (["cpu", "cpu"] if available else [])
    # Between inline cutouts, QC for the second portrait restores GPU residency.
    expected_moves = ["cpu", "cuda", "cpu", "cuda", "cpu"] if available else ["cpu", "cuda", "cpu"]
    assert tagger.moves == expected_moves
    if not available:
        proc._available = lambda _: True
        assert service.step() > 0 and not tagger_devices_during_mask


def test_restoring_a_master_does_not_revive_a_superseded_batch(conn, source):
    data, original, image_id = source
    name = original.relative_to(data).as_posix()
    assert masks.enqueue_batch(conn, 1, masks.MODEL, data) == 1
    conn.execute("UPDATE images SET master_path='masters/picked.png' WHERE id=?", (image_id,))
    conn.execute("UPDATE images SET master_path=? WHERE id=?", (name, image_id))
    assert not masks.has_work(conn, 1)
    assert masks.batch_status(conn, 1, masks.MODEL, data).eligible == 1


def test_cli_run_no_publish_saves_the_cutout_without_queuing_either_publisher(
    config_file, monkeypatch
):
    paths = load_paths(config_file)
    processor = MaskProcessor(lambda _: alpha, lambda _: True)
    with closing(db.connect(paths.db_path)) as conn:
        settings = set_overrides(conn, {"picture.background": "cutout"}, config_file)
        career = run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm").career
        publication.finish(conn)
        monkeypatch.setattr(cli, "Worker", partial(Worker, mask_processor=processor))
        output = StringIO()
        code = cli.main(
            ["--config", str(config_file), "run", "--now", "--no-publish"],
            gpu=cli.Gpu(renderer=FakeRenderer, tagger=FakeTagger, fm_check=lambda: False),
            out=output,
        )
        assert code == 0 and "Done        1 pictures" in output.getvalue(), output.getvalue()
        assert not processor.loaded
        mask_path = conn.execute(
            "SELECT mask_path FROM image_masks WHERE status='done'"
        ).fetchone()[0]
        with Image.open(paths.data_dir / mask_path) as saved:
            assert saved.mode == "L" and saved.getextrema() == (0, 255)
        assert masks.batch_status(conn, career.id, masks.MODEL, paths.data_dir).done == 1
        assert not publication.pending(conn)
        assert publication.worker_generation(conn, career.id) is None
