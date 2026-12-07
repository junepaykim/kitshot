"""Drive the retention journal through real WAL commits, competing edits and interrupted unlinks."""

import errno
import hashlib
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import pytest

from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.persistence import db, publication, retention_queue
from kitshot.persistence.retention import reconcile_retention, stamp_image
from kitshot.persistence.retention_owners import promote_owner
from kitshot.pipeline import pack_plan, picture_history
from kitshot.pipeline import retention_cleanup as cleanup
from kitshot.pipeline.manual_common import ManualError
from kitshot.platform.retention_locks import retention_slot

START = 100


@dataclass
class Store:
    worker: sqlite3.Connection
    other: sqlite3.Connection
    root: Path
    now: int = START + RETENTION_GRACE_SECONDS

    def run(self) -> int:
        return cleanup.run_due_batch(self.worker, self.root, clock=lambda: self.now)

    def job(self, image_id: int = 1) -> sqlite3.Row | None:
        return retention_queue.entry(self.other, image_id)

    def original(self, version: int = 1) -> Path:
        return self.root / f"masters/career/7/v{version:03}.png"

    def state(self, image_id: int = 1) -> str | None:
        row = self.other.execute(
            "SELECT storage_state FROM images WHERE id=?", (image_id,)
        ).fetchone()
        return row[0] if row else None

    def total(self) -> int:
        return self.other.execute(
            "SELECT deleted_versions FROM portrait_cleanup_totals"
        ).fetchone()[0]


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "synthetic.db"
    with closing(db.connect(path)) as worker, closing(db.connect(path)) as other:
        result = Store(worker, other, tmp_path)
        with db.transaction(other):
            other.execute(
                "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
                " VALUES(1,'career','career','x','0','0')"
            )
            other.execute(
                "INSERT INTO players(career_id,unique_id,name,ca,age,is_newgen,in_scope,at_my_club,"
                " in_my_league,in_continental,academy) VALUES(1,7,'Test',1,25,1,1,0,0,0,0)"
            )
            other.execute(
                "INSERT INTO portrait_retention_owners(id,career_id,unique_id,last_apply_seq)"
                " VALUES(1,1,7,3)"
            )
            for v in (1, 2, 3):
                original = result.original(v)
                original.parent.mkdir(parents=True, exist_ok=True)
                original.write_bytes(f"original {v}".encode())
                other.execute(
                    "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
                    " prompt,negative_prompt,seed,created_at,master_path,apply_seq,is_current,check_result) "
                    """VALUES(1,7,1,?,'initial','a','m','p','n',0,'0',?,?,?,'{"passed":true}')""",
                    (v, original.relative_to(tmp_path).as_posix(), v, v == 3),
                )
            reconcile_retention(other, 1, changed=(1, 2, 3), now=START)
        yield result


def test_due_grace_and_foreground_transaction_visibility(store):
    store.now -= 1
    with db.transaction(store.other):
        reconcile_retention(store.other, 1, changed=[1], now=START + 600)
    assert store.job()["scheduled_at"] == store.now + 1
    assert store.run() == 0
    with db.transaction(store.other, rollback=True):
        store.other.execute("UPDATE images SET held='studio' WHERE id=1")
        reconcile_retention(store.other, 1, changed=[1])
        assert store.job() is None
        assert retention_queue.entry(store.worker, 1) is not None
    assert store.job()
    with db.transaction(store.other):
        store.other.execute("UPDATE images SET held='studio' WHERE id=1")
        reconcile_retention(store.other, 1, changed=[1])
    assert retention_queue.entry(store.worker, 1) is None
    with db.transaction(store.other):
        store.other.execute("UPDATE images SET held=NULL WHERE id=1")
        reconcile_retention(store.other, 1, changed=[1], now=START + 10)
        assert retention_queue.entry(store.worker, 1) is None
    store.now += 11
    assert store.run() == 1
    assert store.state() is None and not store.original().exists()
    assert store.original(2).is_file() and store.original(3).is_file()
    assert store.total() == 1 and store.run() == 0


@pytest.mark.parametrize(
    "edit",
    [
        "lock",
        "reselect",
        "restore",
        "review",
        "promotion",
        "manager",
        "studio",
        "legacy",
        "select_away_again",
        "revision",
    ],
)
def test_edit_immediately_before_cutover(store, monkeypatch, edit, config_file):
    from kitshot.persistence.settings import load_settings

    if edit == "review":
        # The due version is a never-applied rejected drawing. A no-pixel failure
        # can put it back on Review without changing the image at all.
        store.original().rename(store.original().with_name("v001-rejected.png"))
        store.other.execute(
            "UPDATE images SET apply_seq=NULL, master_path=replace(master_path,'.png',"
            " '-rejected.png') WHERE id=1"
        )
    existing = cleanup.retention_paths.identify_paths

    def race(*args, **kwargs):
        remaining = existing(*args, **kwargs)
        c = store.other
        assert store.state() == "full" and store.job()["phase"] == "preparing"
        path = c.execute("SELECT master_path FROM images WHERE id=1").fetchone()[0]
        assert (store.root / path).read_bytes() == b"original 1"
        if edit == "restore":
            from dataclasses import replace

            settings = load_settings(c, defaults_path=config_file)
            settings = replace(settings, paths=replace(settings.paths, data_dir=store.root))
            monkeypatch.setattr(picture_history, "publish_pack", lambda *a, **kw: None)
            picture_history.restore_picture(c, 1, "career", 7, 1, settings)
        else:
            with db.transaction(c):
                if edit == "lock":
                    c.execute("INSERT INTO portrait_locks VALUES(1,7,1,'now')")
                elif edit in {"reselect", "select_away_again"}:
                    c.execute("UPDATE images SET is_current=0 WHERE is_current=1")
                    c.execute("UPDATE images SET is_current=1 WHERE id=1")
                    stamp_image(c, 1, 1)
                    reconcile_retention(c, 1, changed=[1])
                    if edit == "select_away_again":
                        for i in (2, 3):
                            c.execute("UPDATE images SET is_current=0 WHERE is_current=1")
                            c.execute("UPDATE images SET is_current=1 WHERE id=?", (i,))
                            stamp_image(c, 1, i)
                        reconcile_retention(c, 1, changed=[1])
                elif edit == "review":
                    c.execute(
                        "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
                        " reason,created_at,updated_at) VALUES(1,7,'initial','a',0,0,'failed','x','0','0')"
                    )
                elif edit == "promotion":
                    # The executor independently observes the tier ahead of bulk reclassification.
                    c.execute("UPDATE portrait_retention_owners SET is_archive_tier=1 WHERE id=1")
                elif edit == "manager":
                    c.execute("UPDATE portrait_retention_owners SET was_human_manager=1 WHERE id=1")
                elif edit == "studio":
                    c.execute("UPDATE images SET held='studio' WHERE id=1")
                elif edit == "legacy":
                    c.execute("UPDATE images SET legacy_hold=1 WHERE id=1")
                else:
                    c.execute("UPDATE images SET seed=123 WHERE id=1")
        return remaining

    monkeypatch.setattr(cleanup.retention_paths, "identify_paths", race)
    assert store.run() == 1
    assert store.state() == "full" and store.total() == 0
    if edit in {"promotion", "select_away_again", "revision"}:
        job = store.job()
        assert job["phase"] == "waiting" and job["token"] is None
        assert job["scheduled_at"] == store.now + RETENTION_GRACE_SECONDS
        assert job["action"] == ("archive_version" if edit == "promotion" else "delete_version")
    else:
        assert store.job() is None


def test_archive_promotion_cannot_detach_an_undecodable_original(store):
    with db.transaction(store.other):
        promote_owner(store.other, 1)
    store.now = store.job()["scheduled_at"]
    deadline = store.job()["eligible_at"]
    assert store.run() == 1
    assert store.job()["action"] == "archive_version" and store.job()["phase"] == "waiting"
    assert store.job()["eligible_at"] == deadline and store.job()["scheduled_at"] > store.now
    assert store.original().is_file() and store.state() == "full"
    assert store.job()["last_error"] and store.job()["attempts"] == 1
    assert store.run() == store.total() == 0


@pytest.mark.parametrize(
    "busy",
    [
        "worker",
        "reserved",
        "mask",
        "pending",
        "worker_publish",
        "media_repair",
        "manual_encoder",
        "publisher",
    ],
)
def test_competing_work_at_final_gate(store, busy, monkeypatch):
    from contextlib import ExitStack

    from kitshot.persistence.image_store import manual_encode_lock
    from kitshot.platform.locking import file_lock

    original = cleanup.retention_paths.identify_paths
    with ExitStack() as stack:

        def prepare(*a, **kw):
            found = original(*a, **kw)
            c = store.other
            if busy == "manual_encoder":
                stack.enter_context(manual_encode_lock(store.root, None))
            elif busy == "publisher":
                stack.enter_context(file_lock(store.root / "publish.lock"))
            else:
                with db.transaction(c):
                    if busy in ("worker", "reserved"):
                        c.execute(
                            "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
                            "reason,created_at,updated_at,reserved_portrait_version)"
                            " VALUES(1,7,'initial','a',0,0,?,'x','0','0',1)",
                            ("running" if busy == "worker" else "queued",),
                        )
                    elif busy == "mask":
                        c.execute(
                            "INSERT INTO image_masks(image_id,master_path,model,status)"
                            " SELECT id, master_path,'test','running' FROM images WHERE id=1"
                        )
                    elif busy == "pending":
                        publication.mark_pending(c)
                    elif busy == "worker_publish":
                        publication.mark_worker_due(c, 1)
                    else:
                        c.execute("INSERT INTO journalist_pack_repairs VALUES(1,17,7,1)")
            return found

        monkeypatch.setattr(cleanup.retention_paths, "identify_paths", prepare)
        store.run()
    assert store.original().is_file() and store.state() == "full"
    assert store.job()["attempts"] == 1 and store.job()["scheduled_at"] > store.now


def test_stale_token_and_expired_lease(store, monkeypatch):
    original = cleanup.retention_paths.identify_paths
    seen = []

    def expire(*a, **kw):
        prepared = original(*a, **kw)
        seen.append(store.job()["token"])
        store.now += cleanup.LEASE_SECONDS
        return prepared

    with monkeypatch.context() as m:
        m.setattr(cleanup.retention_paths, "identify_paths", expire)
        store.run()
    assert store.original().is_file() and store.state() == "full"
    old = store.job()
    with db.transaction(store.worker):
        new = cleanup._claim(store.worker, 1, store.now)
    assert new["token"] != old["token"] == seen[0]
    with db.transaction(store.worker):
        assert cleanup._commit(store.worker, old, [], store.now) is None
    assert store.original().is_file() and store.job()["token"] == new["token"]
    store.now += cleanup.LEASE_SECONDS
    store.run()
    assert store.total() == 1 and not store.original().exists()


def test_slot_collision_leaves_unrelated_due_work_runnable(store):
    store.other.execute("UPDATE images SET apply_seq=NULL WHERE id=2")
    store.other.execute("UPDATE images SET apply_seq=NULL WHERE id=1")
    with db.transaction(store.other):
        reconcile_retention(store.other, 1, changed=(1, 2), now=START)
    with retention_slot(store.root, 65):
        assert store.run() == 2
        assert store.job()["phase"] == "waiting" and store.job()["scheduled_at"] > store.now
        assert store.original().is_file() and not store.original(2).exists()
    store.now = store.job()["scheduled_at"]
    store.run()
    assert store.total() == 2


class Interrupted(BaseException):
    """Model a stopped process. Bypass normal per-item error handling."""


@pytest.mark.parametrize(
    "boundary",
    [
        "before_claim_commit",
        "after_claim_commit",
        "before_cutover",
        "before_cutover_commit",
        "after_cutover_commit",
        "after_unlink",
        "before_ack_commit",
    ],
)
def test_restart_at_each_commit_and_unlink_boundary(store, monkeypatch, boundary):
    def stop(*args, **kwargs):
        raise Interrupted

    with monkeypatch.context() as m:
        if boundary == "before_claim_commit":
            original = cleanup._claim

            def claim(*a, **kw):
                original(*a, **kw)
                stop()

            m.setattr(cleanup, "_claim", claim)
        elif boundary == "after_claim_commit":
            m.setattr(cleanup.retention_paths, "identify_paths", stop)
        elif boundary == "before_cutover":
            m.setattr(cleanup, "_commit", stop)
        elif boundary == "before_cutover_commit":
            original = retention_queue.detach

            def detach(*a, **kw):
                original(*a, **kw)
                stop()

            m.setattr(retention_queue, "detach", detach)
        elif boundary == "after_cutover_commit":
            m.setattr(cleanup, "_sweep", stop)
        elif boundary == "after_unlink":
            original = cleanup.retention_paths.sweep_path

            def unlink(*a, **kw):
                original(*a, **kw)
                stop()
                return 0

            m.setattr(cleanup.retention_paths, "sweep_path", unlink)
        else:
            m.setattr(retention_queue, "coalesce_owner", stop)
        with pytest.raises(Interrupted):
            store.run()
    before = (
        boundary.startswith("before_")
        and boundary != "before_ack_commit"
        or boundary == "after_claim_commit"
    )
    assert store.state() == ("full" if before else "purged")
    assert store.original().is_file() == (before or boundary == "after_cutover_commit")
    assert store.total() == 0
    store.now = store.job()["scheduled_at"]
    with closing(db.connect(store.root / "synthetic.db")) as restarted:
        assert cleanup.run_due_batch(restarted, store.root, clock=lambda: store.now) == 1
    assert store.job() is None and store.total() == 1 and store.state() is None
    assert not store.original().exists() and store.original(2).is_file()


def test_partial_sweep_repeated_windows_failure_and_replacement(store, monkeypatch):
    crop = store.original().with_name("v001-reference.webp")
    crop.write_bytes(b"original crop")
    store.other.execute(
        "UPDATE images SET render=? WHERE id=1",
        (json.dumps({"reference": {"crop": crop.relative_to(store.root).as_posix()}}),),
    )
    original = cleanup.retention_paths.sweep_path
    calls = []

    def share_violation(conn, root, image_id, token, entry, **kwargs):
        calls.append(entry)
        if len(calls) >= 2:
            exc = PermissionError(errno.EACCES, "file is in use")
            exc.winerror = 32
            raise exc
        return original(conn, root, image_id, token, entry, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(cleanup.retention_paths, "sweep_path", share_violation)
        store.run()
        remaining = json.loads(store.job()["manifest"])["remaining"]
        assert len(remaining) == 1 and calls[1] == remaining[0]
        assert store.state() == "purged" and store.total() == 0
        for n in range(1, 13):
            assert store.job()["attempts"] == n and "PermissionError" in store.job()["last_error"]
            assert store.job()["scheduled_at"] == store.now + min(3600, 5 * 2 ** (n - 1))
            assert store.run() == 0
            store.now = store.job()["scheduled_at"]
            store.run()
    # An unrelated replacement at the old name must survive a retry. The inode,
    # size and mtime captured before cutover identify the actual detached bytes.
    survivor = crop if crop.exists() else store.original()
    new = survivor.with_suffix(".new")
    new.write_bytes(b"replacement")
    new.replace(survivor)
    store.now = store.job()["scheduled_at"]
    store.run()
    assert survivor.read_bytes() == b"replacement" and store.total() == 1 and store.job() is None


@pytest.mark.parametrize("edit", ["restore", "lock", "review", "promotion"])
def test_foreground_after_detach_cannot_revive_version(store, monkeypatch, edit, config_file):
    from kitshot.persistence.settings import load_settings

    sweep = cleanup._sweep

    def intervene(*args):
        assert store.state() == "purged" and store.original().is_file()
        c = store.other
        if edit == "restore":
            with pytest.raises(ManualError, match="no picture"):
                picture_history.restore_picture(
                    c, 1, "career", 7, 1, load_settings(c, defaults_path=config_file)
                )
        elif edit == "lock":
            with pytest.raises(ManualError, match="selected portrait has changed"):
                picture_history.lock_portrait(
                    c, 1, 7, 1, load_settings(c, defaults_path=config_file)
                )
        elif edit == "review":
            with db.transaction(c):
                c.execute(
                    "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
                    "reason,created_at,updated_at) VALUES(1,7,'initial','a',0,0,'failed','x','0','0')"
                )
                reconcile_retention(c, 1, changed=[1])
        else:
            with db.transaction(c):
                promote_owner(c, 1)
        sweep(*args)

    monkeypatch.setattr(cleanup, "_sweep", intervene)
    store.run()
    assert store.total() == 1 and not store.original().exists() and store.original(3).is_file()


@pytest.mark.parametrize(
    "guard", ["lock", "press", "journalist", "reservation", "mask", "publish", "queue"]
)
def test_tombstone_coalescing_preserves_references_id_floor_and_withdrawal(store, guard):
    c = store.other
    c.execute("DELETE FROM portrait_cleanup")
    c.execute("UPDATE images SET storage_state='purged',master_path=NULL,is_current=0")
    for v in (1, 2, 3):
        store.original(v).unlink()
    if guard == "lock":
        c.execute("INSERT INTO portrait_locks VALUES(1,7,1,'now')")
    elif guard in ("press", "journalist"):
        table = "press_officer_pack_repairs" if guard == "press" else "journalist_pack_repairs"
        c.execute(f"INSERT INTO {table} VALUES(1,9,7,1)")
    elif guard == "reservation":
        c.execute(
            "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
            "reason,created_at,updated_at,reserved_portrait_version)"
            " VALUES(1,7,'initial','a',0,0,'queued','x','0','0',1)"
        )
    elif guard == "mask":
        c.execute(
            "INSERT INTO image_masks(image_id,master_path,model,status) VALUES(1,'source','m','done')"
        )
    elif guard == "queue":
        c.execute(
            "INSERT INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at)"
            " VALUES(1,'delete_version','sweeping',0,0)"
        )
    else:
        publication.mark_pending(c)
    with db.transaction(c):
        reconcile_retention(c, 1)
    assert store.state(1) == "purged" and store.state(3) == "purged"
    assert store.state(2) == ("purged" if guard == "publish" else None)
    with db.transaction(c):
        for table in (
            "portrait_locks",
            "press_officer_pack_repairs",
            "journalist_pack_repairs",
            "jobs",
            "image_masks",
            "portrait_cleanup",
        ):
            c.execute(f"DELETE FROM {table}")
        publication.finish(c)
        reconcile_retention(c, 1)
    assert list(map(tuple, c.execute("SELECT id,unique_id FROM images"))) == [(3, 7)]
    folder = store.root / "fm" / "graphics" / "kitshot" / "career"
    folder.mkdir(parents=True)
    png = folder / "7.png"
    png.write_bytes(b"published copy")
    plan = pack_plan._plan(c, 1, folder, store.root / "fm", {}, store.root, False, "studio")
    assert plan.kept == ((3, 7, None),) and png.read_bytes() == b"published copy"


@pytest.mark.parametrize("phase", ["preparing", "sweeping"])
def test_damaged_manifest_retries_without_blocking_next_version(store, phase):
    c = store.other
    with db.transaction(c):
        c.execute("UPDATE images SET apply_seq=NULL WHERE id IN (1,2)")
        reconcile_retention(c, 1, changed=[1, 2], now=START)
        c.execute(
            """UPDATE portrait_cleanup SET phase=?,token='old',manifest='{"protocol":"delete-v1"}'
                     WHERE image_id=1""",
            (phase,),
        )
    assert store.run() == 2
    assert store.job()["token"] == "old" and store.job()["attempts"] == 1
    assert store.original().is_file() and not store.original(2).is_file()
    assert store.total() == 1


def test_full_disk_before_cutover_rolls_back_and_retries_only_that_image(store, monkeypatch):
    with db.transaction(store.other):
        store.other.execute("UPDATE images SET apply_seq=NULL WHERE id IN (1,2)")
        reconcile_retention(store.other, 1, changed=[1, 2], now=START)
    detach = retention_queue.detach

    def disk_full(conn, row, *args):
        detach(conn, row, *args)
        if row["id"] == 1:
            raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as patch:
        patch.setattr(retention_queue, "detach", disk_full)
        assert store.run() == 2
    job = store.job()
    assert store.state() == "full" and job["attempts"] == 1 and job["phase"] == "preparing"
    assert store.original().is_file() and "No space" in job["last_error"]
    assert not store.original(2).is_file() and store.total() == 1
    store.now = job["scheduled_at"]
    store.run()
    assert store.total() == 2 and store.job() is None


def test_large_sweep_yields_slot_and_checkpoints_remaining_paths(store):
    folder = store.original().with_name("v001-candidates")
    folder.mkdir()
    candidates = []
    for i in range(cleanup.SWEEP_CHUNK + 2):
        candidate = folder / f"a0c{i}-{i}.webp"
        candidate.write_bytes(b"candidate")
        candidates.append(
            {
                "attempt": 0,
                "index": i,
                "seed": i,
                "path": candidate.relative_to(store.root).as_posix(),
            }
        )
    store.other.execute(
        "UPDATE images SET check_result=? WHERE id=1",
        (json.dumps({"passed": True, "candidates": candidates}),),
    )
    store.run()
    job = store.job()
    assert job["phase"] == "sweeping" and json.loads(job["manifest"])["remaining"]
    assert store.state() == "purged" and store.total() == 0
    with retention_slot(store.root, 1):
        assert store.original(2).is_file()
    store.run()
    assert store.job() is None and store.total() == 1 and not store.original().exists()


def test_terminal_encoder_reservation_released_only_at_cutover(store):
    store.other.execute(
        "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
        "reason,created_at,updated_at,reserved_portrait_version)"
        " VALUES(1,7,'initial','a',0,0,'done','x','0','0',1)"
    )
    store.run()
    assert store.job() is None and store.total() == 1
    assert tuple(
        store.other.execute("SELECT status,reserved_portrait_version FROM jobs").fetchone()
    ) == ("done", None)
    assert (
        store.other.execute(
            "SELECT last_version FROM portrait_version_floor WHERE folder_uid=7"
        ).fetchone()[0]
        >= 1
    )


def test_slot_is_never_taken_inside_a_callers_transaction(store):
    with db.transaction(store.worker), pytest.raises(RuntimeError, match="outside a transaction"):
        store.run()
    assert store.job()["phase"] == "waiting"
    assert not (store.root / "locks").exists()


@pytest.fixture
def archive_store(store):
    from PIL import Image

    from kitshot.persistence.image_store import save_png

    raster = Image.new("RGB", (63, 79), "#cc8844")
    save_png(store.original(), raster, {"model": "m", "prompt": "p", "negative": "n", "seed": 0})
    folder = store.original().with_name("v001-candidates")
    folder.mkdir()
    candidate = folder / "a0c0-0.webp"
    raster.save(candidate, format="WEBP", quality=90)
    chosen = {"attempt": 0, "index": 0, "seed": 0}
    check = {
        "passed": True,
        "chosen": chosen,
        "candidates": [
            {**chosen, "passed": True, "path": candidate.relative_to(store.root).as_posix()}
        ],
    }
    with db.transaction(store.other):
        store.other.execute("UPDATE images SET check_result=? WHERE id=1", (json.dumps(check),))
        promote_owner(store.other, 1)
    store.now = store.job()["scheduled_at"]
    return store, candidate


@pytest.mark.parametrize("boundary", ["partial", "verified", "installed", "sweeping"])
def test_archive_restart_recovers_only_its_own_stream(archive_store, monkeypatch, boundary):
    from kitshot.pipeline import archive_encoding, retention_archive

    store, candidate = archive_store
    original_bytes = store.original().read_bytes()
    folder = store.root / "archives/career/1"
    folder.mkdir(parents=True)
    unrelated = folder / ("1-" + "a" * 32 + ".webp")
    unrelated.write_bytes(b"other claim")
    with monkeypatch.context() as patch:

        def crash(*args, **kwargs):
            raise Interrupted

        if boundary == "partial":

            def write(temp, *args, **kwargs):
                temp.write_bytes(b"incomplete RIFF")
                crash()

            patch.setattr(archive_encoding, "write_archive", write)
        elif boundary == "verified":
            patch.setattr(retention_archive.os, "replace", crash)
        else:
            patch.setattr(cleanup, "_commit" if boundary == "installed" else "_sweep", crash)
        with pytest.raises(Interrupted):
            store.run()
    job = store.job()
    journal = json.loads(job["manifest"])
    assert store.original().read_bytes() == original_bytes and candidate.is_file()
    assert store.state() == ("archived" if boundary == "sweeping" else "full")
    assert (store.root / journal["temp_path"]).is_file() == (boundary in ("partial", "verified"))
    assert (store.root / journal["archive_path"]).is_file() == (
        boundary in ("installed", "sweeping")
    )
    store.now = job["scheduled_at"]
    if boundary != "partial":
        monkeypatch.setattr(
            archive_encoding, "write_archive", lambda *a, **k: pytest.fail("re-encoded")
        )
    with closing(db.connect(store.root / "synthetic.db")) as restarted:
        cleanup.run_due_batch(restarted, store.root, clock=lambda: store.now)
    archived = store.other.execute("SELECT * FROM images WHERE id=1").fetchone()
    assert archived["storage_state"] == "archived" and archived["master_path"] is None
    assert (job["token"] in archived["archive_path"]) == (boundary != "partial")
    webp = (store.root / archived["archive_path"]).read_bytes()
    assert json.loads(archived["render"])["archive"] == {
        "background": "studio",
        "quality": 94,
        "reused": False,
        "width": 63,
        "height": 79,
        "bytes": len(webp),
        "sha256": hashlib.sha256(webp).hexdigest(),
    }
    check = json.loads(archived["check_result"])
    assert check["result"]["passed"] and "candidates" not in check
    assert check["chosen"] == {"attempt": 0, "index": 0, "seed": 0}
    assert [p for p in folder.iterdir() if p != unrelated] == [
        store.root / archived["archive_path"]
    ]
    assert unrelated.read_bytes() == b"other claim"
    assert not store.original().exists() and not candidate.parent.exists()
    assert store.job() is None and store.total() == 0


@pytest.mark.parametrize("race", ["reselect", "reselect_again", "worker", "publication", "expired"])
def test_installed_archive_rechecks_live_selection_and_activity(archive_store, monkeypatch, race):
    from kitshot.pipeline import retention_archive

    store, candidate = archive_store
    before = (store.original().read_bytes(), candidate.read_bytes())
    install = retention_archive.install

    def intervene(*args):
        metadata = install(*args)
        assert (store.root / json.loads(store.job()["manifest"])["archive_path"]).is_file()
        c = store.other
        with db.transaction(c):
            if race.startswith("reselect"):
                for image_id in (1, 2, 3) if race == "reselect_again" else (1,):
                    c.execute("UPDATE images SET is_current=0 WHERE is_current=1")
                    c.execute("UPDATE images SET is_current=1 WHERE id=?", (image_id,))
                    stamp_image(c, 1, image_id)
                    reconcile_retention(c, 1, changed=[1])
            elif race == "worker":
                c.execute(
                    "INSERT INTO jobs(career_id,unique_id,kind,group_name,tier,rank,status,"
                    " reason,created_at,updated_at) VALUES(1,7,'initial','a',1,1,'running','draw','0','0')"
                )
            elif race == "publication":
                publication.mark_pending(c)
            else:
                store.now += cleanup.LEASE_SECONDS
        return metadata

    monkeypatch.setattr(retention_archive, "install", intervene)
    store.run()
    assert (
        store.state() == "full"
        and (store.original().read_bytes(), candidate.read_bytes()) == before
    )
    assert not list((store.root / "archives/career/1").iterdir())
    if race == "reselect":
        assert store.job() is None
    else:
        assert store.job()["phase"] == "waiting" and store.job()["token"] is None
        if race == "reselect_again":
            assert store.job()["scheduled_at"] == store.now + RETENTION_GRACE_SECONDS


@pytest.mark.parametrize("fault", ["corrupt", "full_disk"])
def test_fault_during_archive_install_keeps_full_version(archive_store, monkeypatch, fault):
    from kitshot.pipeline import retention_archive

    store, candidate = archive_store
    original = store.original().read_bytes()
    replace = retention_archive.os.replace

    def damage(source, dest):
        if fault == "full_disk":
            raise OSError(errno.ENOSPC, "No space left on device")
        source.write_bytes(b"corrupted after verification")
        replace(source, dest)

    with monkeypatch.context() as patch:
        patch.setattr(retention_archive.os, "replace", damage)
        store.run()
    assert store.state() == "full" and store.original().read_bytes() == original
    assert candidate.is_file() and not list((store.root / "archives/career/1").iterdir())
    assert store.job()["last_error"] and store.job()["scheduled_at"] > store.now
    store.now = store.job()["scheduled_at"]
    store.run()
    assert store.state() == "archived" and store.job() is None and not candidate.exists()


def test_cancel_interrupted_archive_removes_only_claim_artifacts(archive_store, monkeypatch):
    store, candidate = archive_store
    with monkeypatch.context() as patch:

        def stop(*args):
            raise Interrupted

        patch.setattr(cleanup, "_commit", stop)
        with pytest.raises(Interrupted):
            store.run()
    original = store.job()
    target = store.root / json.loads(original["manifest"])["archive_path"]
    with db.transaction(store.other):
        store.other.execute("UPDATE images SET held='studio' WHERE id=1")
        reconcile_retention(store.other, 1, changed=[1])
    assert store.job()["token"] == original["token"] and target.is_file()
    store.now = original["scheduled_at"]
    store.run()
    assert not target.exists() and store.job() is None
    assert store.state() == "full" and store.original().is_file() and candidate.is_file()


@pytest.mark.parametrize("concurrent", [False, True])
def test_only_one_archive_prepared_per_batch_across_connections(
    archive_store, monkeypatch, concurrent
):
    from PIL import Image

    from kitshot.pipeline import retention_archive

    store, _ = archive_store
    c = store.other
    with db.transaction(c):
        c.execute("UPDATE images SET is_current=0 WHERE is_current=1")
        c.execute(
            "INSERT INTO images(career_id,unique_id,retention_owner,version,reason,group_name,model,"
            "prompt,negative_prompt,seed,created_at,master_path,apply_seq,is_current,check_result)"
            " SELECT career_id,unique_id,retention_owner,4,reason,group_name,model,prompt,negative_prompt,"
            "seed,created_at,replace(master_path,'v003','v004'),4,1,check_result FROM images WHERE id=3"
        )
        reconcile_retention(c, 1, changed=(1, 2, 3, 4), now=START)
        c.execute("UPDATE portrait_cleanup SET scheduled_at=?", (store.now,))
    Image.new("RGB", (60, 80), "red").save(store.original(2))
    install = retention_archive.install

    def compete(*args):
        # A service for the same installation sees the other due image while
        # this claim has the single installation-wide encoder slot.
        if concurrent:
            cleanup.run_due_batch(c, store.root, clock=lambda: store.now)
        assert store.state(2) == "full"
        return install(*args)

    with monkeypatch.context() as patch:
        patch.setattr(retention_archive, "install", compete)
        assert store.run() == 2
    assert store.state() == "archived" and store.state(2) == "full"
    store.now = store.job(2)["scheduled_at"]
    store.run()
    assert store.state(2) == "archived"


@pytest.mark.parametrize("damage", ["corrupt", "missing"])
def test_resuming_sweep_requires_verified_committed_webp(archive_store, monkeypatch, damage):
    store, candidate = archive_store
    with monkeypatch.context() as patch:

        def stop(*args):
            raise Interrupted

        patch.setattr(cleanup, "_sweep", stop)
        with pytest.raises(Interrupted):
            store.run()
    assert store.job()["phase"] == "sweeping"
    archive = store.root / json.loads(store.job()["manifest"])["archive_path"]
    original = archive.read_bytes()
    if damage == "missing":
        archive.unlink()
    else:
        archive.write_bytes(bytes(len(original)))
    store.run()
    assert store.job()["phase"] == "sweeping" and store.job()["last_error"]
    assert store.original().is_file() and candidate.is_file()
    archive.write_bytes(original)
    store.now = store.job()["scheduled_at"]
    store.run()
    assert store.state() == "archived" and store.job() is None
    assert not store.original().exists() and not candidate.exists()
