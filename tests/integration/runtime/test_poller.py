from __future__ import annotations

import json
import os
import shutil
import stat
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

import pytest
from factories import RIVAL, player, snapshot
from fakes import FakeRenderer, FakeTagger
from support.photos import catalog, config_xml

from kitshot.datasource import snapshots
from kitshot.datasource.base import SaveBusyError, SaveReadError
from kitshot.datasource.photos import CATALOG_DIR, CATALOG_FILE
from kitshot.persistence import db, photo_index
from kitshot.persistence.settings import set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime import poller
from kitshot.runtime.composition import build_runtime
from kitshot.runtime.dependencies import Gpu
from kitshot.runtime.poller_service import PollerService


def make(path: Path, data: bytes = b"save", mtime: int | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def recorded(*paths: Path) -> dict[str, snapshots.ManagedSnapshot]:
    return {path.name: snapshots.ManagedSnapshot.of(path) for path in paths}


def test_list_saves_newest_first_without_the_backup(tmp_path: Path) -> None:
    games = tmp_path / "games"
    make(games / "old.fm", mtime=1_000)
    make(games / "new.fm", mtime=3_000)
    make(games / "last save overwrite backup.fm", mtime=5_000)
    make(games / "config.xml", mtime=6_000)
    assert [p.name for p in poller.list_saves(games)] == ["new.fm", "old.fm"]
    assert poller.find_latest_save(games) == games / "new.fm"


def test_no_saves(tmp_path: Path) -> None:
    assert poller.find_latest_save(tmp_path / "missing") is None
    assert poller.find_latest_save(tmp_path) is None


def test_manifest_round_trips_only_valid_file_records(tmp_path: Path) -> None:
    save = make(tmp_path / "career.fm")
    manifest = tmp_path / "manifest.json"
    managed = recorded(save)
    snapshots.write_manifest(manifest, managed)
    data = json.loads(manifest.read_bytes())
    (entry,) = data["entries"]
    assert data["version"] == 2 and entry == asdict(managed[save.name])
    data["entries"].extend(
        {**entry, "name": name} for name in [None, "", ".", "..", "sub/career.fm", r"sub\career.fm"]
    )
    for field, value in [("size", -1), ("size", 1.5), ("mtime_ns", "123"), ("mtime_ns", False)]:
        data["entries"].append({**entry, "name": f"bad-{field}-{value}.fm", field: value})
    manifest.write_text(json.dumps(data), encoding="utf-8")
    assert snapshots.read_manifest(manifest) == managed


@pytest.mark.parametrize("payload", [b"{broken", b'["career.fm"]', b"\xff", b"[" * 2000])
def test_unverified_manifest_data_confers_no_ownership(tmp_path: Path, payload: bytes) -> None:
    manifest = make(tmp_path / "manifest.json", payload)
    assert snapshots.read_manifest(manifest) == {}


def test_unreadable_manifest_confers_no_ownership(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.mkdir()
    assert snapshots.read_manifest(manifest) == {}

    def denied(*args, **kwargs):
        raise PermissionError("cannot read manifest")

    monkeypatch.setattr(Path, "open", denied)
    assert snapshots.read_manifest(manifest) == {}


def test_manifest_identity_and_pruning_work_when_the_filesystem_returns_zero_inodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = make(tmp_path / "career.fm")
    stale = make(tmp_path / "old.fm")
    partial = make(tmp_path / "old.fm.part")
    info = save.lstat()
    tracked = snapshots.ManagedSnapshot.of(save)
    original_stat = Path.stat

    def stat_without_inode(path: Path, *, follow_symlinks: bool = True) -> os.stat_result:
        actual = original_stat(path, follow_symlinks=follow_symlinks)
        fields = list(actual)
        fields[stat.ST_INO] = 0
        return os.stat_result(fields, {"st_mtime_ns": actual.st_mtime_ns})

    monkeypatch.setattr(Path, "stat", stat_without_inode)
    record = snapshots.ManagedSnapshot.of(save)
    assert record.dev is record.ino is None
    assert tracked.matches(save.lstat()) and record.matches(info)
    assert not replace(record, size=record.size + 1).matches(info)
    assert not replace(record, mtime_ns=record.mtime_ns + 1).matches(info)
    removed = snapshots.prune_snapshots(tmp_path, keep=save, managed=recorded(save, stale))
    assert set(removed) == {stale, partial}
    assert list(tmp_path.iterdir()) == [save]


def test_copy_snapshot_copies_and_keeps_the_mtime(tmp_path: Path) -> None:
    src = make(tmp_path / "games" / "My Career.fm", b"x" * 1000, mtime=1_700_000_000)
    dest = poller.copy_snapshot(src, tmp_path / "data" / "snapshots")
    assert dest == (tmp_path / "data" / "snapshots" / "My Career.fm").resolve()
    assert dest.read_bytes() == src.read_bytes()
    assert dest.stat().st_mtime == src.stat().st_mtime
    assert not list(dest.parent.glob("*.part"))
    # The source is untouched.
    assert src.read_bytes() == b"x" * 1000


def test_copy_snapshot_recovers_an_interrupted_copy(tmp_path: Path) -> None:
    source = make(tmp_path / "games" / "career.fm", b"current save")
    partial = make(tmp_path / "snapshots" / "career.fm.part", b"incomplete")

    dest = poller.copy_snapshot(source, partial.parent)

    assert dest.read_bytes() == b"current save"
    assert not partial.exists()


def test_matching_snapshot_is_reused_and_regular_partial_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make(tmp_path / "games" / "career.fm")
    dest = poller.copy_snapshot(source, tmp_path / "snapshots")
    partial = make(dest.with_suffix(".fm.part"))
    monkeypatch.setattr(shutil, "copyfile", lambda *args: pytest.fail("copied matching snapshot"))
    assert poller.copy_snapshot(source, dest.parent) == dest
    assert dest.read_bytes() == source.read_bytes()
    assert not partial.exists()


@pytest.mark.parametrize("changed", ["size", "mtime"])
def test_snapshot_is_replaced_if_either_part_of_the_signature_changed(
    tmp_path: Path, changed: str
) -> None:
    source = make(tmp_path / "games" / "career.fm", b"old", mtime=1_000)
    dest = poller.copy_snapshot(source, tmp_path / "snapshots")
    if changed == "size":
        make(source, b"longer", mtime=1_000)
    else:
        make(source, b"new", mtime=2_000)
    assert poller.copy_snapshot(source, dest.parent) == dest
    assert dest.read_bytes() == source.read_bytes()
    assert dest.stat().st_mtime_ns == source.stat().st_mtime_ns


def test_standalone_copy_of_same_named_save_checks_the_contents(tmp_path: Path) -> None:
    first = make(tmp_path / "first" / "career.fm", b"first", mtime=1000)
    second = make(tmp_path / "second" / first.name, b"other", mtime=1000)
    copied = poller.copy_snapshot(first, tmp_path / "snapshots")
    assert poller.copy_snapshot(second, copied.parent).read_bytes() == b"other"


@pytest.mark.parametrize("attempts", [1, 2])
def test_matching_snapshot_is_rechecked_before_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, attempts: int
) -> None:
    source = make(tmp_path / "games" / "career.fm", b"first")
    dest = poller.copy_snapshot(source, tmp_path / "snapshots")
    real_signature = snapshots._signature
    calls = 0

    def autosave_after_first_stat(path: Path) -> tuple[int, int]:
        nonlocal calls
        signature = real_signature(path)
        calls += 1
        if calls == 1:
            source.write_bytes(b"second")
        return signature

    monkeypatch.setattr(snapshots, "_signature", autosave_after_first_stat)
    sleeps = []
    if attempts == 1:
        with pytest.raises(SaveBusyError):
            poller.copy_snapshot(source, dest.parent, attempts=attempts, sleep=sleeps.append)
        assert calls == 2 and sleeps == []
        assert dest.read_bytes() == b"first"
    else:
        poller.copy_snapshot(source, dest.parent, attempts=attempts, sleep=sleeps.append)
        assert calls == 4 and sleeps == [5.0]
        assert dest.read_bytes() == b"second"


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_linked_destination_is_replaced_without_writing_through_it(
    tmp_path: Path, link: str
) -> None:
    source = make(tmp_path / "games" / "career.fm", b"source")
    dest = tmp_path / "snapshots" / source.name
    dest.parent.mkdir()
    try:
        if link == "hardlink":
            dest.hardlink_to(source)
        else:
            dest.symlink_to(source)
    except OSError as exc:
        pytest.skip(f"cannot create {link}: {exc}")
    assert poller.copy_snapshot(source, dest.parent) == dest
    assert not dest.samefile(source)
    assert dest.read_bytes() == source.read_bytes() == b"source"


def test_overlapping_copies_of_the_same_filename_have_independent_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = make(tmp_path / "first" / "career.fm", b"first career")
    second = make(tmp_path / "second" / "career.fm", b"second career")
    folder = tmp_path / "snapshots"
    copyfile = shutil.copyfile
    staging = []

    def overlap(source: Path, partial: Path) -> None:
        staging.append(partial)
        copyfile(source, partial)
        if source == first:
            assert snapshots.copy_snapshot(second, folder).read_bytes() == b"second career"

    monkeypatch.setattr(shutil, "copyfile", overlap)
    assert snapshots.copy_snapshot(first, folder).read_bytes() == b"first career"
    assert len(set(staging)) == 2
    assert list(folder.iterdir()) == [folder / first.name]


def test_copy_preserves_a_managed_destination_replaced_while_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make(tmp_path / "games" / "career.fm")
    folder = tmp_path / "snapshots"
    dest = snapshots.copy_snapshot(source, folder, managed={})
    managed = recorded(dest)
    user_save = make(tmp_path / "personal.fm", b"personal save")
    source.write_bytes(b"new autosave")
    copyfile = shutil.copyfile

    def replace_during_copy(src: Path, staging: Path) -> None:
        copyfile(src, staging)
        user_save.replace(dest)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", replace_during_copy)
        with pytest.raises(SaveReadError):
            snapshots.copy_snapshot(source, folder, managed=managed)
    assert list(folder.iterdir()) == [dest]
    redirected = snapshots.copy_snapshot(source, folder, managed=managed)
    assert redirected != dest and redirected.read_bytes() == b"new autosave"
    assert dest.read_bytes() == b"personal save"


def test_copy_retries_if_a_standalone_cleanup_removed_its_staging_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = make(tmp_path / "games" / "career.fm", b"complete")
    folder = tmp_path / "snapshots"
    copyfile = shutil.copyfile
    sleeps = []

    def interrupted_copy(src: Path, partial: Path) -> None:
        copyfile(src, partial)
        if not sleeps:
            assert snapshots.prune_snapshots(folder) == [partial]

    monkeypatch.setattr(shutil, "copyfile", interrupted_copy)
    dest = snapshots.copy_snapshot(source, folder, sleep=sleeps.append)
    assert sleeps == [5.0] and dest.read_bytes() == b"complete"
    assert list(folder.iterdir()) == [dest]


@pytest.mark.parametrize("link", ["symlink", "dangling", "hardlink"])
def test_copy_snapshot_refuses_a_linked_partial(tmp_path: Path, link: str) -> None:
    source = make(tmp_path / "games" / "career.fm", b"current save")
    target = source.with_name("other.fm")
    if link != "dangling":
        make(target, b"original save")
    dest = make(tmp_path / "snapshots" / "career.fm", b"previous snapshot")
    partial = dest.with_suffix(".fm.part")
    try:
        if link == "hardlink":
            partial.hardlink_to(target)
        else:
            partial.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"cannot create {link}: {exc}")

    with pytest.raises(SaveReadError, match="snapshot temporary file"):
        poller.copy_snapshot(source, partial.parent)

    assert dest.read_bytes() == b"previous snapshot"
    if link == "dangling":
        assert not target.exists()
    else:
        assert target.read_bytes() == b"original save"

    # An already complete copy can be reused, leaving even a dangling partial untouched.
    linked = partial.lstat()
    shutil.copy2(source, dest)
    assert poller.copy_snapshot(source, partial.parent) == dest
    assert os.path.samestat(partial.lstat(), linked)


def test_prune_removes_only_stale_save_files_and_tolerates_locks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "snapshots"
    kept = make(folder / "latest.fm")
    also_kept = make(folder / "KEEP.FM")
    nested = make(folder / "inside.fm" / "other.fm")
    text = make(folder / "notes.txt")
    locked = make(folder / "locked.fm")
    user_save = make(folder / "user-kept.fm")
    stale = make(folder / "stale.FM")
    partial = make(folder / "old.FM.PART")

    unlink = Path.unlink

    def unlink_unless_locked(path: Path, **kwargs: bool) -> None:
        if path == locked:
            raise PermissionError("temporarily locked")
        unlink(path, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink_unless_locked)
    managed = recorded(also_kept, locked, kept, nested.parent, text)
    managed["stale.fm"] = replace(snapshots.ManagedSnapshot.of(stale), name="stale.fm")
    removed = snapshots.prune_snapshots(
        folder,
        keep=[kept, tmp_path / "keep.fm"],
        managed=managed,
    )
    assert set(removed) == {stale, partial}
    assert not stale.exists() and not partial.exists()
    assert all(path.is_file() for path in (kept, also_kept, nested, text, locked, user_save))
    assert snapshots.prune_snapshots(folder) == []


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_prune_ignores_linked_entries(tmp_path: Path, link: str) -> None:
    folder = tmp_path / "snapshots"
    stale = make(folder / "stale.fm")
    saved = make(tmp_path / "games" / "original.fm")
    linked = folder / "linked.fm"
    try:
        if link == "hardlink":
            linked.hardlink_to(saved)
        else:
            linked.symlink_to(saved)
    except OSError as exc:
        pytest.skip(f"cannot create {link}: {exc}")
    assert snapshots.prune_snapshots(folder, managed=recorded(stale, linked)) == [stale]
    assert linked.samefile(saved) and saved.read_bytes() == b"save"


def test_prune_keeps_a_snapshot_referred_to_by_an_alias(tmp_path: Path) -> None:
    folder = tmp_path / "snapshots"
    keep = make(folder / "latest.fm")
    stale = make(folder / "old.fm")
    alias = tmp_path / "alias.fm"
    try:
        alias.symlink_to(keep)
    except OSError as exc:
        pytest.skip(f"cannot create a symlink: {exc}")
    assert snapshots.prune_snapshots(folder, keep=alias, managed=recorded(stale, keep)) == [stale]
    assert alias.samefile(keep)


@pytest.mark.parametrize("link", ["symlink", "junction"])
def test_snapshot_copy_supports_a_linked_directory_and_pruning_skips_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: str
) -> None:
    physical = tmp_path / "relocated"
    stale = make(physical / "stale.fm")
    partial = make(physical / "stale.fm.part")
    fm_user_dir = tmp_path / "fm"
    source = make(fm_user_dir / "games" / "copy.fm")
    if link == "symlink":
        folder = tmp_path / "snapshots"
        try:
            folder.symlink_to(physical, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create a directory symlink: {exc}")
    else:
        # A junction's lstat mode is a directory on Windows.
        folder = physical
        monkeypatch.setattr(Path, "is_junction", lambda path: path == folder)
    dest = snapshots.copy_snapshot(source, folder, fm_user_dir=fm_user_dir)
    assert dest == physical / source.name
    assert snapshots.prune_snapshots(folder, managed=recorded(stale, dest)) == []
    assert set(physical.iterdir()) == {dest, stale, partial}
    assert dest.read_bytes() == source.read_bytes() == b"save"


@pytest.mark.parametrize("link", ["symlink", "junction"])
def test_copy_refuses_a_linked_games_directory_when_fm_folder_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: str
) -> None:
    live = make(tmp_path / "games" / "career.fm")
    source = make(tmp_path / "external" / live.name, b"new career")
    partial = make(live.with_suffix(".fm.part"), b"keep")
    managed = recorded(live)
    if link == "symlink":
        folder = tmp_path / "snapshots"
        try:
            folder.symlink_to(live.parent, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create directory symlink: {exc}")
    else:
        folder = live.parent
        monkeypatch.setattr(Path, "is_junction", lambda path: path == folder)
    original_dir_mtime = live.parent.stat().st_mtime_ns
    with pytest.raises(SaveReadError, match="snapshots folder"):
        poller.copy_snapshot(source, folder, fm_user_dir=None, managed=managed)
    assert set(live.parent.iterdir()) == {live, partial}
    assert live.parent.stat().st_mtime_ns == original_dir_mtime
    assert recorded(live) == managed
    assert live.read_bytes() == b"save" and partial.read_bytes() == b"keep"


def test_snapshot_copy_and_cleanup_support_a_relocated_data_folder(tmp_path: Path) -> None:
    physical = tmp_path / "relocated-data"
    physical.mkdir()
    alias = tmp_path / "data"
    try:
        alias.symlink_to(physical, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create a directory symlink: {exc}")
    source = make(tmp_path / "games" / "career.fm")
    folder = alias / "snapshots"
    stale = make(folder / "old.fm")
    dest = snapshots.copy_snapshot(source, folder)
    assert dest == physical / "snapshots" / source.name
    assert snapshots.prune_snapshots(folder, keep=dest, managed=recorded(stale, dest)) == [stale]
    assert dest.read_bytes() == source.read_bytes()


def test_copy_snapshot_keeps_the_time_it_checked_not_a_later_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make(tmp_path / "games" / "c.fm", b"first", mtime=1_700_000_000)
    calls = {"n": 0}
    real_signature = snapshots._signature

    def autosave_right_after_the_check(path: Path) -> tuple[int, int]:
        signature = real_signature(path)
        calls["n"] += 1
        if calls["n"] == 2:  # the check after the copy has passed; then the game saves again
            src.write_bytes(b"second")
            os.utime(src, (1_700_000_100, 1_700_000_100))
        return signature

    monkeypatch.setattr(snapshots, "_signature", autosave_right_after_the_check)
    dest = poller.copy_snapshot(src, tmp_path / "snap")
    assert dest.read_bytes() == b"first"
    # The copy carries the first save's time, so the newer save is still seen as new.
    assert dest.stat().st_mtime == 1_700_000_000


def test_copy_snapshot_retries_a_save_being_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make(tmp_path / "games" / "c.fm", b"part")
    calls = {"n": 0}
    real_copy = shutil.copyfile

    def copy_while_growing(a: Path, b: Path) -> None:
        calls["n"] += 1
        real_copy(a, b)
        if calls["n"] == 1:  # the game is still writing during the first copy
            with open(src, "ab") as f:
                f.write(b" and the rest")

    monkeypatch.setattr(snapshots.shutil, "copyfile", copy_while_growing)
    sleeps: list[float] = []
    dest = poller.copy_snapshot(src, tmp_path / "snap", sleep=sleeps.append)
    assert dest.read_bytes() == b"part and the rest"
    assert calls["n"] == 2 and len(sleeps) == 1


def test_copy_snapshot_gives_up_on_a_save_that_keeps_changing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src = make(tmp_path / "games" / "c.fm")
    real_copy = shutil.copyfile

    def copy_and_grow(a: Path, b: Path) -> None:
        real_copy(a, b)
        with open(src, "ab") as f:
            f.write(b"!")

    monkeypatch.setattr(snapshots.shutil, "copyfile", copy_and_grow)
    with pytest.raises(SaveReadError, match="kept changing"):
        poller.copy_snapshot(src, tmp_path / "snap", attempts=2, sleep=lambda _: None)
    assert not list((tmp_path / "snap").iterdir())


def test_copy_snapshot_refuses_to_overwrite_its_source(tmp_path: Path) -> None:
    src = make(tmp_path / "snap" / "c.fm")
    with pytest.raises(ValueError):
        poller.copy_snapshot(src, tmp_path / "snap")


# --- the watcher -----------------------------------------------------------------------------


def version(path: Path, size: int = 10, mtime: int = 1_000) -> poller.SaveVersion:
    return poller.SaveVersion(path, size, mtime * 10**9, float(mtime))


def test_startup_and_poll_retry_facepacks_without_resyncing(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from kitshot.persistence.settings import load_settings

    paths = load_settings(defaults_path=config_file).paths
    protected, blank = 1001, 1002
    with closing(db.connect(paths.db_path)) as conn:
        settings = set_overrides(
            conn, {"facepacks.ignore_at_my_club": False, "no_photo.enabled": True}, config_file
        )
        run_sync(
            conn,
            snapshot([player(uid, ca=190, pa=190, club_id=RIVAL) for uid in (protected, blank)]),
            settings,
            save_file="career.fm",
        )
        first = make(paths.graphics_dir / "a" / "config.xml", config_xml(protected))
        last = make(paths.graphics_dir / "z" / "config.xml", config_xml(9))
        runtime = build_runtime(
            settings, Gpu(FakeRenderer, FakeTagger), worker=False, watch=False, config=config_file
        )
        runtime.updates = None
        watcher = PollerService(paths.db_path, runtime.syncer, defaults_path=config_file, conn=conn)

        def queued() -> set[int]:
            return {
                row[0]
                for row in conn.execute(
                    "SELECT unique_id FROM jobs WHERE status='queued' AND unique_id IN (?, ?)",
                    (protected, blank),
                )
            }

        try:
            runtime.start()
            status = photo_index.status(conn)
            assert status.facepack_complete and not status.game_known
            assert conn.execute(
                "SELECT facepack FROM photos WHERE unique_id=?", (protected,)
            ).fetchone()[0]
            assert queued() == set()

            # The native source returns just as the second external mapping becomes unreadable.
            make(paths.fm_install_dir / CATALOG_DIR / CATALOG_FILE, catalog(7))
            first.write_bytes(config_xml(8, 9))
            read = Path.read_bytes

            def locked(path: Path) -> bytes:
                if path == last:
                    raise PermissionError("late mapping locked")
                return read(path)

            with monkeypatch.context() as patch:
                patch.setattr(Path, "read_bytes", locked)
                watcher.step()
            status = photo_index.status(conn)
            assert status.game_known and not status.facepack_complete
            assert {r[0] for r in conn.execute("SELECT unique_id FROM photos WHERE facepack")} == {
                protected,
                9,
            }
            assert queued() == set()
            watcher.step()
            assert photo_index.status(conn).coverage_known
            assert {r[0] for r in conn.execute("SELECT unique_id FROM photos WHERE facepack")} == {
                8,
                9,
            }
            assert queued() == {protected, blank}
            assert conn.execute("SELECT COUNT(*) FROM sync_runs").fetchone()[0] == 1
        finally:
            for _, stop in runtime.stop_steps():
                stop()


def test_watcher_waits_for_a_changed_save_to_settle(tmp_path: Path) -> None:
    w = poller.SaveWatcher(settle_seconds=10)
    save = tmp_path / "c.fm"
    d = w.look(version(save), already_synced=False, now=0, interval=60)
    assert (d.due, d.state, d.wait) == (None, "settling", 10)
    # Still being written: size changed, so the wait starts again.
    d = w.look(version(save, size=20), already_synced=False, now=10, interval=60)
    assert (d.due, d.wait) == (None, 10)
    d = w.look(version(save, size=20), already_synced=False, now=15, interval=60)
    assert (d.due, d.wait) == (None, 5)
    d = w.look(version(save, size=20), already_synced=False, now=20, interval=60)
    assert d.due == version(save, size=20) and d.state == "due" and d.wait == 0
    w.done()
    d = w.look(version(save, size=20), already_synced=True, now=21, interval=60)
    assert (d.due, d.state, d.wait) == (None, "synced", 60)
    assert "c.fm" in d.detail and "synced" in d.detail


def test_watcher_decisions_carry_a_code_and_values_for_the_log_page(tmp_path: Path) -> None:
    """Phase 17i: the Log page words the watcher from a code and values, not the English."""
    from datetime import datetime

    w = poller.SaveWatcher(settle_seconds=10)
    save = tmp_path / "Sam Lee - 레드우드.fm"
    d = w.look(None, already_synced=False, now=0, interval=60)
    assert (d.reason, d.values) == ("no_save", {})
    d = w.look(version(save), already_synced=False, now=0, interval=60)
    assert (d.reason, d.values) == ("settling", {"name": save.name})
    d = w.look(version(save), already_synced=False, now=5, interval=60)
    assert (d.reason, d.values) == ("settling", {"name": save.name})
    d = w.look(version(save), already_synced=False, now=10, interval=60)
    assert (d.state, d.reason, d.values) == ("due", "reading", {"name": save.name})
    w.done()
    d = w.look(version(save), already_synced=True, now=11, interval=60)
    saved = datetime.fromtimestamp(1_000).strftime("%Y-%m-%d %H:%M")
    assert (d.reason, d.values) == ("synced", {"name": save.name, "saved": saved})
    assert d.detail == f"newest save {save.name} (saved {saved}) is synced"


def test_watcher_ignores_a_save_already_synced(tmp_path: Path) -> None:
    w = poller.SaveWatcher(settle_seconds=10)
    for now in (0, 60, 120):
        d = w.look(version(tmp_path / "c.fm"), already_synced=True, now=now, interval=60)
        assert d.due is None and d.state == "synced"


def test_watcher_with_no_save(tmp_path: Path) -> None:
    d = poller.SaveWatcher().look(None, already_synced=False, now=0, interval=60)
    assert (d.due, d.state, d.wait) == (None, "no save", 60)


def test_watcher_follows_a_newer_save_of_another_name(tmp_path: Path) -> None:
    w = poller.SaveWatcher(settle_seconds=10)
    w.look(version(tmp_path / "a.fm"), already_synced=False, now=0, interval=60)
    # Another save became the newest before the first settled: start over with it.
    d = w.look(version(tmp_path / "b.fm", mtime=2_000), already_synced=False, now=10, interval=60)
    assert d.due is None and d.state == "settling"
    d = w.look(version(tmp_path / "b.fm", mtime=2_000), already_synced=False, now=20, interval=60)
    assert d.due is not None and d.due.path.name == "b.fm"


def test_save_version_reads_the_file(tmp_path: Path) -> None:
    path = make(tmp_path / "c.fm", b"12345", mtime=1_700_000_000)
    v = poller.SaveVersion.of(path)
    assert (v.size, v.mtime, v.mtime_ns) == (5, 1_700_000_000.0, 1_700_000_000 * 10**9)


def test_copy_snapshot_reports_a_busy_save(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A save that keeps changing is a busy save: the watcher tries it again later."""
    src = make(tmp_path / "games" / "c.fm")
    real_copy = shutil.copyfile

    def copy_and_grow(a: Path, b: Path) -> None:
        real_copy(a, b)
        with open(src, "ab") as f:
            f.write(b"!")

    monkeypatch.setattr(snapshots.shutil, "copyfile", copy_and_grow)
    with pytest.raises(SaveBusyError):
        poller.copy_snapshot(src, tmp_path / "snap", attempts=1)
