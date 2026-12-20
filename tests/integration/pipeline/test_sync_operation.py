"""The sync execution boundary owns resources and preserves service ordering."""

from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import time
from contextlib import ExitStack, closing, contextmanager
from dataclasses import asdict, replace
from pathlib import Path
from queue import Empty, Queue

import pytest
from factories import RIVAL, player, snapshot
from support.logs import Lines
from support.photos import catalog, config_xml

from kitshot.core.records import Snapshot
from kitshot.core.settings_values import Settings
from kitshot.datasource import snapshots
from kitshot.datasource.base import SaveReadError
from kitshot.datasource.photos import CATALOG_DIR, CATALOG_FILE
from kitshot.persistence import db, publication
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import manual, sync_operation
from kitshot.pipeline.publish import PublishError
from kitshot.platform.fm_paths import UnsafeOutputPath
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.runtime.contracts import FAILED, SYNCED, SyncRequest, SyncResult
from kitshot.runtime.sync_service import SyncService


def save_file(config_file: Path) -> Path:
    settings = load_settings(defaults_path=config_file)
    games = settings.paths.games_dir
    assert games is not None
    games.mkdir(parents=True)
    save = games / "career.fm"
    save.write_bytes(b"a synthetic save")
    return save


class Source:
    def load(self, path: Path) -> Snapshot:
        return snapshot([player(1001)])


def test_sync_reclassifies_mapped_players_across_photo_overrides_and_exclusions(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    managed, rival, never, own_pack_only = 1001, 1002, 1003, 1004
    settings = set_overrides(
        conn,
        {"facepacks.ignore_at_my_club": False, "facepacks.ignore_everywhere": False},
        config_file,
    )
    roster = snapshot(
        [
            player(managed),
            player(rival, ca=190, pa=190, club_id=RIVAL),
            player(never),
            player(own_pack_only),
        ]
    )

    class Roster:
        def load(self, path: Path) -> Snapshot:
            return roster

    native = settings.paths.fm_install_dir / CATALOG_DIR / CATALOG_FILE
    native.parent.mkdir(parents=True)
    native.write_bytes(catalog(never))
    external = settings.paths.graphics_dir / "external" / "config.xml"
    own = settings.paths.graphics_dir / "kitshot" / "career" / "config.xml"
    for mapping in (own, external):
        mapping.parent.mkdir(parents=True)
    external.write_bytes(config_xml(managed, rival).replace(b"person/", b"person/r-"))
    own.write_bytes(config_xml(own_pack_only))
    save = save_file(config_file)

    def queued() -> set[int]:
        return {
            row[0]
            for row in conn.execute(
                "SELECT unique_id FROM jobs WHERE status='queued' AND unique_id BETWEEN ? AND ?",
                (managed, own_pack_only),
            )
        }

    report = sync_operation.sync_save(conn, settings, Roster(), save)
    assert queued() == {own_pack_only}
    assert manual.set_pin(conn, report.career.id, [never], "never", settings).pinned == [never]

    for at_club, everywhere, expected in [
        (True, False, {managed, own_pack_only}),
        (False, True, {managed, rival, own_pack_only}),
        (False, False, {own_pack_only}),
    ]:
        settings = set_overrides(
            conn,
            {"facepacks.ignore_at_my_club": at_club, "facepacks.ignore_everywhere": everywhere},
            config_file,
        )
        sync_operation.sync_save(conn, settings, Roster(), save)
        assert queued() == expected


def test_execute_sync_truncates_wal_after_publication_with_idle_connection(
    config_file: Path,
) -> None:
    save = save_file(config_file)
    path = load_settings(defaults_path=config_file).paths.db_path
    wal = Path(f"{path}-wal")
    with closing(db.connect(path)) as idle:
        result = sync_operation.execute_sync(
            SyncRequest(str(path), str(config_file), str(save)), Source
        )
        assert result.outcome == SYNCED
        assert idle.execute("SELECT COUNT(*) FROM pending_publication").fetchone()[0] == 0
        assert wal.stat().st_size == 0


def test_execute_sync_announces_commit_before_pruning_and_checkpoints_once_after_publication(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = save_file(config_file)
    path = load_settings(defaults_path=config_file).paths.db_path
    conn = db.connect(path)
    monkeypatch.setattr(db, "connect", lambda *args, **kwargs: conn)
    events: list[str] = []
    results: list[SyncResult] = []
    prune = sync_operation.snapshots_io.prune_snapshots

    def committed() -> None:
        assert not conn.in_transaction and publication.pending(conn)
        events.append("committed")

    def pruning(*args, **kwargs):
        events.append("prune")
        return prune(*args, **kwargs)

    def failed_checkpoint(connection: sqlite3.Connection) -> None:
        assert connection is conn
        assert not publication.pending(connection)
        events.append("checkpoint")
        raise sqlite3.DatabaseError("simulated checkpoint failure")

    def completed(result: SyncResult) -> None:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")
        events.append("result")
        results.append(result)

    monkeypatch.setattr(sync_operation.snapshots_io, "prune_snapshots", pruning)
    monkeypatch.setattr(db, "checkpoint_wal", failed_checkpoint)
    result = sync_operation.execute_sync(
        SyncRequest(str(path), str(config_file), str(save)),
        Source,
        on_committed=committed,
        on_result=completed,
    )
    assert result.outcome == SYNCED and results == [result]
    assert events == ["committed", "prune", "checkpoint", "result"]


def test_request_and_result_contain_only_message_data() -> None:
    request = SyncRequest("state.db", "defaults.toml", "save.fm", "poller")
    assert json.loads(json.dumps(asdict(request))) == {
        "db_path": "state.db",
        "defaults_path": "defaults.toml",
        "save_path": "save.fm",
        "trigger": "poller",
    }
    result = SyncResult(SYNCED, "done", None, False, ("a warning",), "unchanged")
    assert json.loads(json.dumps(asdict(result))) == {
        "outcome": "synced",
        "message": "done",
        "error": None,
        "unsupported": False,
        "warnings": ["a warning"],
        "notice": "unchanged",
        "numbers": {},
    }


def test_sync_commits_before_publishing_and_closes_before_completion(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    connections: list[sqlite3.Connection] = []
    events: list[str] = []
    connect = db.connect

    def record_connection(path: Path, *, busy_timeout_ms: int) -> sqlite3.Connection:
        connection = connect(path, busy_timeout_ms=busy_timeout_ms)
        connections.append(connection)
        return connection

    def publish(connection: sqlite3.Connection, settings: Settings, **kwargs: object) -> None:
        events.append("publish")
        with closing(connect(settings.paths.db_path)) as reader:
            assert reader.execute("SELECT name FROM players WHERE unique_id=1001").fetchone()
            assert reader.execute("SELECT count(*) FROM jobs").fetchone()[0] == 1
        raise PublishError("synthetic publish failure")

    def completed() -> None:
        assert not syncer.status().running
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            connections[-1].execute("SELECT 1")
        events.append("done")

    monkeypatch.setattr(sync_operation.db, "connect", record_connection)
    monkeypatch.setattr(sync_operation, "publish_active", publish)
    syncer = SyncService(
        settings.paths.db_path,
        Source,
        defaults_path=config_file,
        on_done=completed,
        log=lambda line, level="info": events.append(line),
    )
    assert syncer.run(save) == SYNCED
    status = syncer.status()
    assert status.started is not None
    assert status.trigger == "sync now" and status.error is None
    assert status.warnings[-1] == (
        "publishing the active career's pack failed: synthetic publish failure"
    )
    assert events == [
        status.message,
        "publish",
        "Publishing failed: synthetic publish failure",
        "done",
    ]


def test_interrupted_publication_recovers_committed_sync_without_reparsing(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = save_file(config_file)
    path = load_settings(defaults_path=config_file).paths.db_path
    request = SyncRequest(str(path), str(config_file), str(save))
    with closing(db.connect(path)) as reader:

        def interrupt(*args, **kwargs):
            assert publication.pending(reader)
            raise KeyboardInterrupt

        with monkeypatch.context() as hooks:
            hooks.setattr(sync_operation, "publish_active", interrupt)
            with pytest.raises(KeyboardInterrupt):
                sync_operation.execute_sync(request, Source)
        assert publication.pending(reader)
        jobs_before = list(map(tuple, reader.execute("SELECT * FROM jobs ORDER BY id")))
        assert len(jobs_before) == 1

        def no_parse():
            pytest.fail("publication recovery attempted to parse the save")

        retry = replace(request, trigger="publish recovery", save_path=None)
        result = sync_operation.execute_sync(retry, no_parse)
        assert result.outcome == SYNCED and not result.warnings
        assert not publication.pending(reader)
        assert list(map(tuple, reader.execute("SELECT * FROM jobs ORDER BY id"))) == jobs_before
        assert reader.execute("SELECT COUNT(*) FROM sync_runs").fetchone()[0] == 1
        assert Path(f"{path}-wal").stat().st_size == 0


def test_sync_operation_reports_source_failure_and_closes_connection(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    connection = db.connect(settings.paths.db_path)
    monkeypatch.setattr(sync_operation.db, "connect", lambda *args, **kwargs: connection)
    lines = Lines()

    def broken_source() -> Source:
        raise RuntimeError("synthetic reader failure")

    result = sync_operation.execute_sync(
        SyncRequest(str(settings.paths.db_path), str(config_file)), broken_source, log=lines
    )
    assert result == SyncResult(FAILED, error="sync failed: RuntimeError: synthetic reader failure")
    assert lines == [result.error] and lines.levels == ["error"]
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")


def test_run_blocks_and_claim_rejects_both_entry_points(config_file: Path) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    entered = threading.Event()
    release = threading.Event()
    outcomes: list[str | None] = []
    completions: list[bool] = []

    class WaitingSource(Source):
        def load(self, path: Path) -> Snapshot:
            assert path != save and path.parent == settings.paths.snapshots_dir
            entered.set()
            assert release.wait(10)
            return super().load(path)

    syncer = SyncService(
        settings.paths.db_path,
        WaitingSource,
        defaults_path=config_file,
        on_done=lambda: completions.append(syncer.status().running),
    )
    thread = threading.Thread(target=lambda: outcomes.append(syncer.run(save)), daemon=True)
    thread.start()
    try:
        assert entered.wait(10)
        assert syncer.status().running and thread.is_alive()
        assert not syncer.start()
        assert syncer.run(save, "poller") is None
        assert not outcomes and not completions
    finally:
        release.set()
        thread.join(10)
    assert not thread.is_alive()
    assert outcomes == [SYNCED] and completions == [False]


def test_raising_log_callback_releases_claim_without_announcing_completion(
    config_file: Path,
) -> None:
    save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    completions: list[bool] = []

    def broken_source() -> Source:
        raise RuntimeError("synthetic reader failure")

    def broken_log(line: str, level: str = "info") -> None:
        raise ValueError("synthetic log failure")

    syncer = SyncService(
        settings.paths.db_path,
        broken_source,
        defaults_path=config_file,
        log=broken_log,
        on_done=lambda: completions.append(True),
    )
    for _ in range(2):
        with pytest.raises(ValueError, match="synthetic log failure"):
            syncer.run()
        status = syncer.status()
        assert not status.running
        assert status.error == "sync failed: RuntimeError: synthetic reader failure"
        assert status.started is not None and status.trigger == "sync now"
    assert not completions


def test_interrupted_source_releases_claim_and_still_propagates(config_file: Path) -> None:
    save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    completions: list[bool] = []

    class Interrupted(BaseException):
        pass

    def interrupted_source() -> Source:
        raise Interrupted

    syncer = SyncService(
        settings.paths.db_path,
        interrupted_source,
        defaults_path=config_file,
        on_done=lambda: completions.append(True),
    )
    with pytest.raises(Interrupted):
        syncer.run()
    assert not syncer.status().running
    assert syncer.status().error is None
    assert not completions


def test_sync_save_prunes_after_sync_and_reuses_the_last_copy(
    config_file: Path, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    folder.mkdir(parents=True)
    user_save = folder / "user-kept.fm"
    user_save.write_bytes(b"my save")
    sync_operation.sync_save(conn, settings, Source(), user_save)
    old_save = save.rename(save.with_name("old-career.fm"))
    sync_operation.sync_save(conn, settings, Source(), old_save)
    assert (folder / old_save.name).is_file()
    old_save.rename(save)
    partial = folder / "interrupted.fm.part"
    partial.write_bytes(b"incomplete")
    latest = folder / save.name
    calls = []

    class SnapshotReader(Source):
        def load(self, path: Path) -> Snapshot:
            assert path == latest and not path.samefile(save)
            assert path.read_bytes() == b"a synthetic save"
            calls.append(path)
            return super().load(path)

    sync_operation.sync_save(conn, settings, SnapshotReader())
    assert set(folder.iterdir()) == {latest, user_save}
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "copyfile", lambda *_: pytest.fail("recopied an unchanged save"))
        sync_operation.sync_save(conn, settings, SnapshotReader(), save)
    assert calls == [latest, latest]
    assert save.read_bytes() == b"a synthetic save"
    renamed = save.rename(save.with_name("renamed-career.fm"))
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert set(folder.iterdir()) == {folder / renamed.name, user_save}
    assert user_save.read_bytes() == b"my save"


def test_locked_managed_snapshot_is_recorded_until_a_later_prune_succeeds(
    config_file: Path, conn: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    manifest = settings.paths.data_dir / "snapshots-manifest.json"
    sync_operation.sync_save(conn, settings, Source(), save)
    old = settings.paths.snapshots_dir / save.name
    record = snapshots.ManagedSnapshot.of(old, source=save.resolve())
    assert snapshots.read_manifest(manifest) == {save.name: record}
    renamed = save.rename(save.with_name("renamed.fm"))
    unlink = Path.unlink

    def locked(path: Path, **kwargs: bool) -> None:
        if path == old:
            raise PermissionError("in use")
        unlink(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", locked)
        sync_operation.sync_save(conn, settings, Source(), renamed)
    assert old.is_file()
    latest = snapshots.ManagedSnapshot.of(old.with_name(renamed.name), source=renamed.resolve())
    assert snapshots.read_manifest(manifest) == {save.name: record, renamed.name: latest}
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert not old.exists()
    assert snapshots.read_manifest(manifest) == {renamed.name: latest}


def test_same_named_autosave_updates_the_managed_copy_identity(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    manifest = settings.paths.data_dir / "snapshots-manifest.json"
    copy = settings.paths.snapshots_dir / save.name
    sync_operation.sync_save(conn, settings, Source(), save)
    original = snapshots.ManagedSnapshot.of(copy, source=save.resolve())

    save.write_bytes(b"updated save")
    sync_operation.sync_save(conn, settings, Source(), save)
    assert copy.read_bytes() == save.read_bytes()
    updated = snapshots.ManagedSnapshot.of(copy, source=save.resolve())
    assert updated != original
    assert snapshots.read_manifest(manifest) == {save.name: updated}


@pytest.mark.parametrize("legacy", [False, True], ids=["different-source", "missing-source"])
def test_reuse_requires_the_original_save_path(
    config_file: Path, conn: sqlite3.Connection, tmp_path: Path, monkeypatch, legacy: bool
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    stamp = save.stat()
    sync_operation.sync_save(conn, settings, Source(), save)
    manifest = settings.paths.data_dir / "snapshots-manifest.json"
    if legacy:
        document = json.loads(manifest.read_bytes())
        del document["entries"][0]["source"]
        manifest.write_text(json.dumps(document), encoding="utf-8")
        selected = save
    else:
        selected = tmp_path / "backup" / save.name
        selected.parent.mkdir()
    contents = b"!" * stamp.st_size
    selected.write_bytes(contents)
    os.utime(selected, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))

    class Reader(Source):
        def load(self, path: Path) -> Snapshot:
            assert path == settings.paths.snapshots_dir / save.name
            assert path.read_bytes() == contents
            return super().load(path)

    sync_operation.sync_save(conn, settings, Reader(), selected)
    assert snapshots.read_manifest(manifest)[save.name].source == str(selected.resolve())
    monkeypatch.setattr(shutil, "copyfile", lambda *_: pytest.fail("recopied verified source"))
    sync_operation.sync_save(conn, settings, Reader(), selected)


@pytest.mark.parametrize(("matching", "case"), [(True, "career.fm"), (False, "CAREER.FM")])
def test_same_named_user_save_is_neither_overwritten_nor_adopted(
    config_file: Path, conn: sqlite3.Connection, matching: bool, case: str
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    folder = settings.paths.snapshots_dir
    folder.mkdir(parents=True)
    user_save = folder / case
    if matching:
        shutil.copy2(save, user_save)
    else:
        user_save.write_bytes(b"user's career")
    original = user_save.read_bytes()

    class Reader(Source):
        def load(self, path: Path) -> Snapshot:
            assert path.name.casefold() != user_save.name.casefold()
            assert path.read_bytes() == save.read_bytes()
            value = super().load(path)
            return replace(value, meta=replace(value.meta, file_name=path.name, save_name=""))

    report = sync_operation.sync_save(conn, settings, Reader(), save)
    assert report.career.display_name == save.name
    renamed = save.rename(save.with_name("renamed.fm"))
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert set(folder.iterdir()) == {user_save, folder / renamed.name}
    assert user_save.read_bytes() == original


def test_user_save_differing_only_by_case_survives_later_prunes(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    folder = settings.paths.snapshots_dir
    sync_operation.sync_save(conn, settings, Source(), save)
    user_save = folder / save.name.upper()
    if user_save.exists():
        pytest.skip("requires a case-sensitive filesystem")
    user_save.write_bytes(b"user's career")
    renamed = save.rename(save.with_name("new.fm"))
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert not (folder / save.name).exists()
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert user_save.read_bytes() == b"user's career"


@pytest.mark.parametrize("change", ["replacement", "case variant", "repointed directory"])
def test_sync_redirects_a_formerly_managed_filename_and_preserves_its_new_owner(
    config_file: Path, conn: sqlite3.Connection, tmp_path: Path, change: str
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    sync_operation.sync_save(conn, settings, Source(), save)
    folder = settings.paths.snapshots_dir
    managed = folder / save.name
    info = managed.lstat()
    user_save = managed
    if change == "case variant":
        user_save = folder / save.name.upper()
        if user_save.exists():
            pytest.skip("requires a case-sensitive filesystem")
    if change == "repointed directory":
        folder.rename(tmp_path / "old-snapshots")
        relocated = tmp_path / "user-snapshots"
        relocated.mkdir()
        try:
            folder.symlink_to(relocated, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create directory symlink: {exc}")
    else:
        managed.rename(tmp_path / "old-copy.fm")

    # When the filesystem supplies inodes, only the inode distinguishes the new file.
    contents = b"!" * info.st_size if info.st_ino else b"user save"
    user_save.write_bytes(contents)
    os.utime(user_save, ns=(info.st_atime_ns, info.st_mtime_ns))
    sync_operation.sync_save(conn, settings, Source(), save)
    (redirected,) = folder.glob("kitshot-*.fm")
    assert redirected.read_bytes() == save.read_bytes()
    assert user_save.read_bytes() == contents

    other = save.with_name("other.fm")
    other.write_bytes(b"another career")
    sync_operation.sync_save(conn, settings, Source(), other)
    assert user_save.read_bytes() == contents
    manifest = snapshots.read_manifest(settings.paths.data_dir / "snapshots-manifest.json")
    assert save.name not in manifest
    assert manifest[other.name] == snapshots.ManagedSnapshot.of(
        folder / other.name, source=other.resolve()
    )


def test_sync_with_a_directory_at_the_manifest_path_preserves_unverified_copies(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    manifest = settings.paths.data_dir / "snapshots-manifest.json"
    manifest.mkdir(parents=True)
    folder = settings.paths.snapshots_dir
    folder.mkdir()
    user_save = folder / save.name
    user_save.write_bytes(b"user save")

    sync_operation.sync_save(conn, settings, Source(), save)
    (redirected,) = folder.glob("kitshot-*.fm")
    assert redirected.read_bytes() == save.read_bytes()
    assert user_save.read_bytes() == b"user save"
    assert manifest.is_dir()


def test_sync_save_reads_supplied_snapshot_in_place_and_keeps_other_files(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    supplied = folder / "nested" / "user.fm"
    supplied.parent.mkdir(parents=True)
    supplied.write_bytes(b"user supplied")
    old = folder / "previous.fm"
    old.write_bytes(b"another copy")

    class InPlaceReader(Source):
        def load(self, path: Path) -> Snapshot:
            assert path == supplied
            return super().load(path)

    sync_operation.sync_save(conn, settings, InPlaceReader(), supplied)
    assert supplied.read_bytes() == b"user supplied"
    assert old.read_bytes() == b"another copy"
    assert not (folder / supplied.name).exists()


@pytest.mark.parametrize("mode", ["dry run", "unreadable", "commit failure"])
def test_sync_save_only_prunes_after_successful_commit(
    config_file: Path, conn: sqlite3.Connection, mode: str
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    folder.mkdir(parents=True)
    old = folder / "previous.fm"
    previous_save = save.with_name(old.name)
    previous_save.write_bytes(b"previous snapshot")
    sync_operation.sync_save(conn, settings, Source(), previous_save)

    class Unreadable(Source):
        def load(self, path: Path) -> Snapshot:
            raise SaveReadError("damaged")

    def fail_commit() -> None:
        raise RuntimeError("interrupted commit")

    if mode == "unreadable":
        with pytest.raises(sync_operation.SaveUnreadableError, match="damaged"):
            sync_operation.sync_save(conn, settings, Unreadable(), save)
    elif mode == "commit failure":
        with pytest.raises(RuntimeError, match="interrupted commit"):
            sync_operation.sync_save(conn, settings, Source(), save, before_commit=fail_commit)
    else:
        sync_operation.sync_save(conn, settings, Source(), save, dry_run=True)
    assert old.read_bytes() == b"previous snapshot"


@pytest.mark.parametrize("link", ["hardlink", "symlink", "nested symlink"])
def test_user_supplied_link_to_a_live_save_is_never_parsed_or_pruned(
    config_file: Path, conn: sqlite3.Connection, link: str
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    supplied = settings.paths.snapshots_dir / "different-name.fm"
    supplied.parent.mkdir(parents=True)
    try:
        if link == "hardlink":
            supplied.hardlink_to(save)
        elif link == "symlink":
            supplied.symlink_to(save)
        else:
            directory = supplied.with_name("linked-directory")
            directory.symlink_to(save.parent, target_is_directory=True)
            supplied = directory / save.name
    except OSError as exc:
        pytest.skip(f"cannot create {link}: {exc}")
    with pytest.raises(sync_operation.SaveUnreadableError, match="link"):
        sync_operation.sync_save(conn, settings, Source(), supplied)
    assert supplied.samefile(save)


def test_pruning_cannot_reach_a_games_directory_redirected_during_sync(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    save = save_file(config_file)
    other_game = save.with_name("other.fm")
    other_game.write_bytes(b"other career")
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    sync_operation.sync_save(conn, settings, Source(), other_game)

    def redirect_after_parse() -> None:
        folder.rename(folder.with_name("moved-snapshots"))
        try:
            folder.symlink_to(save.parent, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create directory symlink: {exc}")

    sync_operation.sync_save(conn, settings, Source(), save, before_commit=redirect_after_parse)
    assert other_game.read_bytes() == b"other career"


def test_manual_sync_with_unknown_fm_folder_refuses_a_linked_snapshots_root(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    settings = replace(settings, paths=replace(settings.paths, fm_user_dir=None))
    folder = settings.paths.snapshots_dir
    folder.parent.mkdir(parents=True, exist_ok=True)
    try:
        folder.symlink_to(save.parent, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create a directory symlink: {exc}")

    class MustNotReadLiveSave(Source):
        def load(self, path: Path) -> Snapshot:
            pytest.fail(f"opened a live save: {path}")

    with pytest.raises(sync_operation.SaveUnreadableError, match="snapshots folder"):
        sync_operation.sync_save(conn, settings, MustNotReadLiveSave(), save)
    assert set(save.parent.iterdir()) == {save}
    assert save.read_bytes() == b"a synthetic save"


@pytest.mark.parametrize("link", ["symlink", "junction"])
def test_external_sync_with_unknown_fm_folder_refuses_a_link_even_with_a_manifest_match(
    config_file: Path,
    conn: sqlite3.Connection,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    link: str,
) -> None:
    live = save_file(config_file)
    external = tmp_path / live.name
    external.write_bytes(b"external career")
    settings = load_settings(defaults_path=config_file)
    settings = replace(settings, paths=replace(settings.paths, fm_user_dir=None))
    folder = settings.paths.snapshots_dir
    folder.parent.mkdir(parents=True)
    if link == "symlink":
        try:
            folder.symlink_to(live.parent, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"cannot create directory symlink: {exc}")
    else:
        # A Windows junction is a directory on lstat and resolves to its target.
        folder.mkdir()
        resolve = Path.resolve
        monkeypatch.setattr(
            Path,
            "resolve",
            lambda path, **kw: live.parent if path == folder else resolve(path, **kw),
        )
        monkeypatch.setattr(Path, "is_junction", lambda path: path == folder)
    manifest = settings.paths.data_dir / "snapshots-manifest.json"
    record = snapshots.ManagedSnapshot.of(live)
    snapshots.write_manifest(manifest, {live.name: record})
    partial = live.with_suffix(".fm.part")
    partial.write_bytes(b"must survive")
    original_dir_mtime = live.parent.stat().st_mtime_ns

    with pytest.raises(sync_operation.SaveUnreadableError) as error:
        sync_operation.sync_save(conn, settings, Source(), external)
    assert isinstance(error.value.__cause__, SaveReadError)
    assert set(live.parent.iterdir()) == {live, partial}
    assert live.parent.stat().st_mtime_ns == original_dir_mtime
    assert snapshots.ManagedSnapshot.of(live) == record
    assert live.read_bytes() == b"a synthetic save"
    assert partial.read_bytes() == b"must survive"


@pytest.mark.parametrize("leaf", ["snapshots", "snapshots-manifest.json"])
def test_external_sync_refuses_data_paths_linking_to_the_games_folder(
    config_file: Path, conn: sqlite3.Connection, leaf: str
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    link = settings.paths.data_dir / leaf
    link.parent.mkdir(parents=True)
    try:
        if leaf == "snapshots":
            link.symlink_to(save.parent, target_is_directory=True)
        else:
            link.symlink_to(save)
    except OSError as exc:
        pytest.skip(f"cannot create symlink: {exc}")
    with pytest.raises(UnsafeOutputPath, match="outside FM27"):
        sync_operation.sync_save(conn, settings, Source(), save)
    assert list(save.parent.iterdir()) == [save]
    assert save.read_bytes() == b"a synthetic save"


def test_sync_save_copies_to_a_relocated_snapshots_folder_without_pruning_it(
    config_file: Path, conn: sqlite3.Connection, tmp_path: Path
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    physical = tmp_path / "relocated"
    physical.mkdir()
    folder.parent.mkdir(parents=True)
    try:
        folder.symlink_to(physical, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create directory symlink: {exc}")
    partial = physical / "orphan.fm.part"
    partial.touch()
    sync_operation.sync_save(conn, settings, Source(), save)
    renamed = save.rename(save.with_name("new.fm"))
    sync_operation.sync_save(conn, settings, Source(), renamed)
    assert set(physical.iterdir()) == {physical / save.name, physical / renamed.name, partial}
    assert (physical / renamed.name).read_bytes() == renamed.read_bytes()


def test_pruning_skips_a_replacement_directory_even_when_it_is_not_a_link(
    config_file: Path, conn: sqlite3.Connection
) -> None:
    save = save_file(config_file)
    settings = load_settings(defaults_path=config_file)
    folder = settings.paths.snapshots_dir
    moved = folder.with_name("moved-snapshots")
    user_file = folder / "user.fm"
    other_save = save.with_name(user_file.name)
    other_save.write_bytes(b"previous managed copy")
    sync_operation.sync_save(conn, settings, Source(), other_save)

    def replace_after_parse() -> None:
        folder.rename(moved)
        folder.mkdir()
        user_file.write_bytes(b"keep this save")

    sync_operation.sync_save(conn, settings, Source(), save, before_commit=replace_after_parse)
    assert user_file.read_bytes() == b"keep this save"
    assert (moved / save.name).read_bytes() == b"a synthetic save"


SYNC_WAIT = 10


def _exercise_concurrent_syncs(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    startup_error: RuntimeError | None = None,
    bypass_lock: bool = False,
    corrupt_copy: bool = False,
) -> None:
    settings = load_settings(defaults_path=config_file)
    save = save_file(config_file)
    second_save = save.with_name("second.fm")
    second_save.write_bytes(b"next save")
    folder = settings.paths.snapshots_dir
    lock = settings.paths.data_dir / "sync-snapshots.lock"
    first_events: Queue[str | BaseException] = Queue()
    second_events: Queue[str | BaseException] = Queue()
    start_first = threading.Event()
    read_first = threading.Event()
    probe_again = threading.Event()
    read_again = threading.Event()
    first_parsed = threading.Event()
    threads: list[threading.Thread] = []

    def await_event(events: Queue[str | BaseException], expected: str) -> None:
        try:
            event = events.get(timeout=SYNC_WAIT)
        except Empty:
            pytest.fail(f"sync worker did not report {expected}")
        if isinstance(event, BaseException):
            raise event
        assert event == expected

    class TwoPassSource(Source):
        def load(self, path: Path) -> Snapshot:
            assert path == folder / save.name and not path.samefile(save)
            first_events.put("first read ready")
            assert read_first.wait(SYNC_WAIT)
            assert path.read_bytes() == b"a synthetic save", "first snapshot read was corrupted"
            first_events.put("second read ready")
            assert read_again.wait(SYNC_WAIT)
            assert path.read_bytes() == b"a synthetic save", "second snapshot read was corrupted"
            first_parsed.set()
            return super().load(path)

    class SecondSource(Source):
        def load(self, path: Path) -> Snapshot:
            assert first_parsed.is_set(), "second parser overlapped the first"
            assert path == folder / second_save.name and not path.samefile(second_save)
            assert path.read_bytes() == b"next save"
            second_events.put("second parser entered")
            return super().load(path)

    @contextmanager
    def observe_snapshot_lock(path: Path):
        assert path == lock
        if threading.current_thread() is first:
            if bypass_lock:
                yield
            else:
                with file_lock(path):
                    yield
            return

        # Exercise the actual OS lock while the first parser is poised at each read.
        # If it is free, enter the real second parser immediately and expose the overlap.
        for milestone in ("first read contended", "second read contended"):
            with ExitStack() as held:
                try:
                    held.enter_context(file_lock(path, blocking=False))
                except LockBusy:
                    second_events.put(milestone)
                else:
                    yield
                    return
            if milestone == "first read contended":
                assert probe_again.wait(SYNC_WAIT)
        with file_lock(path):
            yield

    def sync(path: Path, reader: Source, events: Queue[str | BaseException]) -> None:
        try:
            if path == save:
                events.put("starting")
                assert start_first.wait(SYNC_WAIT)
                if startup_error is not None:
                    raise startup_error
            with closing(db.connect(settings.paths.db_path)) as conn:
                sync_operation.sync_save(conn, settings, reader, path)
        except BaseException as exc:  # noqa: BLE001 - relay the original worker error
            events.put(exc)
        else:
            events.put("complete")

    # Open the database once before scheduling contention so the test observes the snapshot
    # lock instead of racing two first-time database migrations.
    db.connect(settings.paths.db_path).close()
    monkeypatch.setattr(sync_operation, "file_lock", observe_snapshot_lock)
    first = threading.Thread(target=sync, args=(save, TwoPassSource(), first_events), daemon=True)
    second = threading.Thread(
        target=sync, args=(second_save, SecondSource(), second_events), daemon=True
    )
    first.start()
    threads.append(first)
    try:
        await_event(first_events, "starting")
        assert not folder.exists()
        start_first.set()
        await_event(first_events, "first read ready")
        second.start()
        threads.append(second)
        await_event(second_events, "first read contended")
        read_first.set()
        await_event(first_events, "second read ready")
        probe_again.set()
        await_event(second_events, "second read contended")
        if corrupt_copy:
            (folder / save.name).write_bytes(b"corrupted copy")
        read_again.set()
        await_event(first_events, "complete")
        await_event(second_events, "second parser entered")
        await_event(second_events, "complete")
    finally:
        for gate in (start_first, read_first, probe_again, read_again):
            gate.set()
        deadline = time.monotonic() + SYNC_WAIT
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        assert all(not thread.is_alive() for thread in threads), "sync worker leaked"
        with file_lock(lock, blocking=False):
            pass

    with closing(db.connect(settings.paths.db_path)) as conn:
        names = list(conn.execute("SELECT save_file FROM sync_runs ORDER BY id"))
    assert [row[0] for row in names] == [save.name, second_save.name]
    assert list(folder.iterdir()) == [folder / second_save.name]
    assert save.read_bytes() == b"a synthetic save"
    assert second_save.read_bytes() == b"next save"


def test_concurrent_syncs_preserve_the_copy_across_parser_passes(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _exercise_concurrent_syncs(config_file, monkeypatch)


def test_concurrent_sync_surfaces_an_early_worker_exception(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    startup_error = RuntimeError("synthetic startup failure")
    with pytest.raises(RuntimeError, match="synthetic startup failure") as raised:
        _exercise_concurrent_syncs(config_file, monkeypatch, startup_error=startup_error)
    assert raised.value is startup_error


@pytest.mark.parametrize(
    ("bypass_lock", "corrupt_copy", "error"),
    [
        pytest.param(True, False, "second parser overlapped the first", id="overlapping-parsers"),
        pytest.param(False, True, "second snapshot read was corrupted", id="corrupted-copy"),
    ],
)
def test_concurrent_sync_detects_a_broken_copy_contract(
    config_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    bypass_lock: bool,
    corrupt_copy: bool,
    error: str,
) -> None:
    with pytest.raises(AssertionError, match=error):
        _exercise_concurrent_syncs(
            config_file, monkeypatch, bypass_lock=bypass_lock, corrupt_copy=corrupt_copy
        )
