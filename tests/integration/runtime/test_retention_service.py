"""Committed mutations, idle deadlines and resumable migration on the service connection."""

import json
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from queue import Empty, Queue
from unittest.mock import patch

import pytest
from support.portrait_io import portrait_io

from kitshot.core.retention import RETENTION_GRACE_SECONDS
from kitshot.persistence import db, retention_events
from kitshot.persistence.retention import reconcile_retention
from kitshot.runtime import retention_service
from kitshot.runtime.retention_service import RetentionService
from kitshot.runtime.worker_process import WorkerProxy


def _owner(conn: sqlite3.Connection) -> None:
    conn.execute(
        "INSERT INTO careers(id,key,display_name,fingerprint,created_at,updated_at)"
        " VALUES(1,'career','Career','x','0','0')"
    )
    conn.execute("INSERT INTO portrait_retention_owners(id,career_id,unique_id) VALUES(1,1,7)")


def test_committed_queue_wakes_once_rollback_keeps_original_deadline_and_idle_is_db_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.db"
    service = RetentionService(path, tmp_path, clock=lambda: 100, fallback_seconds=3600)
    polls: Queue[tuple[int | None, int]] = Queue()
    run = retention_service.run_due_batch

    def observe(conn, *args, **kwargs):
        count = run(conn, *args, **kwargs)
        due = conn.execute("SELECT MIN(scheduled_at) FROM portrait_cleanup").fetchone()[0]
        polls.put((due, threading.get_ident()))
        return count

    monkeypatch.setattr(retention_service, "run_due_batch", observe)
    with closing(db.connect(path)) as foreground:
        _owner(foreground)
        foreground.execute(
            "INSERT INTO images(id,career_id,unique_id,retention_owner,version,reason,group_name,"
            " model,prompt,negative_prompt,seed,created_at) VALUES(1,1,7,1,1,'redraw','a','m','p','n',1,'0')"
        )
        with portrait_io(monkeypatch, tmp_path) as file_calls:
            service.start()
            try:
                first, thread = polls.get(timeout=5)
                assert first is None and thread != threading.get_ident()
                with db.transaction(foreground):
                    for now in range(200, 205):
                        reconcile_retention(foreground, 1, changed=[1], now=now)
                    with pytest.raises(Empty):
                        polls.get(timeout=0.1)
                deadline = 200 + RETENTION_GRACE_SECONDS
                assert polls.get(timeout=5) == (deadline, thread)
                with db.transaction(foreground, rollback=True):
                    foreground.execute("UPDATE images SET held='studio' WHERE id=1")
                    reconcile_retention(foreground, 1, changed=[1])
                    assert not foreground.execute("SELECT 1 FROM portrait_cleanup").fetchone()
                with pytest.raises(Empty):
                    polls.get(timeout=0.1)
                service.wake()
                assert polls.get(timeout=5) == (deadline, thread)
                with db.transaction(foreground):
                    foreground.execute("UPDATE images SET held='studio' WHERE id=1")
                    reconcile_retention(foreground, 1, changed=[1])
                assert polls.get(timeout=5) == (None, thread)
            finally:
                service.stop()
            assert file_calls == []
        assert not service.running


def test_service_sleeps_until_first_deadline_then_uses_fallback(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    service = RetentionService(path, tmp_path, clock=lambda: 120.25, fallback_seconds=20)
    sleeps: Queue[float] = Queue()
    wait = service._wake.wait

    def observe_wait(delay):
        sleeps.put(delay)
        return wait(delay)

    with closing(db.connect(path)) as foreground:
        _owner(foreground)
        foreground.execute(
            "INSERT INTO images(id,career_id,unique_id,retention_owner,version,reason,group_name,"
            " model,prompt,negative_prompt,seed,created_at) VALUES(1,1,7,1,1,'redraw','a','m','p','n',1,'0')"
        )
        foreground.execute(
            "INSERT INTO portrait_cleanup(image_id,action,phase,eligible_at,scheduled_at)"
            " VALUES(1,'delete_version','waiting',0,127)"
        )
        with patch.object(service._wake, "wait", side_effect=observe_wait):
            service.start()
            try:
                assert sleeps.get(timeout=5) == 6.75
                foreground.execute("UPDATE portrait_cleanup SET scheduled_at=150")
                service.wake()
                assert sleeps.get(timeout=5) == 20
            finally:
                service.stop()


def test_child_commit_signals_wake_on_success_failure_and_drain_once(tmp_path: Path) -> None:
    wakes = []
    proxy = WorkerProxy(
        ["unused"], db_path=tmp_path / "state.db", on_portrait_commit=lambda: wakes.append(True)
    )
    state = {
        "revision": 1,
        "stage": "finalize",
        "pending": 2,
        "done": 0,
        "failed": 0,
        "completed": 0,
        "error": None,
    }
    proxy._observe(state)
    assert not wakes
    for field in ("done", "failed", "completed"):
        state.update(revision=state["revision"] + 1)
        state[field] = 1
        proxy._observe(state)
        proxy._observe(state)  # poll and asynchronous CPU report can contain the same revision
    assert len(wakes) == 3


def test_installation_alias_notifies_only_its_own_database(tmp_path: Path) -> None:
    path = tmp_path / "state.db"
    other_path = tmp_path / "other.db"
    alias = tmp_path / "alias.db"
    try:
        alias.symlink_to(path)
    except OSError as exc:
        pytest.skip(f"Cannot create the database alias on this platform: {exc}")
    wake, other = threading.Event(), threading.Event()
    with (
        retention_events.listen(alias, wake),
        retention_events.listen(other_path, other),
        closing(db.connect(path)) as conn,
    ):
        with db.transaction(conn):
            retention_events.portrait_changed(conn)
            assert not wake.is_set()
        assert wake.is_set() and not other.is_set()


def test_manual_wake_retries_connection_error_and_shutdown_joins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.db"
    service = RetentionService(path, tmp_path, fallback_seconds=3600)
    failed, recovered = threading.Event(), threading.Event()
    connect = db.connect
    run = retention_service.run_due_batch

    def retry_path(*args, **kwargs):
        if not failed.is_set():
            failed.set()
            raise sqlite3.OperationalError("temporarily busy")
        return connect(*args, **kwargs)

    def observe(*args, **kwargs):
        result = run(*args, **kwargs)
        recovered.set()
        return result

    monkeypatch.setattr(db, "connect", retry_path)
    monkeypatch.setattr(retention_service, "run_due_batch", observe)
    service.start()
    try:
        assert failed.wait(5)
        service.wake()
        assert recovered.wait(5)
    finally:
        service.stop()
    assert not service.running


def test_service_resumes_large_backfill_one_committed_batch_per_iteration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "state.db"
    with closing(db.connect(path)) as foreground:
        _owner(foreground)
        foreground.execute(
            "WITH RECURSIVE ids(i) AS (VALUES(1) UNION ALL SELECT i+1 FROM ids WHERE i<700)"
            " INSERT INTO players(career_id,unique_id,name,ca,is_newgen,in_scope,at_my_club,"
            " in_my_league,in_continental,academy) SELECT 1,i,'Person',1,1,1,0,0,0,0 FROM ids"
        )
        foreground.execute(
            "UPDATE portrait_retention_backfill SET pass='owners',cursor_key=NULL,upper_bounds=?",
            (json.dumps({"players": 700, "images": 0, "imports": 0, "custom": 0}),),
        )
        with closing(db.connect(path)) as cli:
            assert (
                cli.execute("SELECT pass FROM portrait_retention_backfill").fetchone()[0] != "done"
            )

        complete = threading.Event()
        cursors = []
        run = retention_service.run_due_batch

        def observe(conn, *args, **kwargs):
            assert not conn.in_transaction
            cursor = foreground.execute(
                "SELECT pass,cursor_key FROM portrait_retention_backfill"
            ).fetchone()
            cursors.append(tuple(cursor))
            if cursor[0] == "done":
                complete.set()
            return run(conn, *args, **kwargs)

        monkeypatch.setattr(retention_service, "run_due_batch", observe)
        service = RetentionService(path, tmp_path)
        service.start()
        try:
            assert complete.wait(10)
        finally:
            service.stop()
        assert sum(stage == "owners" for stage, _ in cursors) >= 2
        assert cursors[-1] == ("done", None)
