"""CPU companion child process loop: request dispatch, cancellation reader, and state reporting."""

from __future__ import annotations

import dataclasses
import logging
import os
import threading
from collections.abc import Iterable
from concurrent.futures import Future
from contextlib import closing
from datetime import date
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, Any, TextIO

from kitshot.core.job_records import Career, JobFilter
from kitshot.persistence import db, jobs, masks
from kitshot.platform import fm_paths
from kitshot.platform.locking import file_lock
from kitshot.platform.pipes import PipeLink, decode
from kitshot.runtime.companion_process import DRAIN_TIMEOUT, SESSION_ENV
from kitshot.runtime.companion_rpc import exception_fields
from kitshot.runtime.policy import BUSY_TIMEOUT_MS

if TYPE_CHECKING:
    from kitshot.runtime.companion import Companion

logger = logging.getLogger("kitshot.child")


def _dispatch(
    cpu: Companion, method: str, args: dict, claim_cancelled: threading.Event | None = None
) -> Any:
    from kitshot.pipeline.draw_files import MasterRecord, SheetInputs, job_from_wire

    match method:
        case "runnable":
            groups = args["groups"]
            selection = JobFilter(
                groups=frozenset(groups) if groups is not None else None,
                my_club_only=args["my_club_only"],
                manual_always=args["manual_always"],
            )
            models = args.get("role_models")
            return [
                dataclasses.asdict(job)
                for job in cpu.runnable(
                    args["career_id"],
                    selection,
                    args["limit"],
                    role_models=tuple(models) if models is not None else None,
                    resident_model=args.get("resident_model"),
                )
            ]
        case "try_claim":
            career = dict(args["career"])
            if career["game_date"] is not None:
                career["game_date"] = date.fromisoformat(career["game_date"])
            job = cpu.try_claim(
                Career(**career),
                job_from_wire(args["selected"]),
                SheetInputs.from_wire(args["inputs"]),
                active_only=args["active_only"],
                defer_publish=args["defer_publish"],
                cancelled=claim_cancelled,
            )
            return dataclasses.asdict(job) if job is not None else None
        case "slot":
            return cpu.request_slot(**args)
        case "master_ready":
            ready = cpu.master_ready()
            return ready if args.get("wait_for_capacity", True) else ready.done()
        case "ticket_released":
            return cpu.ticket_released(**args)
        case "master":
            return cpu.master(args["claim"], args["slot"], MasterRecord.from_wire(args["record"]))
        case "skip":
            return cpu.skip(job_from_wire(args["job"]))
        case "admit_mask":
            return cpu.admit_mask(**args, cancelled=claim_cancelled)
        case "retry_publish":
            return cpu.retry_publish(
                args.get("career_id"),
                flush_masks=args.get("flush_masks", False),
                only_due=args.get("only_due", False),
                cancelled=claim_cancelled,
            )
        case "cancel_publish":
            return None  # the input thread already interrupted the lock wait
        case "candidate" | "abort" | "start_mask" | "cancel_mask" | "fence" | "drain" | "poll":
            return getattr(cpu, method)(**args)
        case _:
            raise ValueError(f"Unknown companion request {method!r}")


def _answer(link: PipeLink, request: dict, future: Future) -> None:
    reply = {"type": "cpu-reply", "session": request["session"], "id": request["id"]}
    try:
        value = future.result(timeout=0)
        reply["result"] = dataclasses.asdict(value) if dataclasses.is_dataclass(value) else value
    except Exception as exc:  # noqa: BLE001 - preserve failures across the process boundary
        reply.update(exception_fields(exc))
    link.send(reply)


def _report_state(cpu: Companion, link: PipeLink, session: str, stop: threading.Event) -> None:
    """A long GPU draw sends no requests. Report commits and cutout progress independently."""
    last_revision = 0
    while not stop.is_set():
        cpu.unload_idle_masker()
        state = cpu.state()
        if state["revision"] != last_revision:
            link.send({"type": "cpu-state", "session": session, "state": state})
            last_revision = state["revision"]
        stop.wait(0.1)


type _Inbox = Queue[tuple[dict, threading.Event | None] | None]


def _read_cpu_requests(
    commands: Iterable[str], inbox: _Inbox, stopped: threading.Event, session: str
) -> None:
    """Start the orphan's grace period on actual pipe EOF, even while its dispatcher is busy."""
    # The GPU waits for each admission before requesting the next one. Register
    # its event at receipt so cancellation can wake a dispatcher waiting on SQLite.
    cancellation = None
    waiting: threading.Event | None = None
    try:
        for raw in commands:
            request = decode(raw)
            if request is None or request.get("session") != session:
                continue
            cancel = None
            match request:
                case {
                    "method": "try_claim",
                    "args": {"selected": {"id": int(job_id), "revision": int(revision)}},
                }:
                    cancellation = ("abort", f"{job_id}:{revision + 1}")
                    cancel = waiting = threading.Event()
                case {"method": "admit_mask", "args": {"ticket": str(ticket)}}:
                    cancellation = ("cancel_mask", ticket)
                    cancel = waiting = threading.Event()
                case {
                    "method": "retry_publish",
                    "args": {"career_id": int(career_id), "interruptible": True},
                }:
                    cancellation = ("cancel_publish", career_id)
                    cancel = waiting = threading.Event()
                case (
                    {"method": "abort", "args": {"claim": key}}
                    | {"method": "cancel_mask", "args": {"ticket": key}}
                    | {"method": "cancel_publish", "args": {"career_id": key}}
                ):
                    if waiting is not None and cancellation == (request["method"], key):
                        waiting.set()
                case {"method": "fence" | "drain" | "shutdown"} if waiting:
                    waiting.set()
            # An abort still runs in FIFO order to release a claim that won the race.
            inbox.put((request, cancel))
    finally:
        if waiting is not None:
            waiting.set()
        inbox.put(None)
        if not stopped.wait(DRAIN_TIMEOUT):
            logger.error("CPU companion drain incomplete after parent EOF")
            os._exit(2)


def serve_companion(
    db_path: Path, defaults_path: Path | None, commands: Iterable[str], out: TextIO
) -> None:
    from kitshot.persistence.settings import load_paths, load_settings
    from kitshot.pipeline.reclassification import reconcile_facepacks, reconcile_human_managers
    from kitshot.runtime.companion import Companion

    link = PipeLink(out)
    session = os.environ[SESSION_ENV]
    paths = load_paths(defaults_path)
    from kitshot.setup.models import apply_worker_cache_env

    apply_worker_cache_env(paths.model_cache_dir)  # before the cutout model loads (FEAT-015)
    if paths.db_path.resolve() != db_path.resolve():
        raise ValueError("companion database differs from the configured Kitshot data directory")
    inbox: _Inbox = Queue()
    stopped = threading.Event()
    threading.Thread(
        target=_read_cpu_requests,
        args=(commands, inbox, stopped, session),
        daemon=True,
        name="kitshot-companion-input",
    ).start()
    # A parent can itself crash. Its replacement must wait for the orphan CPU's EOF drain
    # before reclaiming running rows or reusing the old session's file names.
    ownership = db_path.parent / "worker-companion.lock"
    fm_paths.require_outside_fm(paths.fm_user_dir, ownership)
    if ownership.is_symlink():
        raise ValueError("CPU companion lock must be inside Kitshot data")
    with file_lock(ownership):
        with closing(db.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)) as conn:
            jobs.requeue_stale(conn)
            with db.transaction(conn):
                masks.recover(conn)
                settings = load_settings(conn, defaults_path)
                reconcile_human_managers(conn, settings)
                reconcile_facepacks(conn, settings)

        def log(message: str, level: str = "info") -> None:
            link.send({"type": "cpu-log", "session": session, "message": message, "level": level})

        cpu = Companion(db_path, defaults_path, log=log)
        stop = threading.Event()
        reporter = threading.Thread(
            target=_report_state,
            args=(cpu, link, session, stop),
            name="kitshot-cpu-status",
            daemon=True,
        )
        reporter.start()
        try:
            shutdown_id = None
            abandon = True  # EOF or Quit leaves interrupted jobs for startup recovery.
            for request, claim_cancelled in iter(inbox.get, None):
                if request.get("method") == "shutdown":
                    shutdown_id = request["id"]
                    abandon = request["args"].get("abandon", True)
                    break
                try:
                    result = _dispatch(cpu, request["method"], request["args"], claim_cancelled)
                except Exception as exc:  # noqa: BLE001 - preserve failures across the process boundary
                    future = Future()
                    future.set_exception(exc)
                else:
                    if isinstance(result, Future):
                        result.add_done_callback(lambda f, req=request: _answer(link, req, f))
                        continue
                    future = Future()
                    future.set_result(result)
                _answer(link, request, future)
            cpu.drain(abandon=abandon)
            state = cpu.poll()
        finally:
            stop.set()
            reporter.join()
            cpu.close()
        link.send({"type": "drained", "session": session, "id": shutdown_id, "result": state})
        stopped.set()
