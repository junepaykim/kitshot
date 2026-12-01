"""The CPU child's pipe protocol. Pixels cross the boundary only in bounded RGB slots."""

from __future__ import annotations

import dataclasses
import logging
import os
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, Any, TextIO, overload
from uuid import uuid4

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.persistence import db, jobs, masks
from kitshot.platform import fm_paths, procs
from kitshot.platform.locking import file_lock
from kitshot.platform.pipes import JsonWriter, PipeLink, decode, encode, wait_result
from kitshot.runtime.policy import BUSY_TIMEOUT_MS

if TYPE_CHECKING:
    from PIL.Image import Image

    from kitshot.pipeline.draw_files import CandidateFiles, MasterRecord, SheetInputs
    from kitshot.runtime.companion import Companion
    from kitshot.runtime.contracts import LogFn

logger = logging.getLogger("kitshot.child")

DRAIN_TIMEOUT = 30.0
SESSION_ENV = "KITSHOT_WORKER_SESSION"


class CompanionDisconnected(BrokenPipeError):
    """The RPC channel is permanently closed."""


def _error(message: dict) -> Exception:
    kind = message["error_type"]
    error = {
        "JobGone": jobs.JobGone,
        "OperationalError": sqlite3.OperationalError,
        "BrokenPipeError": BrokenPipeError,
        "CompanionDisconnected": CompanionDisconnected,
        "ConnectionError": ConnectionError,
        "ConnectionAbortedError": ConnectionAbortedError,
        "ConnectionRefusedError": ConnectionRefusedError,
        "ConnectionResetError": ConnectionResetError,
        "OSError": OSError,
        "FileNotFoundError": FileNotFoundError,
        "PermissionError": PermissionError,
        "ValueError": ValueError,
    }.get(kind, RuntimeError)
    exc = error(message["error"])
    if isinstance(exc, sqlite3.OperationalError) and "sqlite_errorcode" in message:
        exc.sqlite_errorcode = message["sqlite_errorcode"]
    for note in message.get("notes", ()):
        exc.add_note(note)
    return exc


def exception_fields(exc: Exception) -> dict[str, Any]:
    fields = {
        "error_type": type(exc).__name__,
        "error": str(exc),
        "notes": getattr(exc, "__notes__", ()),
    }
    if isinstance(exc, sqlite3.OperationalError) and hasattr(exc, "sqlite_errorcode"):
        fields["sqlite_errorcode"] = exc.sqlite_errorcode
    return fields


class Requests:
    """Match concurrent replies by ID. Disconnect wakes every blocked producer or consumer."""

    def __init__(self, send: Callable[[dict], None], session: str) -> None:
        self.send = send
        self.session = session
        self._lock = threading.Lock()
        self._pending: dict[int, Future] = {}
        self._next = 0
        self._closed = False

    def request(self, method: str, **args: Any) -> Future:
        with self._lock:
            if self._closed:
                raise CompanionDisconnected("CPU companion disconnected")
            self._next += 1
            number = self._next
            future = self._pending[number] = Future()
        try:
            self.send(
                {
                    "type": "cpu-request",
                    "session": self.session,
                    "id": number,
                    "method": method,
                    "args": args,
                }
            )
        except (ValueError, OSError):
            self.disconnect()
        return future

    def receive(self, message: dict) -> None:
        if message["session"] != self.session:
            return
        with self._lock:
            future = self._pending.pop(message["id"], None)
        if future is not None:
            if "error_type" in message:
                future.set_exception(_error(message))
            else:
                future.set_result(message.get("result"))

    def disconnect(self) -> None:
        with self._lock:
            self._closed = True
            pending, self._pending = self._pending, {}
        for future in pending.values():
            future.set_exception(CompanionDisconnected("CPU companion disconnected"))


class RemoteFiles:
    def __init__(
        self, remote: RemoteCompanion, job: Job, on_backpressure: Callable[[], None] | None
    ) -> None:
        self.remote = remote
        self.on_backpressure = on_backpressure
        self.claim = f"{job.id}:{job.revision}"

    def _await_capacity(self, method: str, **args: Any) -> Any:
        if self.on_backpressure is not None:
            # The allocator can grant a free slot in this first round trip. Only an
            # explicit capacity miss parks the tagger on the GPU's drawing thread.
            granted = self.remote.call(method, **args, wait_for_capacity=False)
            if granted:
                return granted
            self.on_backpressure()
        return self.remote.call(method, **args)

    def _transfer(self, kind: str, image: Image) -> str:
        from kitshot.runtime.pixel_slots import write_slot

        slot = self._await_capacity(
            "slot", claim=self.claim, kind=kind, width=image.width, height=image.height
        )
        write_slot(self.remote.data_dir, slot, image)
        return slot

    def candidate(self, path: str, image: Image, aspect: str) -> Future[CandidateFiles]:
        from kitshot.pipeline.draw_files import CandidateFiles

        slot = self._transfer("candidate", image)
        reply = self.remote.requests.request(
            "candidate", claim=self.claim, slot=slot, path=path, aspect=aspect
        )
        result: Future[CandidateFiles] = Future()

        def done(future: Future) -> None:
            try:
                result.set_result(CandidateFiles(**future.result(timeout=0)))
            except Exception as exc:  # noqa: BLE001 - preserve failures across the process boundary
                result.set_exception(exc)

        reply.add_done_callback(done)
        return result

    def master(self, record: MasterRecord, image: Image | None) -> None:
        if image is None:
            self._await_capacity("master_ready")
        slot = self._transfer("master", image) if image is not None else None
        self.remote.call("master", claim=self.claim, slot=slot, record=record.to_wire())


class RemoteCompanion:
    """The same acknowledged operations are used by the supervised GPU and batch CLI."""

    def __init__(self, requests: Requests, data_dir: Path) -> None:
        self.requests = requests
        self.data_dir = data_dir
        self._released = 0
        self._next_release: Future[None] | None = None
        self._interrupted_polls: deque[Future] = deque()

    def call(self, method: str, **args: Any) -> Any:
        return wait_result(self.requests.request(method, **args))

    def try_claim(
        self,
        career: Career,
        job: Job,
        inputs: SheetInputs,
        *,
        active_only: bool = True,
        defer_publish: bool = False,
        wait: Callable[[Future], bool] | None = None,
    ) -> Job | None:
        from kitshot.pipeline.draw_files import job_from_wire

        record = dataclasses.asdict(career)
        record["game_date"] = career.game_date.isoformat() if career.game_date else None
        reply = self.requests.request(
            "try_claim",
            career=record,
            selected=dataclasses.asdict(job),
            inputs=dataclasses.asdict(inputs),
            active_only=active_only,
            defer_publish=defer_publish,
        )
        if wait is not None and not wait(reply):
            self.cancel_claim(job)
            raise jobs.JobGone(f"Admission of job {job.id} was interrupted")
        result = wait_result(reply)
        return job_from_wire(result) if result is not None else None

    def cancel_claim(self, selected: Job) -> None:
        # jobs.claim increments the selected revision once. FIFO delivery fences that
        # attempt even if its success reply crosses Pause or Quit on the other pipe.
        self.requests.request(
            "abort",
            claim=f"{selected.id}:{selected.revision + 1}",
            error="interrupted before rendering",
        )

    def files(self, job: Job, *, on_backpressure: Callable[[], None] | None = None) -> RemoteFiles:
        return RemoteFiles(self, job, on_backpressure)

    def runnable(self, career_id: int, selection: JobFilter, limit: int) -> list[Job]:
        from kitshot.pipeline.draw_files import job_from_wire

        rows = self.call(
            "runnable",
            career_id=career_id,
            limit=limit,
            groups=sorted(selection.groups) if selection.groups is not None else None,
            my_club_only=selection.my_club_only,
            manual_always=selection.manual_always,
        )
        return [job_from_wire(row) for row in rows]

    def skip(self, job: Job) -> str | None:
        return self.call("skip", job=dataclasses.asdict(job))

    def abort(self, job: Job, error: str = "interrupted") -> None:
        self.call("abort", claim=f"{job.id}:{job.revision}", error=error)

    @overload
    def poll(self) -> dict: ...

    @overload
    def poll(self, *, wait: Callable[[Future], bool] | None) -> dict | None: ...

    def poll(self, *, wait: Callable[[Future], bool] | None = None) -> dict | None:
        # A poll consumes completion events. Resume must collect the same reply
        # if Pause interrupted the wait while the companion was starting.
        try:
            reply = self._interrupted_polls.popleft()
        except IndexError:
            reply = None
        if reply is None:
            reply = self.requests.request("poll")
        if wait is not None and not wait(reply):
            self._interrupted_polls.appendleft(reply)
            return None
        state = wait_result(reply)
        if state["released"] > self._released:
            self._released = state["released"]
            self._next_release = None
        return state

    def ticket_released(self) -> Future[None]:
        """One subscription per observed release, even if controls wake a waiting worker."""
        if self._next_release is None:
            self._next_release = self.requests.request("ticket_released", since=self._released)
        return self._next_release

    def admit_mask(
        self, career_id: int, *, wait: Callable[[Future], bool] | None = None
    ) -> bool | None:
        """Return True if a mask started, False if unavailable, or None on interruption."""
        ticket = uuid4().hex
        reply = self.requests.request("admit_mask", career_id=career_id, ticket=ticket)
        if wait is not None and not wait(reply):
            self.requests.request("cancel_mask", ticket=ticket)
            return None
        reserved = wait_result(reply)
        if reserved:
            return self.call("start_mask", ticket=ticket)
        return reserved

    def retry_publish(
        self,
        career_id: int | None = None,
        *,
        flush_masks: bool = False,
        wait: Callable[[Future], bool] | None = None,
    ) -> bool | None:
        """Return None when a control interrupts the wait. An admitted pack finishes on the CPU."""
        reply = self.requests.request(
            "retry_publish",
            career_id=career_id,
            flush_masks=flush_masks,
            interruptible=wait is not None,
        )
        if wait is not None and not wait(reply):
            if career_id is not None:  # only startup reconciliation needs the SQLite write lock
                self.requests.request("cancel_publish", career_id=career_id)
            return None
        return wait_result(reply)

    def drain(self) -> None:
        self.call("drain")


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
            return [
                dataclasses.asdict(job)
                for job in cpu.runnable(args["career_id"], selection, args["limit"])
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


class CompanionChild:
    """One CPU process. Its stdout reader remains independent of the GPU reader and controls."""

    def __init__(
        self,
        command: Sequence[str],
        db_path: Path,
        *,
        disconnected: Callable[[], None] | None = None,
        state_changed: Callable[[dict], None] | None = None,
        log: LogFn | None = None,
        echo_stderr: bool = True,
    ) -> None:
        from kitshot.runtime.companion import cpu_environment

        session = uuid4().hex
        self.process = procs.popen_json(
            command,
            detached=True,
            env={
                **os.environ,
                **cpu_environment(),
                SESSION_ENV: session,
                "KITSHOT_COMPANION_DB": str(db_path),
                "PYTHONIOENCODING": "utf-8",
            },
        )
        self.requests = Requests(self._send, session)
        self._drained: Future[dict] = Future()
        self.remote = RemoteCompanion(self.requests, db_path.parent)
        self._writer = JsonWriter()
        self._outbox: Queue[str | None] = Queue()
        self._state_changed = state_changed
        self._log = log
        self._disconnected = disconnected
        self._stopping = threading.Event()
        self._sender = threading.Thread(
            target=self._write, name="kitshot-companion-writer", daemon=True
        )
        self._reader = threading.Thread(
            target=self._read, name="kitshot-companion-reader", daemon=True
        )
        self._stderr = threading.Thread(
            target=procs.drain_to_log,
            args=(self.process, deque(maxlen=20), logger.info, "companion: "),
            kwargs={"echo": echo_stderr},
            name="kitshot-companion-stderr",
            daemon=True,
        )
        self._sender.start()
        self._stderr.start()
        self._reader.start()

    def _send(self, message: dict) -> None:
        # Both normal requests and shutdown can arrive while the CPU process isn't reading.
        # Leave the supervisor free to reap the GPU and time out the companion drain.
        self._outbox.put(encode(message))

    def _write(self) -> None:
        assert self.process.stdin is not None
        try:
            for line in iter(self._outbox.get, None):
                self._writer.send_encoded(self.process.stdin, line)
        except (OSError, ValueError):
            self.requests.disconnect()

    def _read(self) -> None:
        assert self.process.stdout is not None
        try:
            for raw in self.process.stdout:
                message = decode(raw)
                if not message or message.get("session") != self.requests.session:
                    continue
                match message.get("type"):
                    case "drained":
                        self._drained.set_result(message["result"])
                        self.requests.receive(message)
                    case "cpu-reply":
                        self.requests.receive(message)
                    case "cpu-state" if self._state_changed is not None:
                        self._state_changed(message["state"])
                    case "cpu-log" if self._log is not None:
                        self._log(message["message"], message["level"])
        finally:
            self._outbox.put(None)
            if not self._drained.done():
                self._drained.set_exception(
                    BrokenPipeError("CPU companion exited before drain acknowledgement")
                )
            self.requests.disconnect()
            if not self._stopping.is_set() and self._disconnected is not None:
                self._disconnected()

    def close(self, timeout: float = DRAIN_TIMEOUT, *, abandon: bool = True) -> dict:
        """Return the final poll only upon a drain acknowledgement. Always reap the process."""
        self._stopping.set()
        try:
            deadline = time.monotonic() + timeout
            if (
                not self._drained.done()
                and self.process.stdin is not None
                and not self.process.stdin.closed
            ):
                self.requests.request("shutdown", abandon=abandon)
            state = wait_result(self._drained, deadline=deadline)
            self.process.wait(max(0.0, deadline - time.monotonic()))
            return state
        finally:
            if self.process.poll() is None:
                self.process.kill()
            self.process.wait()
            self._sender.join()
            self._reader.join()
            self._stderr.join()
            procs.close_streams(self.process.stdin, self.process.stdout, self.process.stderr)


@contextmanager
def companion_client(
    db_path: Path,
    defaults_path: Path | None,
    *,
    log: LogFn | None = None,
    disconnected: Callable[[], None] | None = None,
    abandon: bool = True,
    on_drained: Callable[[dict], None] | None = None,
) -> Iterator[RemoteCompanion]:
    """Own a CPU endpoint under the caller's worker.lock and collect its shutdown reply."""
    command = procs.cli_command(None, "companion", config=defaults_path)
    cpu = CompanionChild(command, db_path, log=log, disconnected=disconnected)
    try:
        yield cpu.remote
    except BaseException as original:
        try:
            cpu.close()
        except BaseException as secondary:  # noqa: BLE001 - preserve the interrupted draw
            original.add_note(
                f"CPU companion cleanup also failed: {type(secondary).__name__}: {secondary}"
            )
        raise
    else:
        state = cpu.close(abandon=abandon)
        if on_drained is not None:
            on_drained(state)
