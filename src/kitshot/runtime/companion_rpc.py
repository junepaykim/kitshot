"""GPU-side RPC client for the CPU companion child. Pixels cross only in bounded RGB slots."""

from __future__ import annotations

import dataclasses
import logging
import sqlite3
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload
from uuid import uuid4

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.persistence import jobs
from kitshot.platform.pipes import wait_result

if TYPE_CHECKING:
    from PIL.Image import Image

    from kitshot.pipeline.draw_files import CandidateFiles, MasterRecord, SheetInputs


logger = logging.getLogger(__name__)


class CompanionDisconnected(BrokenPipeError):
    """The RPC channel is permanently closed."""


def _error(message: dict) -> Exception:
    kind = message["error_type"]
    body = message.get("error")
    notes = message.get("notes", ())
    if (
        not isinstance(kind, str)
        or not kind
        or not isinstance(body, str)
        or not isinstance(notes, (list, tuple))
        or any(not isinstance(note, str) for note in notes)
        or ("sqlite_errorcode" in message and type(message["sqlite_errorcode"]) is not int)
        or "result" in message
    ):
        raise ValueError("Malformed CPU companion error reply")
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
    exc = error(body)
    if isinstance(exc, sqlite3.OperationalError) and "sqlite_errorcode" in message:
        exc.sqlite_errorcode = message["sqlite_errorcode"]
    for note in notes:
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
            # An admitted operation has no local cancellation: the remote may commit it.
            future.set_running_or_notify_cancel()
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
        except (TypeError, ValueError, OSError):
            logger.warning("Could not send CPU companion request", exc_info=True)
            self.disconnect()
        return future

    def receive(self, message: dict) -> None:
        session = message.get("session")
        if isinstance(session, str) and session and session != self.session:
            return
        number = message.get("id")
        if session != self.session or type(number) is not int or number <= 0:
            self.disconnect()
            raise CompanionDisconnected("CPU companion reply has invalid ownership")

        # Decode before removing the waiter. A malformed body belongs to this request,
        # while disconnect and receive compete for ownership of the pending entry.
        error = None
        try:
            if "error_type" in message:
                error = _error(message)
            elif "result" not in message or any(
                field in message for field in ("error", "notes", "sqlite_errorcode")
            ):
                raise ValueError("Malformed CPU companion result reply")
        except ValueError as exc:
            error = exc

        with self._lock:
            issued = number <= self._next
            future = self._pending.pop(number, None)
        if not issued:
            self.disconnect()
            raise CompanionDisconnected("CPU companion reply has unknown request ID")
        if future is not None:
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(message["result"])

    def idle(self) -> bool:
        with self._lock:
            return not self._closed and not self._pending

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
        self._cpu_session: str | None = None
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
            inputs=inputs.to_wire(),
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

    def runnable(
        self,
        career_id: int,
        selection: JobFilter,
        limit: int,
        *,
        role_models: tuple[str, str, str] | None = None,
        resident_model: str | None = None,
    ) -> list[Job]:
        from kitshot.pipeline.draw_files import job_from_wire

        rows = self.call(
            "runnable",
            career_id=career_id,
            limit=limit,
            groups=sorted(selection.groups) if selection.groups is not None else None,
            my_club_only=selection.my_club_only,
            manual_always=selection.manual_always,
            role_models=role_models,
            resident_model=resident_model,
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
        cpu_session = state.get("cpu_session")
        if cpu_session != self._cpu_session or state["released"] > self._released:
            self._cpu_session = cpu_session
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
