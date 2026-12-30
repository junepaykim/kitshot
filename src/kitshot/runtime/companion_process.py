"""Parent-side supervisor handle for the CPU companion child process."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING
from uuid import uuid4

from kitshot.platform import procs
from kitshot.platform.pipes import JsonWriter, decode, encode, wait_result
from kitshot.runtime.companion_rpc import CompanionDisconnected, RemoteCompanion, Requests

if TYPE_CHECKING:
    from kitshot.runtime.contracts import LogFn

logger = logging.getLogger("kitshot.child")

DRAIN_TIMEOUT = 30.0
SESSION_ENV = "KITSHOT_WORKER_SESSION"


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
        env: Mapping[str, str] | None = None,
    ) -> None:
        """`env`: the environment to start from (the model folder's, FEAT-015); None: this
        process's own."""
        from kitshot.runtime.cpu_budget import cpu_environment

        session = uuid4().hex
        self.process = procs.popen_json(
            command,
            detached=True,
            env={
                **(os.environ if env is None else env),
                **cpu_environment(),
                SESSION_ENV: session,
                "KITSHOT_COMPANION_DB": str(db_path),
                "PYTHONIOENCODING": "utf-8",
            },
        )
        self.requests = Requests(self._send, session)
        self._drained: Future[dict] = Future()
        self._shutdown_id: int | None = None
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
        if message["method"] == "shutdown":
            self._shutdown_id = message["id"]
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
                if message is None:
                    raise CompanionDisconnected("Invalid CPU companion message")
                if message.get("type") == "cpu-reply":
                    self.requests.receive(message)
                    continue
                session = message.get("session")
                if isinstance(session, str) and session and session != self.requests.session:
                    continue
                if session != self.requests.session:
                    raise CompanionDisconnected("CPU companion message has invalid session")
                match message.get("type"):
                    case "drained":
                        # EOF on the child's input also produces a drain report, with
                        # an explicit null ID and no shutdown request to settle.
                        number = message.get("id")
                        eof_drain = "id" in message and number is None and self._shutdown_id is None
                        if (
                            not (eof_drain or (type(number) is int and number == self._shutdown_id))
                            or not isinstance(message.get("result"), dict)
                            or any(
                                field in message
                                for field in ("error_type", "error", "notes", "sqlite_errorcode")
                            )
                        ):
                            raise CompanionDisconnected("Invalid CPU companion drain reply")
                        if not self._drained.done():
                            if not eof_drain:
                                self.requests.receive(message)
                            self._drained.set_result(message["result"])
                    case "cpu-state":
                        if self._state_changed is not None:
                            self._state_changed(message["state"])
                    case "cpu-log":
                        if self._log is not None:
                            self._log(message["message"], message["level"])
                    case _:
                        raise CompanionDisconnected("Invalid CPU companion message type")
        except (OSError, ValueError):
            logger.warning("CPU companion reply channel closed", exc_info=True)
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
