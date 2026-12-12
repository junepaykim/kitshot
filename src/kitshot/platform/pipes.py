"""ASCII JSON lines over child stdin/stdout for the worker and window protocols.

Standard library only; importing this module must not load application dependencies.
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future
from typing import Any, TextIO


def wait_result[T](future: Future[T], *, deadline: float | None = None) -> T:
    """Wait in short intervals so Windows can deliver Ctrl+C to the calling thread."""
    while True:
        timeout = 0.2
        if deadline is not None:
            timeout = max(0.0, min(timeout, deadline - time.monotonic()))
        try:
            return future.result(timeout=timeout)
        except TimeoutError:
            if future.done():
                # The operation may itself have raised TimeoutError or just completed.
                return future.result(timeout=0)
            if deadline is not None and time.monotonic() >= deadline:
                raise


def encode(message: dict[str, Any]) -> str:
    return json.dumps(message, ensure_ascii=True, separators=(",", ":")) + "\n"


def decode(line: str) -> dict[str, Any] | None:
    """One message, or None for a line that is not one."""
    try:
        message = json.loads(line)
    except ValueError:
        return None
    return message if isinstance(message, dict) else None


class JsonWriter:
    """Serialize each JSON line and its flush, including across a child's replacement.

    Callers own broken-pipe handling. The reentrant lock also lets a caller read state and
    send its message under the same lock, so concurrent status reports cannot be reordered.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()

    def send(self, out: TextIO, message: dict[str, Any]) -> None:
        self.send_encoded(out, encode(message))

    def send_encoded(self, out: TextIO, line: str) -> None:
        """Send a line from `encode`, letting callers separate encoding and pipe errors."""
        with self.lock:
            out.write(line)
            out.flush()


class PipeLink:
    """A child's messages to its parent; a parent that stopped reading is not an error.

    Messages are encoded before the lock, so one that cannot be encoded raises. `_lock` is
    the writer's reentrant lock: a caller may hold it to read state and send it in order.
    The first OSError or ValueError (a broken pipe, a closed stream) sets `broken`, and
    later messages are dropped.
    """

    def __init__(self, out: TextIO) -> None:
        self._out = out
        self._writer = JsonWriter()
        self._lock = self._writer.lock
        self.broken = False
        """The parent stopped reading."""

    def send(self, message: dict[str, Any]) -> None:
        text = encode(message)
        with self._lock:
            if self.broken:
                return
            try:
                self._writer.send_encoded(self._out, text)
            except (OSError, ValueError):
                self.broken = True


def drain_lines(stream: Iterable[str], receive: Callable[[str], None]) -> None:
    """Drain a text stream, stripping line endings only; the caller owns logging and errors."""
    for raw in stream:
        receive(raw.rstrip("\r\n"))


def protocol_streams(stdin: TextIO, stdout: TextIO) -> tuple[Iterator[str], TextIO]:
    """The pipe to the parent: commands in, messages out.

    From here on anything else written to stdout (a library's print) goes to stderr, so it
    cannot break a message. Call once, in the child's main thread, before the models load.
    """
    stdout.flush()
    messages = os.fdopen(os.dup(stdout.fileno()), "w", encoding="ascii", newline="\n", buffering=1)
    os.dup2(sys.stderr.fileno(), stdout.fileno())
    return fd_lines(stdin.fileno()), messages


PIPE_POLL_SECONDS = 0.05
"""How often the worker process looks for a command on Windows (`pipe_reader`)."""


def pipe_reader(fd: int, *, poll: float = PIPE_POLL_SECONDS) -> Callable[[], bytes]:
    """A function that returns the next bytes from `fd`, b"" at the end of input.

    On Windows a pipe is not read until something is waiting in it (PeekNamedPipe). A read
    left waiting on a pipe handle holds up every other call on that handle, and loading a
    DLL asks Windows about the standard handles: with a thread waiting on stdin, `import
    torch` stopped inside numpy until the parent next sent a command, which could be never
    (see the pipe-read findings in
    docs/research/windows-and-runtime.md#native-windows-runtime-phase-8-2026-11-13--2026-11-14).
    Elsewhere, and for anything but a pipe, a plain read.
    """
    if os.name != "nt":
        return lambda: os.read(fd, 4096)
    import _winapi
    import msvcrt

    handle = msvcrt.get_osfhandle(fd)
    if _winapi.GetFileType(handle) != _winapi.FILE_TYPE_PIPE:
        return lambda: os.read(fd, 4096)

    def read() -> bytes:
        while True:
            try:
                available, _ = _winapi.PeekNamedPipe(handle, 0)
            except OSError:  # the parent closed its end (ERROR_BROKEN_PIPE): the end
                return b""
            if available:
                return os.read(fd, min(available, 65536))
            time.sleep(poll)

    return read


def fd_lines(fd: int) -> Iterator[str]:
    """The lines read from a file descriptor, without Python's buffered reader.

    The commands are read in a daemon thread that is still waiting when the loop ends. A
    thread waiting inside sys.stdin's buffered reader holds its lock, and the interpreter
    cannot take that lock as it shuts down: it aborts ("could not acquire lock for
    <stdin> at interpreter shutdown", SIGABRT) after a few seconds. A bare `os.read` holds
    no such lock. On Windows the pipe is polled instead of waited on (`pipe_reader`).
    """
    read = pipe_reader(fd)
    pending = b""
    while chunk := read():
        pending += chunk
        *lines, pending = pending.split(b"\n")
        for line in lines:
            yield line.decode("utf-8", errors="replace")
    if pending:
        yield pending.decode("utf-8", errors="replace")
