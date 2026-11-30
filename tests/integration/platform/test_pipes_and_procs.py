"""The shared child-process helpers: a child's message link (pipes.PipeLink), kitshot's own
command lines and the stderr drain (procs.cli_command, procs.drain_to_log)."""

from __future__ import annotations

import io
import sys
import threading
from collections import deque
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from kitshot.platform.pipes import PipeLink, decode
from kitshot.platform.procs import cli_command, drain_to_log


def test_the_link_reenters_its_writers_lock() -> None:
    """Whole lines from many threads are the writer's job (test_process_io.py)."""
    out = io.StringIO()
    link = PipeLink(out)
    assert link._lock is link._writer.lock
    assert isinstance(link._lock, type(threading.RLock()))

    def held() -> None:
        with link._lock:
            link.send({"type": "status"})

    thread = threading.Thread(target=held, daemon=True)
    thread.start()
    thread.join(1.0)
    assert not thread.is_alive(), "send blocked on a lock its caller holds"
    assert decode(out.getvalue()) == {"type": "status"}


@pytest.mark.parametrize("error", [ValueError, BrokenPipeError, OSError])
def test_the_link_writes_once_after_the_parent_stops_reading(error: type[Exception]) -> None:
    writes: list[str] = []

    class Gone(io.StringIO):
        def write(self, s: str) -> int:
            writes.append(s)
            raise error("parent gone")

    link = PipeLink(Gone())
    link.send({"type": "line", "text": "first"})
    assert link.broken
    link.send({"type": "line", "text": "second"})
    assert len(writes) == 1


def test_a_closed_stream_breaks_the_link_but_a_bad_message_still_raises() -> None:
    closed = io.StringIO()
    closed.close()
    link = PipeLink(closed)
    link.send({"type": "line"})
    assert link.broken

    link = PipeLink(io.StringIO())
    with pytest.raises(TypeError):
        link.send({"type": "line", "text": {1}})
    assert not link.broken


def test_cli_command() -> None:
    default = [sys.executable, "-m", "kitshot.cli"]
    assert cli_command(None, "worker") == [*default, "worker"]
    assert cli_command((), "sync-process") == [*default, "sync-process"]
    config = Path("cfg dir") / "x.toml"
    program = ("py", "tests/fake_child.py", "state", "--slow")
    assert cli_command(program, "hardware", "--json", config=config) == [
        *program, "--config", str(config), "hardware", "--json",
    ]  # fmt: skip
    assert cli_command(list(program)) == list(program)


@pytest.mark.parametrize("echo", [False, True])
def test_drain_to_log(echo: bool, capsys: pytest.CaptureFixture[str]) -> None:
    child: Any = SimpleNamespace(stderr=io.StringIO("first\r\nsecond\nthird 100%\n"))
    tail: deque[str] = deque(maxlen=2)
    logged: list[tuple[str, str]] = []
    drain_to_log(
        child, tail, lambda msg, line: logged.append((msg, line)), "sync stderr: ", echo=echo
    )
    assert list(tail) == ["second", "third 100%"]
    assert logged == [("sync stderr: %s", line) for line in ("first", "second", "third 100%")]
    assert capsys.readouterr().err == ("first\nsecond\nthird 100%\n" if echo else "")


def test_drain_to_log_keeps_a_percent_prefix_and_echoes_nowhere_without_stderr(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    child: Any = SimpleNamespace(stderr=io.StringIO("line\n"))
    logged: list[str] = []
    monkeypatch.setattr(sys, "stderr", None)
    drain_to_log(child, deque(), lambda msg, *args: logged.append(msg % args), "50% ", echo=True)
    assert logged == ["50% line"]
