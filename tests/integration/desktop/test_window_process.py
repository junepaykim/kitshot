"""The dashboard's window in a process of its own (app_window.WindowProcess and child_main):
the pipe protocol both ways, in real processes, with a stand-in for pywebview
(fake_window_child.py)."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from support.paths import TESTS

from kitshot.desktop import app_window
from kitshot.desktop.app_window import NO_WEBVIEW2, WindowProcess

URL = "http://127.0.0.1:8765/"


def wait_for(check: Callable[[], bool], timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


class Seen:
    def __init__(self) -> None:
        self.hidden = 0
        self.unavailable: list[str] = []


def window(tmp_path: Path, mode: str, *, hidden: bool = False) -> tuple[WindowProcess, Seen, Path]:
    notes = tmp_path / "notes.txt"
    seen = Seen()

    def command(url: str, hide: bool) -> list[str]:
        script = str(TESTS / "fake_window_child.py")
        return [
            sys.executable,
            script,
            str(notes),
            mode,
            "--url",
            url,
            *(["--hidden"] if hide else []),
        ]

    def hid() -> None:
        seen.hidden += 1

    w = WindowProcess(
        URL, hidden=hidden, on_hide=hid, on_unavailable=seen.unavailable.append, command=command
    )
    return w, seen, notes


def lines(notes: Path) -> list[str]:
    return notes.read_text(encoding="utf-8").splitlines() if notes.exists() else []


def test_show_browse_and_quit_through_the_pipe(tmp_path: Path) -> None:
    w, seen, notes = window(tmp_path, "ok")
    w.start()
    assert w.ready.wait(20)
    assert lines(notes) == [f"window {URL} hidden=False"]
    w.show()
    wait_for(lambda: "show" in lines(notes))
    chosen = w.browse(r"C:\Users\me")
    assert chosen == r"C:\Users\me\Documents\Sports Interactive\Football Manager 27"
    assert w.browse("cancel") is None  # the dialog was cancelled
    assert w.browse(None) is not None
    assert [x for x in lines(notes) if x.startswith("browse")] == [
        r"browse C:\Users\me",
        "browse cancel",
        "browse None",
    ]
    w.destroy()
    assert lines(notes)[-1] == "closed"
    assert w.available and seen.unavailable == [] and w.starts == 1


def test_started_in_the_tray_the_window_is_hidden(tmp_path: Path) -> None:
    w, _, notes = window(tmp_path, "ok", hidden=True)
    w.start()
    assert w.ready.wait(20)
    assert lines(notes) == [f"window {URL} hidden=True"]
    w.destroy()


def test_closing_the_window_tells_the_app(tmp_path: Path) -> None:
    w, seen, _ = window(tmp_path, "hide")
    w.start()
    wait_for(lambda: seen.hidden == 1)
    w.destroy()


def test_without_webview2_there_is_no_window(tmp_path: Path) -> None:
    w, seen, notes = window(tmp_path, "nowebview")
    w.start()
    wait_for(lambda: seen.unavailable == [NO_WEBVIEW2])
    assert not w.available
    w.show()  # nothing to show: the app uses the browser
    time.sleep(0.3)
    assert w.starts == 1 and lines(notes) == []
    assert w.browse(None) is None
    w.destroy()


def test_a_window_process_that_ended_is_started_again_by_show(tmp_path: Path) -> None:
    w, seen, notes = window(tmp_path, "ok")
    w.start()
    assert w.ready.wait(20)
    first = w._child
    assert first is not None
    first.kill()  # as Task Manager would
    wait_for(lambda: first.poll() is not None)
    time.sleep(0.2)  # the reader notes the end
    w.show()
    wait_for(lambda: w.ready.is_set() and w.starts == 2)
    assert lines(notes)[-1] == f"window {URL} hidden=False"  # a new one, shown
    assert seen.unavailable == []
    w.destroy()


def test_a_window_that_cannot_start_twice_gives_way_to_the_browser(tmp_path: Path) -> None:
    w, seen, _ = window(tmp_path, "crash")
    w.start()
    wait_for(lambda: w._child is not None and w._child.poll() is not None)
    time.sleep(0.2)
    assert seen.unavailable == []  # once may be bad luck
    w.show()
    wait_for(lambda: seen.unavailable != [])
    assert seen.unavailable == ["the window could not be started (the log says why)"]
    assert w.starts == 2 and not w.available


def test_a_window_that_fails_after_saying_ready_gives_way_to_the_browser(tmp_path: Path) -> None:
    # "ready" comes before pywebview starts the window, so it is no sign the window started.
    w, seen, _ = window(tmp_path, "ready-crash")
    w.start()
    wait_for(lambda: w._child is not None and w._child.poll() is not None)
    time.sleep(0.2)
    assert seen.unavailable == []
    w.show()
    wait_for(lambda: seen.unavailable != [])
    assert seen.unavailable == ["the window could not be started (the log says why)"]
    assert w.starts == 2 and not w.available


def test_a_window_that_ran_for_a_while_starts_its_failure_count_again(tmp_path: Path) -> None:
    clock = [0.0]
    w, seen, _ = window(tmp_path, "crash")
    w._clock = lambda: clock[0]
    w.start()
    wait_for(lambda: w._child is not None and w._child.poll() is not None)
    time.sleep(0.2)
    assert w._quick_failures == 1
    # The next one fails only when told to, once it has run past QUICK_FAILURE_SECONDS.
    fail_when_told = "import sys; sys.stdin.readline(); raise SystemExit(1)"
    w._command = lambda url, hidden: [sys.executable, "-c", fail_when_told]
    w.show()
    second = w._child
    assert second is not None and w.starts == 2
    clock[0] = app_window.QUICK_FAILURE_SECONDS + 1
    assert w._send({"cmd": "show"})
    wait_for(lambda: second.poll() is not None)
    time.sleep(0.2)
    assert w._quick_failures == 0 and seen.unavailable == [] and w.available


def test_browse_gets_no_folder_when_the_window_process_ends(tmp_path: Path) -> None:
    w, _, _ = window(tmp_path, "ok")
    w.start()
    assert w.ready.wait(20)
    child = w._child
    assert child is not None
    answer: list[str | None] = ["unset"]

    def ask() -> None:
        answer[0] = w.browse("slow", timeout=30)

    # Make the child slow to answer, then end it while Browse waits.
    original = w._send_async

    def send_then_kill(message, target):  # type: ignore[no-untyped-def]
        sent = original(message, target)
        if message.get("cmd") == "browse":
            assert sent.result(3)
            child.kill()
        return sent

    w._send_async = send_then_kill  # type: ignore[method-assign]
    t = threading.Thread(target=ask)
    t.start()
    t.join(20)
    assert not t.is_alive() and answer[0] in (
        None,
        r"C:\Users\me\Documents\Sports Interactive\Football Manager 27",
    )
    w.destroy()


@pytest.mark.parametrize("startup", [False, True], ids=["exited-window", "hidden-startup"])
def test_concurrent_opens_reserve_one_launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, startup: bool
) -> None:
    w, seen, notes = window(tmp_path, "ok", hidden=True)
    old = None
    if not startup:
        w.start()
        assert w.ready.wait(5)
        old = w._child
        old.kill()
        old.wait(5)
    entered, release = threading.Event(), threading.Event()
    popen = app_window.procs.popen_json
    children = []

    def launch(*args, **kwargs):
        entered.set()
        assert release.wait(5)
        child = popen(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(app_window.procs, "popen_json", launch)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            first = pool.submit(w.start if startup else w.show)
            try:
                assert entered.wait(5)
                opens = [pool.submit(w.show) for _ in range(2)]
                for other in opens:
                    other.result(3)
            finally:
                release.set()
            first.result(5)
        assert w.ready.wait(5)
        assert children == [w._child] and children[0].poll() is None
        if startup:
            wait_for(lambda: "show" in lines(notes))
            assert lines(notes) == [f"window {URL} hidden=True", "show"]
        else:
            assert lines(notes)[-1] == f"window {URL} hidden=False"
            # Late traffic from the exited child cannot change its successor's state.
            failures = w._quick_failures
            w.ready.clear()
            for message in ({"type": "ready"}, {"type": "hidden"}, {"type": "unavailable"}):
                w._receive(old, message)
            w._ended(old, 1)
            assert not w.ready.is_set() and w._quick_failures == failures
            assert w.available and seen.hidden == 0 and not seen.unavailable
            # Only the current pipe may answer a dialog, even when an old reply names its ID.
            requested = threading.Event()
            ids = []

            def dialog(stream, msg):
                ids.append(msg["id"])
                requested.set()

            with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
                patch.setattr(w._writer, "send", dialog)
                answer = pool.submit(w.browse, None, 3)
                assert requested.wait(3)
                (ident,) = ids
                w._receive(old, {"type": "browsed", "id": ident, "path": "stale"})
                assert not w._answers[ident][0].is_set()
                w._receive(w._child, {"type": "browsed", "id": ident, "path": "current"})
                assert answer.result(3) == "current"
        assert w.browse("cancel", timeout=3) is None
    finally:
        release.set()
        w.destroy()
    assert all(child.poll() is not None for child in children)


def test_quit_reaps_a_launch_that_returns_after_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, seen, _ = window(tmp_path, "ok")
    entered, release = threading.Event(), threading.Event()
    children = []
    popen = app_window.procs.popen_json

    def launch(*args, **kwargs):
        children.append(popen(*args, **kwargs))
        entered.set()  # The OS process already exists but its handle has not reached the owner.
        assert release.wait(5)
        return children[-1]

    monkeypatch.setattr(app_window.procs, "popen_json", launch)
    with ThreadPoolExecutor(max_workers=1) as pool:
        opening = pool.submit(w.show)
        try:
            assert entered.wait(5)
            w.destroy(timeout=0)
            w.show()
            w.start()
            assert w.browse(None, timeout=1) is None
        finally:
            release.set()
        opening.result(5)
    assert len(children) == 1 and children[0].poll() is not None
    assert not w.ready.is_set() and seen.unavailable == []


@pytest.mark.parametrize("stalled", [False, True], ids=["broken-pipe", "blocked-write"])
def test_a_broken_command_pipe_reaps_the_live_child_before_replacement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stalled: bool
) -> None:
    w, _, _ = window(tmp_path, "ok")
    w.start()
    assert w.ready.wait(5)
    old = w._child
    popen = app_window.procs.popen_json

    def after_reap(*args, **kwargs):
        assert old.poll() is not None
        return popen(*args, **kwargs)

    def broken(*_):
        if stalled:
            old.wait(timeout=3)
        raise BrokenPipeError()

    monkeypatch.setattr(app_window, "CLOSE_SECONDS", 0.1)
    monkeypatch.setattr(app_window.procs, "popen_json", after_reap)
    monkeypatch.setattr(w._writer, "send", broken)
    try:
        w.show()
        assert w.ready.wait(5)
        assert w.starts == 2 and w._child is not old and w.browse(None, timeout=3)
    finally:
        w.destroy()


def test_stalled_writes_leave_browse_and_quit_within_their_deadlines(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, _, _ = window(tmp_path, "ok")
    w.start()
    assert w.ready.wait(5)
    child = w._child
    writing, release = threading.Event(), threading.Event()

    def blocked(*args):
        writing.set()
        assert release.wait(5)

    monkeypatch.setattr(w._writer, "send", blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        browse = pool.submit(w.browse, None, 5)
        try:
            assert writing.wait(3)
            pool.submit(w.destroy, 0.05).result(2)
            assert browse.result(1) is None
            assert child.poll() is not None
        finally:
            release.set()
            w.destroy()


def test_spawn_failure_releases_its_reservation_and_allows_a_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    w, seen, _ = window(tmp_path, "ok")

    def denied(*args, **kwargs):
        raise OSError("temporarily unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(app_window.procs, "popen_json", denied)
        w.start()
        assert w._child is None and w.available and w._quick_failures == 1
    try:
        w.show()
        assert w.ready.wait(5) and w.browse(None, timeout=3)
    finally:
        w.destroy()
    assert not seen.unavailable


def test_the_window_command_runs_this_python() -> None:
    assert app_window.window_command(URL, True) == [
        sys.executable,
        "-m",
        "kitshot.app_window",
        "--url",
        URL,
        "--hidden",
    ]
    assert "--hidden" not in app_window.window_command(URL, False)
    assert app_window.window_command(URL, False, theme="dark")[-2:] == ["--theme", "dark"]
    assert app_window.window_command(URL, False, r"C:\kitshot\data\app\facegen.ico")[-2:] == [
        "--icon",
        r"C:\kitshot\data\app\facegen.ico",
    ]


@pytest.mark.parametrize("missing", [True, False])
def test_child_main_in_this_process(missing: bool) -> None:
    """child_main itself: no WebView2 is said and ends it; else ready, then close ends it."""
    import io

    out = io.StringIO()
    made: list[object] = []

    class Win:
        def __init__(
            self, url: str, *, hidden: bool, on_hide, icon: str | None, theme: str
        ) -> None:  # type: ignore[no-untyped-def]
            self.closed = threading.Event()
            self.icon = icon
            self.theme = theme
            made.append(self)

        def run(self) -> None:
            self.closed.wait(10)

        def show(self) -> None: ...

        def destroy(self) -> None:
            self.closed.set()

        def browse(self, start: str | None) -> str | None:
            return None

    code = app_window.child_main(
        URL,
        False,
        iter(['{"cmd": "close"}\n']),
        out,
        icon="facegen.ico",
        theme="dark",
        missing=lambda: missing,
        make=Win,
    )
    if missing:
        assert code == 3 and made == []
        assert '"type":"unavailable"' in out.getvalue()
    else:
        assert code == 0 and len(made) == 1
        assert made[0].icon == "facegen.ico"  # type: ignore[attr-defined]
        assert made[0].theme == "dark"  # type: ignore[attr-defined]
        assert out.getvalue().splitlines() == ['{"type":"ready"}']
