"""Phase 7b: the GPU worker in a child process. The pipe protocol, WorkerProxy with a fake
child that speaks the protocol by a plan (fake_child.py), and the exit test: `kitshot serve`
with a worker process whose renderer fails on its third job (gpu_child.py)."""

from __future__ import annotations

import dataclasses
import io
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from pathlib import Path

import pytest
from factories import ABROAD, NEWGEN, RIVAL, player, snapshot
from support.paths import TESTS

from kitshot.core.records import Personality
from kitshot.core.settings_values import Settings
from kitshot.persistence import db
from kitshot.persistence.jobs import Job
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.draw_files import JobOutcome
from kitshot.pipeline.sync import run_sync
from kitshot.platform import procs
from kitshot.platform.pipes import decode, encode
from kitshot.render.rocm_diagnostics import RocmSnapshot
from kitshot.runtime import report, worker_child, worker_process
from kitshot.runtime.contracts import Exit, LogLine, WorkerStatus
from kitshot.runtime.locks import WorkerBusy, worker_lock
from kitshot.runtime.supervision import RestartPolicy
from kitshot.runtime.worker_child import ChildLink
from kitshot.runtime.worker_process import (
    WorkerProxy,
    describe_exit,
    worker_command,
)
from kitshot.runtime.worker_wire import status_from_json, status_to_json

FAST = RestartPolicy(backoff=(0.05,))


def wait_for(check: Callable[[], bool], timeout: float = 20.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if check():
            return
        time.sleep(0.02)
    raise AssertionError("timed out")


def worker_lock_released(data_dir: Path) -> bool:
    try:
        with worker_lock(data_dir):
            return True
    except WorkerBusy:
        return False


# -- the messages -----------------------------------------------------------------------------


def job(**kw: object) -> Job:
    fields: dict[str, object] = {
        "id": 7,
        "unique_id": 1002,
        "kind": "initial",
        "group": "a",
        "target_club_id": None,
        "target_band": None,
        "name": "James Rodríguez",
        "at_my_club": True,
        "goalkeeper": False,
        "height_cm": 180,
        "strength": 12,
        "age": 22,
    }
    fields.update(kw)
    return Job(**fields)  # type: ignore[arg-type]


def test_a_status_survives_the_pipe() -> None:
    personality = Personality(10, 11, 12, 13, 14, 15, 16, 17)
    status = WorkerStatus(
        "running", "drawing", job(personality=personality, staff=True, staff_job="Coach"),
        False, False, True, True, 3, 1, None, ("a line",),
        reason="drawing", values={"name": "James Rodríguez", "kind": "initial", "group": "A"},
        since="2026-11-17T10:00:00+00:00", cpu_last_error="disk full", cpu_active_error="disk full",
        cpu_pack_due=True,
    )  # fmt: skip
    line = encode({"type": "status", "status": status_to_json(status)})
    assert line.isascii() and line.endswith("\n") and line.count("\n") == 1
    message = decode(line)
    assert message is not None
    back = status_from_json(message["status"])
    assert back == dataclasses.replace(status, log=())  # the log travels line by line


def test_a_status_from_a_child_without_reasons_still_reads() -> None:
    """A status line written before Phase 12c has no reason, values or since."""
    data = status_to_json(
        WorkerStatus("idle", "the queue is empty", None, *[False] * 4, 0, 0, None, ())
    )
    for name in ("reason", "values", "since"):
        del data[name]
    back = status_from_json(data)
    assert (back.reason, back.values, back.since, back.detail) == (
        "",
        {},
        None,
        "the queue is empty",
    )


def test_proxy_observes_an_active_child_owning_its_publisher(fake: Fake) -> None:
    proxy = fake.proxy("idle")
    proxy.start()
    wait_for(lambda: proxy.status().state == "idle")
    status = proxy.status()
    for due in (True, False):
        child = dataclasses.replace(status, done=1, cpu_pack_due=due)
        proxy._receive({"type": "status", "status": status_to_json(child)})
        assert proxy.status().cpu_pack_due is due


def test_rocm_observation_survives_a_crash_and_is_historical_until_replaced(
    fake: Fake, settings: Settings
) -> None:
    proxy = fake.proxy("idle", policy=RestartPolicy(max_failures=1))
    facts = report.ReportFacts(
        made_at="",
        version="",
        install="",
        system="",
        python="",
        card=None,
        card_asked=False,
        settings=settings,
        models_ready=None,
        career=None,
        worker=None,
        poller=None,
        watching=False,
        last_sync=None,
        sync=None,
    )

    def copied() -> str:
        return report.build(dataclasses.replace(facts, worker=proxy.status()))

    proxy.start()
    wait_for(lambda: proxy.status().state == "idle")
    legacy = proxy.status()
    assert "rocm" not in status_to_json(legacy)
    assert "GPU attention: no worker result available" in copied()

    out = io.StringIO()
    link = ChildLink(out)

    def send(observation: RocmSnapshot, state: str = "running") -> None:
        status = dataclasses.replace(legacy, state=state, rocm=observation)
        link.status(lambda: status)
        message = decode(out.getvalue())
        assert message is not None and message["type"] == "status"
        proxy._receive(message)
        out.seek(0)
        out.truncate()
        assert proxy.status().rocm == observation

    decision = RocmSnapshot(
        index=2,
        name="Radeon XT",
        arch="gfx1101",
        torch="2.15.0",
        hip="10.2",
        aotriton="1",
        flash="passed",
        efficient="failed",
        efficient_reason="bad input",
        eligible=("flash",),
        flash_enabled=False,
        efficient_enabled=False,
        math_enabled=True,
    )
    send(decision)
    applied = dataclasses.replace(
        decision, renderer="SDXL", slicing=False, base_tiling=False, detail_tiling=True
    )
    send(applied)  # the renderer changed while every other status field stayed the same
    proxy.log("initial decision")
    for i in range(210):
        proxy._receive({"type": "line", "time": "12:00:01", "text": f"later {i}"})
    report_text = copied()
    assert "initial decision" not in report_text and "later 209" in report_text
    assert "ROCm attention (current worker)" in report_text
    assert "GPU 2: Radeon XT (gfx1101)" in report_text
    assert "VAE tiling (configured base): off" in report_text
    assert "VAE tiling (effective detail): on" in report_text
    assert "Flash: passed" in report_text and "Efficient: failed" in report_text
    assert "bad input" in report_text and "SDXL slicing: off" in report_text

    send(applied, "gpu-fault")
    assert proxy.status().rocm_historical
    child = proxy._child
    assert child is not None
    child.kill()  # no exit message or further status
    wait_for(lambda: proxy.status().reason == "gave_up")
    assert proxy.status().rocm == applied and "historical" in copied()
    assert proxy.resume()
    wait_for(lambda: proxy.starts == 2 and proxy.status().state == "idle")
    assert "historical" in copied() and "current worker" not in copied()

    pending = RocmSnapshot(index=1, name="Other Radeon", flash="pending", efficient="pending")
    send(pending)
    assert "Flash: pending" in copied() and "Radeon XT" not in copied()
    assert not proxy.status().rocm_historical
    failed = dataclasses.replace(
        pending, aotriton="1", flash="failed", efficient="failed", renderer="SDXL", slicing=True
    )
    send(failed)
    assert "Flash: failed" in copied() and "Efficient: failed" in copied()
    assert "SDXL slicing: on" in copied()
    opted_out = dataclasses.replace(failed, aotriton="0", flash="disabled", efficient="disabled")
    send(opted_out)
    assert "Flash: skipped (opted out)" in copied()
    assert "Efficient: skipped (opted out)" in copied()
    proxy.stop(timeout=10)
    assert proxy.status().rocm == opted_out and "historical" in copied()


def test_commands_are_read_from_the_descriptor_line_by_line() -> None:

    read, write = os.pipe()
    os.write(write, b'{"cmd": "wake"}\n{"cmd": "st')
    os.write(write, b'op"}\npartial')
    os.close(write)
    assert list(worker_process.fd_lines(read)) == ['{"cmd": "wake"}', '{"cmd": "stop"}', "partial"]
    os.close(read)


def test_lines_that_are_not_messages() -> None:
    assert decode("Loading pipeline components...\n") is None
    assert decode("[1, 2]\n") is None
    assert decode('{"type": "line", "text": "x"}') == {"type": "line", "text": "x"}


@pytest.mark.parametrize("echo", [False, True])
def test_companion_stderr_respects_the_supervisor_echo_setting(
    config_file: Path, echo: bool, capsys, caplog
) -> None:
    diagnostic = "CPU companion diagnostic"
    program = (
        sys.executable,
        "-c",
        (
            f"import sys\nprint({diagnostic!r}, file=sys.stderr, flush=True)\n"
            "from kitshot.cli import main\nraise SystemExit(main())"
        ),
    )
    proxy = WorkerProxy(
        worker_command(config=config_file),
        db_path=load_settings(defaults_path=config_file).paths.db_path,
        companion_command=procs.cli_command(program, "companion", config=config_file),
        echo_stderr=echo,
    )
    with caplog.at_level(logging.INFO, logger="kitshot.child"):
        proxy.start()
        try:
            wait_for(lambda: proxy.status().reason == "no_career")
        finally:
            proxy.stop(timeout=10)
    assert caplog.messages.count(f"companion: {diagnostic}") == 1
    assert capsys.readouterr().err.splitlines().count(diagnostic) == int(echo)


def test_a_log_line_keeps_its_time_and_level_across_the_pipe(tmp_path: Path) -> None:
    """Phase 17i: the child sends each line's time, text and level ("info" left out); the
    parent keeps them, so the Log page can colour and filter the child's lines."""
    out = io.StringIO()
    link = ChildLink(out)
    link.line(LogLine("12:00:00", "  attempt 1 failed the check: blurry", "warning"))
    link.line(LogLine("12:00:01", "Published 1 picture(s)."))
    sent = [decode(line) for line in out.getvalue().splitlines()]
    assert sent == [
        {
            "type": "line",
            "time": "12:00:00",
            "text": "  attempt 1 failed the check: blurry",
            "level": "warning",
        },
        {"type": "line", "time": "12:00:01", "text": "Published 1 picture(s)."},
    ]
    proxy = WorkerProxy([], db_path=tmp_path / "db")
    for message in sent:
        assert message is not None
        proxy._receive(message)
    proxy._receive({"type": "line", "time": "12:00:02", "text": "odd", "level": "loud"})
    proxy.log("Starting a new worker process in 3 s.", "warning")
    log = proxy.status().log
    # An unknown level ("loud") is a plain line.
    assert [line.level for line in log] == ["warning", "info", "info", "warning"]
    assert [line.text for line in log] == [
        "  attempt 1 failed the check: blurry",
        "Published 1 picture(s).",
        "odd",
        "Starting a new worker process in 3 s.",
    ]
    assert log[0].time == "12:00:00" and re.fullmatch(r"\d\d:\d\d:\d\d", log[3].time)


def test_the_child_link_sends_each_change_once_and_survives_a_broken_pipe() -> None:
    out = io.StringIO()
    link = ChildLink(out)
    status = WorkerStatus("idle", "", None, False, False, False, False, 0, 0, None, ())
    link.status(lambda: status)
    link.status(lambda: status)
    link.line(LogLine("12:00:00", "hello"))
    link.exit(Exit("fault", "CUDA error", job()))
    messages = [decode(line) for line in out.getvalue().splitlines()]
    assert [m["type"] for m in messages if m] == ["status", "line", "exit"]
    assert messages[-1] and messages[-1]["job"]["name"] == "James Rodríguez"

    class Broken(io.StringIO):
        def write(self, s: str) -> int:
            raise BrokenPipeError

    broken = ChildLink(Broken())
    broken.line(LogLine("12:00:00", "x"))  # does not raise
    assert broken.broken


def test_the_command_line_and_exit_codes() -> None:
    assert worker_command(None, None) == [sys.executable, "-m", "kitshot.cli", "worker"]
    assert worker_command(("py", "x.py"), Path("c.toml")) == [
        "py", "x.py", "--config", "c.toml", "worker",
    ]  # fmt: skip
    assert describe_exit(3) == "exit code 3"
    assert describe_exit(-11) == "ended by SIGSEGV"
    assert describe_exit(0xC0000005) == "exit code 0xc0000005"
    assert describe_exit(None) == "it could not be started"


# -- WorkerProxy with a fake child ------------------------------------------------------------


class Fake:
    """A proxy over fake_child.py with a plan, and what the fake children noted."""

    def __init__(self, tmp_path: Path, db_path: Path) -> None:
        self.state = tmp_path / "child"
        self.db_path = db_path
        self.proxies: list[WorkerProxy] = []

    def proxy(self, plan: str, **kw: object) -> WorkerProxy:
        command = [sys.executable, str(TESTS / "fake_child.py"), str(self.state), plan]
        kw.setdefault("policy", FAST)
        p = WorkerProxy(command, db_path=self.db_path, echo_stderr=False, **kw)  # type: ignore[arg-type]
        self.proxies.append(p)
        return p

    def starts(self) -> list[str]:
        path = self.state / "starts"
        return path.read_text().splitlines() if path.exists() else []

    def commands(self) -> list[str]:
        path = self.state / "commands"
        return path.read_text().splitlines() if path.exists() else []


@pytest.fixture
def fake(tmp_path: Path, config_file: Path) -> Iterator[Fake]:
    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    conn.close()
    f = Fake(tmp_path, settings.paths.db_path)
    yield f
    for p in f.proxies:
        p.stop(timeout=10)


def world() -> list:
    return [
        player(1001, name="Mine", age=29),
        player(NEWGEN + 2, name="B Newgen", ca=90, pa=152, club_id=RIVAL),
        player(NEWGEN + 4, name="A Newgen", ca=160, pa=170, club_id=ABROAD),
    ]


def a_job_id(db_path: Path) -> int:
    conn = db.connect(db_path)
    try:
        return conn.execute("SELECT MIN(id) FROM jobs WHERE status = 'queued'").fetchone()[0]
    finally:
        conn.close()


def job_row(db_path: Path, job_id: int) -> sqlite3.Row:
    conn = db.connect(db_path)
    try:
        return conn.execute("SELECT status, error FROM jobs WHERE id = ?", (job_id,)).fetchone()
    finally:
        conn.close()


def log_text(p: WorkerProxy) -> str:
    return "\n".join(map(str, p.status().log))


def test_a_clean_start_and_stop(fake: Fake) -> None:
    p = fake.proxy("idle")
    p.start()
    wait_for(lambda: p.status().state == "idle")
    assert p.status().detail == "run 1" and p.child_pid is not None
    p.stop(timeout=10)
    status = p.status()
    assert status.state == "stopped" and p.child_pid is None
    assert fake.commands() == ["stop"] and p.starts == 1
    assert status.done == 1  # the child's count is kept after it ended


def test_resume_retries_after_worker_lock_io_error(fake: Fake) -> None:
    lock_path = fake.db_path.parent / "worker.lock"
    lock_path.mkdir()  # Opening this path as a lock file fails on both Windows and Linux.
    proxy = fake.proxy("idle")
    proxy.start()
    wait_for(lambda: proxy.status().reason == "paused_error")
    status = proxy.status()
    assert proxy.starts == 0 and status.paused
    assert status.last_error and "Could not acquire worker.lock" in status.last_error
    assert status.values == {"error": status.last_error}
    lock_path.rmdir()
    assert proxy.resume()
    wait_for(lambda: proxy.status().state == "idle")
    assert proxy.starts == 1 and proxy.status().last_error is None


def test_a_gpu_fault_starts_a_new_worker_process(fake: Fake) -> None:
    job_id = a_job_id(fake.db_path)
    p = fake.proxy(f"fault:{job_id},idle")
    p.start()
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    assert log_text(p).count("Starting a new worker process") == 1
    assert job_row(fake.db_path, job_id)["status"] == "queued"  # one fault: drawn again
    assert not p.status().paused and p.status().last_error is None


def test_a_job_drawn_during_two_faults_goes_to_review(fake: Fake) -> None:
    job_id = a_job_id(fake.db_path)
    p = fake.proxy(f"fault:{job_id},fault:{job_id},idle")
    p.start()
    wait_for(lambda: p.starts == 3 and p.status().state == "idle")
    row = job_row(fake.db_path, job_id)
    assert row["status"] == "failed"
    assert row["error"].startswith("the graphics driver failed twice while drawing this picture")
    assert "Player " in log_text(p) and "goes to review" in log_text(p)


def test_three_failures_give_up_and_resume_tries_again(fake: Fake) -> None:
    p = fake.proxy("fault,die,fault,idle")
    p.start()
    wait_for(lambda: p.status().reason == "gave_up")  # not the child's passing gpu-fault
    status = p.status()
    assert status.paused and not status.gpu_fault  # Resume is offered: a new process can start
    assert "failed 3 times within 30 minutes" in status.detail and "Resume" in status.detail
    assert status.reason == "gave_up" and (status.values["count"], status.values["minutes"]) == (
        3,
        30,
    )
    assert "illegal memory access" in (status.last_error or "")
    assert "ended unexpectedly (exit code 3)" in log_text(p)
    time.sleep(0.3)
    assert p.starts == 3  # no more
    assert p.resume()
    wait_for(lambda: p.status().state == "idle")
    assert p.starts == 4 and p.status().last_error is None


def tray_notices_until(
    p: WorkerProxy, done: Callable[[WorkerStatus], bool]
) -> tuple[list[str], set[str]]:
    """BUG-003: the tray's notice titles and the gpu-fault reasons seen, polling the proxy."""
    from kitshot.desktop.app_controller import AppController

    c = AppController(worker=p, syncer=None, open_dashboard=lambda: None)
    titles: list[str] = []
    reasons: set[str] = set()
    end = time.monotonic() + 20
    while time.monotonic() < end:
        s = p.status()
        if s.state == "gpu-fault":
            reasons.add(s.reason)
        titles += [n.title for n in c.notices() if n.kind == "fault"]
        if done(s):
            return titles, reasons
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_a_faulted_child_is_announced_only_as_restarting(fake: Fake) -> None:
    p = fake.proxy("fault,idle", policy=RestartPolicy(backoff=(0.5,)))
    p.start()
    titles, reasons = tray_notices_until(p, lambda s: p.starts == 2 and s.state == "idle")
    assert reasons == {"gpu_fault_child"}  # running -> gpu-fault (child) -> restarting
    assert titles == ["Graphics driver error"]


def test_a_faulted_child_given_up_is_announced_as_stopped_once(fake: Fake) -> None:
    p = fake.proxy("fault,fault,idle", policy=RestartPolicy(backoff=(0.5,), max_failures=2))
    p.start()
    titles, reasons = tray_notices_until(
        p, lambda s: s.state == "gpu-fault" and s.reason == "gave_up"
    )
    assert reasons == {"gpu_fault_child", "gave_up"}
    assert titles == ["Graphics driver error", "Drawing has stopped"]


def test_persistent_companion_loss_pauses_without_gpu_fault_or_review(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (0.05, 0.1))
    job_id = a_job_id(fake.db_path)
    # A companion that exits on every startup while the GPU child reports this portrait.
    p = fake.proxy(
        ",".join([f"cpu:{job_id}"] * 4 + ["idle"]),
        companion_command=[sys.executable, "-c", "raise SystemExit(3)"],
    )
    p.start()
    wait_for(lambda: p.status().state == "error")
    status = p.status()
    assert status.paused and status.reason == "paused_error" and not status.gpu_fault
    assert "3 consecutive CPU failures" in status.detail and "Resume" in (status.last_error or "")
    assert p.starts == 3 and p.child_pid is None
    assert p._failures.times == [] and job_row(fake.db_path, job_id)["status"] == "queued"
    assert p.generate_now(3) and p.status().paused  # queued for the explicit Resume
    assert p.resume()
    wait_for(lambda: p.status().state == "idle")
    assert p.starts == 5 and p.status().last_error is None


@pytest.mark.parametrize("loss", ["companion_exit", "closed_requests", "send_failure"])
def test_companion_loss_during_gpu_replacement_recovers(
    fake: Fake, config_file: Path, monkeypatch: pytest.MonkeyPatch, loss: str
) -> None:
    monkeypatch.setattr(worker_process, "RESPAWN_SECONDS", 0)
    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (0,))
    job_id = a_job_id(fake.db_path)
    proxy = fake.proxy(
        f"cpu:{job_id}", companion_command=procs.cli_command(None, "companion", config=config_file)
    )
    proxy.start()
    wait_for(lambda: "cpu-reply" in fake.commands())
    cpu = proxy._cpu
    assert cpu is not None
    run_child = proxy._run_child

    def broken_send(message: dict) -> None:
        raise BrokenPipeError

    def run_replacement() -> None:
        # The supervisor checked _cpu_dead and the previous GPU has already been reaped.
        if proxy._cpu is cpu:
            assert proxy.child_pid is None
            if loss == "companion_exit":
                cpu.process.kill()
                cpu._reader.join(5)
                assert proxy._cpu_dead.is_set()
            elif loss == "closed_requests":
                cpu.requests.disconnect()  # The writer detects the loss before stdout EOF.
            else:
                monkeypatch.setattr(cpu.requests, "send", broken_send)
        run_child()

    monkeypatch.setattr(proxy, "_run_child", run_replacement)
    assert proxy.skip(job_id)
    wait_for(lambda: fake.commands().count("cpu-reply") == 2)
    assert cpu.process.poll() is not None and proxy._cpu is not cpu
    assert log_text(proxy).count("CPU companion stopped unexpectedly") == 1
    assert not proxy._failures.times and job_row(fake.db_path, job_id)["status"] == "queued"


@pytest.mark.parametrize("malformed", ["fence", "poll", "poll-null", "fence-drain-empty"])
def test_malformed_companion_reply_during_gpu_replacement_recovers(
    fake: Fake, config_file: Path, monkeypatch: pytest.MonkeyPatch, malformed: str
) -> None:
    from kitshot.core.job_records import JobFilter
    from kitshot.persistence import jobs
    from kitshot.pipeline.draw_files import SheetInputs

    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (0,))
    job_id = a_job_id(fake.db_path)
    # Exercise the actual companion reader and shutdown. Corrupt only the reply
    # after the real dispatcher fences or polls the interrupted GPU's claim.
    program = """
import sys
from kitshot.cli import main
from kitshot.runtime import companion_server

target = sys.argv[1]
answer = companion_server._answer
send = companion_server.PipeLink.send
fenced = False

def malformed_answer(link, request, future):
    global fenced
    method = request['method']
    fenced = fenced or method == 'fence'
    if fenced and method == target.split('-')[0]:
        future.result()
        fields = {'result': None} if target == 'poll-null' else {'error_type': 'ValueError'}
        link.send({'type': 'cpu-reply', 'session': request['session'], 'id': request['id'], **fields})
    else:
        answer(link, request, future)

companion_server._answer = malformed_answer

def malformed_send(link, message):
    if target == 'fence-drain-empty' and message['type'] == 'drained':
        message = {**message, 'result': {}}
    send(link, message)

companion_server.PipeLink.send = malformed_send
raise SystemExit(main(sys.argv[2:]))
"""
    proxy = fake.proxy(
        f"cpu:{job_id},idle",
        drain_timeout=2,
        companion_command=procs.cli_command(
            [sys.executable, "-c", program, malformed], "companion", config=config_file
        ),
    )
    proxy.start()
    wait_for(lambda: "cpu-reply" in fake.commands())
    cpu = proxy._cpu
    assert cpu is not None
    with closing(db.connect(fake.db_path)) as conn:
        career = jobs.load_career(conn)
    assert career is not None
    selected = cpu.remote.runnable(career.id, JobFilter(), 20)
    selected_job = next(job for job in selected if job.id == job_id)
    claimed = cpu.remote.try_claim(
        career,
        selected_job,
        SheetInputs.for_job(selected_job, load_settings(defaults_path=config_file)),
    )
    assert claimed is not None and job_row(fake.db_path, job_id)["status"] == "running"
    close = cpu.close
    reaped = []

    def track_close(timeout, *, abandon):
        assert 0 <= timeout <= 2
        started = time.monotonic()
        try:
            return close(timeout, abandon=abandon)
        finally:
            reaped.append(time.monotonic() - started)

    monkeypatch.setattr(cpu, "close", track_close)
    assert proxy.skip(job_id)
    wait_for(lambda: proxy.starts == 2 and proxy.status().state == "idle", timeout=8)
    assert proxy._thread is not None and proxy._thread.is_alive()
    assert len(reaped) == 1 and reaped[0] < 3
    assert _child_reaped(cpu.process) and proxy._cpu is None
    assert log_text(proxy).count("CPU companion stopped unexpectedly") == 1
    if malformed == "fence-drain-empty":
        assert "CPU companion drain incomplete: KeyError" in log_text(proxy)
    assert job_row(fake.db_path, job_id)["status"] == "queued"


@pytest.mark.parametrize("retire_ready", [False, True])
@pytest.mark.parametrize(
    ("result", "error_type", "error_match"),
    [
        (None, "TypeError", "NoneType.*not subscriptable"),
        ({"retire_ready": True}, "KeyError", "revision"),
    ],
)
def test_relay_preserves_poll_processing_error(
    fake: Fake, monkeypatch, retire_ready: bool, result, error_type: str, error_match: str
):
    from unittest.mock import Mock

    from kitshot.runtime.companion_rpc import Requests

    proxy = fake.proxy("idle")
    child = Mock()
    cpu = Mock()
    proxy._child = child
    proxy._cpu = cpu
    proxy._session = "gpu"
    proxy._mirror.retire_ready = retire_ready

    def send_cpu(message):
        cpu.requests.receive({"session": "cpu", "id": message["id"], "result": result})

    cpu.requests = Requests(send_cpu, "cpu")
    gpu = Requests(lambda _: None, "gpu")
    pending = gpu.request("poll")

    def send_gpu(target, cmd, **fields):
        assert target is child and cmd == "cpu-reply"
        assert "result" not in fields and fields["error_type"] == error_type
        gpu.receive(fields)
        return True

    monkeypatch.setattr(proxy, "_send_to", send_gpu)
    try:
        proxy._relay({"session": "gpu", "id": 1, "method": "poll", "args": {}})
        with pytest.raises(RuntimeError, match=error_match):
            pending.result(timeout=0)
    finally:
        proxy._child = proxy._cpu = None


@pytest.mark.parametrize("progress", [{"done": 2, "pending": 1}, {"done": 0, "converted": 1}])
def test_drained_cpu_progress_resets_backoff_and_preserves_error_history(
    fake: Fake, monkeypatch: pytest.MonkeyPatch, progress: dict
) -> None:
    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (2.0, 7.0))
    p = fake.proxy("idle", clock=lambda: 100.0)
    p._companion_failure()
    assert p._restart_at == 102.0
    pending = {
        "stage": "cutout",
        "pending": 1,
        "done": 1,
        "failed": 0,
        "completed": 0,
        "error": "disk full",
    }
    p._observe({**pending, "revision": 1, "active_error": "disk full"})
    assert p.status().cpu_active_error == "disk full"
    p._companion_failure()
    assert p._restart_at == 107.0  # a master committed while matting can still be failing
    p._observe({**pending, "revision": 1, "done": 0, "pending": 0, "error": None})  # fresh child
    assert p.status().cpu_last_error == "disk full" and p.status().cpu_active_error is None
    p._observe({**pending, **progress, "revision": 2, "completed": 1, "error": None})
    p._companion_failure()
    assert p._restart_at == 102.0 and not p.status().paused


def test_supervisor_drain_identifies_both_outcomes_on_log_page_and_report(
    fake: Fake, config_file: Path
) -> None:
    from support.web import client_for

    proxy = fake.proxy("idle")
    done = JobOutcome(job(), "done", 1, 1, 6.28, "v1 W03, detail pass")
    failed = JobOutcome(
        job(id=8, unique_id=1003, name="Jo Park"), "failed", 0, 1, 0.0, "to review: blurry"
    )
    proxy._accept_poll(
        {
            "revision": 2,
            "stage": None,
            "pending": 0,
            "error": None,
            "done": 1,
            "failed": 1,
            "outcomes": [dataclasses.asdict(done), dataclasses.asdict(failed)],
            "ticket_ids": [],
            "errors": [],
            "published": [],
        },
        report=True,
    )
    log = proxy.status().log
    assert [(line.level, line.text) for line in log] == [
        ("info", "James Rodríguez (1002): v1 W03, detail pass (6.3 s)"),
        ("warning", "Jo Park (1003): to review: blurry (0.0 s)"),
    ]
    with client_for(config_file, fake.db_path, proxy, token_path=None) as client:
        page = client.get("/log").text
        report = client.get("/log/report").text
    for line in log:
        assert f'<span class="ll ll-{line.level}">{line.time}  {line.text}\n</span>' in page
        assert f"{line.time} {line.level.upper():<7} {line.text}" in report.splitlines()


def test_another_gpu_job_error_preserves_the_finalizer_pause(fake: Fake) -> None:
    p = fake.proxy("idle")
    p._accept_poll(
        {
            "revision": 1,
            "stage": None,
            "pending": 0,
            "error": "disk full",
            "done": 0,
            "failed": 0,
            "outcomes": [],
            "ticket_ids": [],
            "errors": [{"job_id": 1, "error": "disk full"}],
            "published": [],
        },
        report=True,
    )
    p._after({"reason": "error", "message": "Player 2: model failed"}, 0, None)
    assert p.status().last_error == "Job 1: disk full"
    assert p.generate_now(1) and p.status().paused


def test_a_child_that_dies_is_restarted_and_its_last_words_are_logged(fake: Fake) -> None:
    records: list[str] = []

    class Keep(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record.getMessage())

    log = logging.getLogger("kitshot")
    handler, level = Keep(), log.level
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        p = fake.proxy("die:5,idle")
        p.start()
        wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    finally:
        log.removeHandler(handler)
        log.setLevel(level)
    text = "\n".join(records)
    assert "stderr: Fatal Python error: Segmentation fault" in text
    assert "while drawing Player 5" in text
    assert "Player 5 is back in the queue" not in p.status().detail  # it is drawing again


def test_a_child_that_hangs_on_stop_is_killed_after_a_timeout(fake: Fake) -> None:
    p = fake.proxy("hang", stop_timeout=0.5)
    p.start()
    wait_for(lambda: p.status().state == "idle")
    pid = p.child_pid
    t0 = time.monotonic()
    p.stop(timeout=10)
    assert time.monotonic() - t0 < 5
    assert "The worker process did not stop within 0.5 s; ended it." in log_text(p)
    assert p.status().state == "stopped" and pid is not None and p.child_pid is None
    assert fake.commands() == ["stop"]


@pytest.mark.parametrize(
    ("stalled", "signal_first"), [("gpu", False), ("gpu", True), ("companion", False)]
)
def test_quit_reaps_a_child_with_a_full_stdin_pipe(
    fake: Fake, stalled: str, signal_first: bool
) -> None:
    timeout = 0.4
    p = fake.proxy(
        "unread" if stalled == "gpu" else "fill-cpu",
        companion_command=[sys.executable, "-c", "import time; time.sleep(30)"],
        stop_timeout=timeout,
        drain_timeout=timeout,
    )
    p.start()
    if stalled == "gpu":
        wait_for(lambda: p.status().state == "idle")
        target, writer = p._child, p._writer
        threading.Thread(
            target=p._send_to,
            args=(target, "cpu-reply"),
            kwargs={"result": "x" * (2 * 1024**2)},
            daemon=True,
        ).start()
    else:
        wait_for(lambda: p._cpu is not None)
        assert p._cpu is not None
        target, writer = p._cpu.process, p._cpu._writer
    assert target is not None

    def writing() -> bool:
        if writer.lock.acquire(blocking=False):
            writer.lock.release()
            return False
        return True

    try:
        wait_for(writing)
        # Neither stalled child reads a byte. Only killing it can complete the pipe write.
        # During app Quit another service can still be shutting down after the initial signal.
        stopper = threading.Thread(target=p.request_stop if signal_first else p.stop, daemon=True)
        stopper.start()
        stopper.join(timeout + 1)  # allow the OS to reap it after the configured deadline
        assert not stopper.is_alive()
        if signal_first:
            wait_for(lambda: target.poll() is not None, timeout=timeout + 1)
            p.stop()
        assert target.poll() is not None
        assert p.status().state == "stopped" and p.child_pid is None and p._cpu is None
        assert ("did not stop within" if stalled == "gpu" else "drain incomplete") in log_text(p)
    finally:
        if target.poll() is None:
            target.kill()


def test_pause_ends_the_child_and_resume_starts_another(fake: Fake) -> None:
    p = fake.proxy("idle")
    p.start()
    wait_for(lambda: p.status().state == "idle")
    p.pause()
    wait_for(lambda: p.status().state == "paused" and p.child_pid is None)
    assert p.status().paused and fake.commands() == ["pause"]
    assert "Paused." in log_text(p)
    time.sleep(0.2)
    assert p.starts == 1
    p.resume()
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    assert p.status().detail == "run 2" and p.status().done == 2


def test_worker_lock_is_free_while_cold_and_paused_and_held_while_active(
    fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = fake.proxy("idle", start_paused=True)
    waiting = threading.Event()
    original_wait = p._wake.wait

    def wait(timeout: float | None = None) -> bool:
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(p._wake, "wait", wait)
    p.start()
    assert waiting.wait(5)
    with worker_lock(fake.db_path.parent):
        assert p.starts == 0 and p.status().paused
        p.resume()
        wait_for(lambda: p.status().reason == "other_worker")
    wait_for(lambda: p.status().state == "idle")
    with pytest.raises(WorkerBusy), worker_lock(fake.db_path.parent):
        pytest.fail("active worker did not acquire worker.lock")
    waiting.clear()
    p.pause()
    assert waiting.wait(5)
    with worker_lock(fake.db_path.parent):
        assert p.status().paused and p.child_pid is None


def test_generate_now_reaches_the_next_child(fake: Fake) -> None:
    p = fake.proxy("idle", start_paused=True)
    p.start()
    time.sleep(0.2)
    assert p.starts == 0 and p.status().state == "paused"
    with closing(db.connect(fake.db_path)) as conn:
        career = db.active_career_id(conn)
    assert career is not None and p.generate_now()
    wait_for(lambda: bool(fake.commands()) and p.status().generate_now)
    sent = json.loads(fake.commands()[0])
    assert fake.starts() == [""]
    assert sent["cmd"] == "generate-now" and sent["career_id"] == career
    assert isinstance(sent["request_id"], int)
    assert "Generate now" in log_text(p)


def test_overtaken_generate_now_commands_and_completions_leave_the_latest_click(
    fake: Fake,
) -> None:
    from unittest.mock import Mock, call

    from kitshot.runtime.worker_service import WorkerService

    p = fake.proxy("idle")
    p.start()
    wait_for(lambda: p.status().state == "idle")
    assert p.generate_now(11) and p.generate_now(22)
    wait_for(lambda: len(fake.commands()) == 2)
    earlier, latest = map(json.loads, fake.commands())
    assert latest["request_id"] > earlier["request_id"]

    # Concurrent clicks can reach the child's pipe in the opposite order.
    svc = Mock(spec=WorkerService)
    worker_child._read_commands([encode(latest), encode(earlier), encode(latest)], svc)
    assert svc.generate_now.call_args_list == [call(22, latest["request_id"])]

    # The first job can also finish while the newer click is travelling to the child.
    p._receive({"type": "generate-now-finished", "request_id": earlier["request_id"]})
    assert p.status().generate_now_career_id == 22
    p._receive({"type": "generate-now-finished", "request_id": latest["request_id"]})
    assert not p.status().generate_now


def test_a_child_that_freed_the_gpu_is_replaced_without_counting_a_failure(fake: Fake) -> None:
    p = fake.proxy("freed,idle")
    p.start()
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    assert "Starting a new worker process" not in log_text(p)
    assert p.status().last_error is None


@pytest.mark.parametrize("stalled", ["fence", "poll"])
def test_fencing_polling_and_companion_shutdown_share_one_deadline(
    fake: Fake, stalled: str
) -> None:
    from unittest.mock import Mock, call

    now = 100.0
    p = fake.proxy("freed", drain_timeout=30, clock=lambda: now)
    cpu = p._cpu = Mock(spec=worker_process.CompanionChild)

    def fence(timeout: float) -> None:
        nonlocal now
        assert timeout == 30
        if stalled == "fence":
            now += timeout
            raise TimeoutError
        now += 12

    def poll(timeout: float) -> None:
        nonlocal now
        assert timeout == 18
        now += timeout
        raise TimeoutError

    cpu.requests = Mock()
    cpu.requests.request.side_effect = [Mock(result=fence), Mock(result=poll)]
    cpu.close.side_effect = TimeoutError
    p._run_child()
    assert cpu.requests.request.call_args_list == (
        [call("fence")] if stalled == "fence" else [call("fence"), call("poll")]
    )
    cpu.close.assert_called_once_with(0, abandon=False)
    assert p._cpu is None and p._cpu_failures == 1


def test_an_error_pauses_and_waits_for_resume(fake: Fake) -> None:
    p = fake.proxy("error,idle")
    p.start()
    wait_for(lambda: p.status().state == "error")
    status = p.status()
    assert status.paused and "CUDA out of memory" in (status.last_error or "")
    time.sleep(0.2)
    assert p.starts == 1
    p.resume()
    wait_for(lambda: p.status().state == "idle")


def test_a_stray_line_on_the_pipe_is_skipped(fake: Fake) -> None:
    p = fake.proxy("junk")
    p.start()
    wait_for(lambda: p.status().state == "idle")


def test_a_worker_that_cannot_be_started_gives_up(fake: Fake, tmp_path: Path) -> None:
    p = WorkerProxy(
        [str(tmp_path / "no-such-python")], db_path=fake.db_path, policy=FAST, echo_stderr=False
    )
    fake.proxies.append(p)
    p.start()
    wait_for(lambda: p.status().state == "gpu-fault")
    assert "could not start the worker process" in (p.status().last_error or "")
    assert p.starts == 0


def test_wake_and_resume_reach_a_running_child(fake: Fake) -> None:
    p = fake.proxy("idle")
    p.start()
    wait_for(lambda: p.status().state == "idle")
    p.wake()
    p.resume()
    wait_for(lambda: fake.commands() == ["wake", "resume"])


# -- the exit test ----------------------------------------------------------------------------


def test_generate_now_keeps_the_clicked_career_across_worker_start(
    config_file: Path, tmp_path: Path
) -> None:
    from support.web import client_for

    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    program = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "fault"), "--fm-running")
    p = WorkerProxy(worker_command(program, config_file), db_path=db_path, policy=FAST)
    with closing(db.connect(db_path)) as conn, client_for(config_file, db_path, p) as client:
        first = run_sync(
            conn, snapshot([player(1001)]), settings, save_file="one.fm", save_mtime=1
        ).career.id
        action = "/worker/generate-now"
        client.headers["Accept"] = "application/json"
        assert client.post(action, data={"career_id": first}).json()["ok"]

        # A new save becomes active after the click and before the child can read its pipe.
        second = run_sync(
            conn, snapshot(world(), career="two"), settings, save_file="two.fm", save_mtime=2
        ).career.id
        assert first != second and db.active_career_id(conn) == second
        p.start()
        try:
            wait_for(lambda: p.status().reason == "fm_running" and not p.status().generate_now)
            page = client.get("/status").text
            assert f'action="{action}"' in page and f'name="career_id" value="{second}"' in page
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0

            assert client.post(action, data={"career_id": second}).json()["ok"]
            # The first replacement recovers the injected fault and keeps B's click. Once
            # its last draw is done FM gets the GPU; the cold third child remains idle.
            wait_for(
                lambda: (
                    p.starts == 3
                    and p.status().reason == "queue_empty"
                    and not p.status().generate_now
                )
            )
            assert (tmp_path / "fault").is_file() and p.status().done == 3
            assert not p.status().models_loaded
            assert log_text(p).count("Starting a new worker process") == 1
            rows = conn.execute(
                "SELECT career_id, status, COUNT(*) FROM jobs GROUP BY 1, 2 ORDER BY 1"
            )
            assert list(map(tuple, rows)) == [(first, "queued", 1), (second, "done", 3)]
            assert f'action="{action}"' not in client.get("/status").text
        finally:
            p.stop(timeout=10)


def test_skip_ends_the_child_drawing_that_job_and_starts_another(fake: Fake) -> None:
    """Phase 17m (D8): Skip is sent only for the job the child reports drawing; the child ends
    at once, saying why, and the next one starts without counting a failure."""
    p = fake.proxy("drawing:7,idle")
    p.start()
    wait_for(lambda: (p.status().current or job(id=0)).id == 7)
    assert not p.skip(8) and fake.commands() == []  # not the job drawn now
    assert p.skip(7)
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    assert fake.commands() == ["skip 7"]
    assert "Skipped Player 7." in log_text(p)
    assert "Starting a new worker process" not in log_text(p) and p.status().last_error is None
    assert not p.skip(7)  # nothing is drawn now


def test_skip_is_unconfirmed_on_timeout_even_when_later_applied(
    fake: Fake, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(worker_process, "SKIP_TIMEOUT", 0.1)
    job_id = a_job_id(fake.db_path)
    p = fake.proxy(
        f"cpu:{job_id},idle",
        companion_command=procs.cli_command(None, "companion", config=config_file),
    )
    p.start()
    wait_for(lambda: "cpu-reply" in fake.commands())
    gate = fake.state / "hold-skip"
    gate.touch()
    with ThreadPoolExecutor() as pool:
        response = pool.submit(p.skip, job_id)
        try:
            wait_for(lambda: f"skip {job_id}" in fake.commands())
            assert response.result(timeout=3) is None
            assert p._skip_requests == {}
            assert p.starts == 1
        finally:
            gate.unlink()
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")
    assert f"Skipped Player {job_id}." in log_text(p)


@pytest.mark.parametrize("endpoint", ["drawing", "cpu"])
def test_skip_deadline_includes_a_stalled_stdin_write(
    fake: Fake, config_file: Path, monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setattr(worker_process, "SKIP_TIMEOUT", 0.1)
    job_id = a_job_id(fake.db_path)
    p = fake.proxy(
        f"{endpoint}:{job_id},idle",
        companion_command=procs.cli_command(None, "companion", config=config_file),
    )
    p.start()
    wait_for(lambda: p.status().current is not None)
    if endpoint == "cpu":
        wait_for(lambda: "cpu-reply" in fake.commands())
    assert p._child is not None and p._child.stdin is not None
    stdin = p._child.stdin
    write = stdin.write
    entered, release = threading.Event(), threading.Event()

    def blocked_write(line):
        entered.set()
        assert release.wait(5)
        return write(line)

    monkeypatch.setattr(stdin, "write", blocked_write)
    with ThreadPoolExecutor(1) as pool:
        response = pool.submit(p.skip, job_id)
        try:
            assert entered.wait(2)
            assert response.result(timeout=1) is None
            assert p._skip_requests == {}
        finally:
            release.set()
    wait_for(lambda: p.starts == 2 and p.status().state == "idle")


def test_skip_deadline_includes_a_blocked_startup_command(fake: Fake, monkeypatch) -> None:
    monkeypatch.setattr(worker_process, "SKIP_TIMEOUT", 0.1)
    p = fake.proxy("drawing:7")
    assert p.generate_now(1)
    entered, release = threading.Event(), threading.Event()
    send = p._writer.send

    def hold_startup(out, message):
        if message["cmd"] == "generate-now":
            entered.set()
            assert release.wait(5)
        send(out, message)

    monkeypatch.setattr(p._writer, "send", hold_startup)
    p.start()
    with ThreadPoolExecutor(2) as pool:
        try:
            assert entered.wait(2)
            assert pool.submit(p.status).result(timeout=1).current is None
            assert pool.submit(p.skip, 7).result(timeout=1) is False
            pause = pool.submit(p.pause)
            wait_for(lambda: p.status().paused, timeout=1)
        finally:
            release.set()
        pause.result(timeout=2)
    wait_for(lambda: p.child_pid is None)
    generate, pause_command = fake.commands()
    assert decode(generate) == {"cmd": "generate-now", "career_id": 1, "request_id": 1}
    assert pause_command == "pause"


def test_quit_while_a_picture_is_drawn_ends_the_worker_at_once(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quit does not wait for the picture being drawn (user, 2026-11-22): the worker process
    ends at once, nothing is stored for the job, and the job goes back to the queue when a
    worker starts again."""
    from kitshot.persistence import jobs
    from kitshot.runtime.composition import build_runtime
    from kitshot.runtime.dependencies import Gpu

    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    conn.close()
    marker = tmp_path / "drawing"
    program = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--slow")
    rt = build_runtime(
        settings, Gpu(program=program), config=config_file, watch=False, echo_stderr=False
    )
    p = rt.worker
    assert p is not None

    def finish_sync() -> None:
        # A committed sync can still be publishing. The worker must exit before it finishes.
        wait_for(lambda: p.child_pid is None, timeout=worker_process.STOP_TIMEOUT)

    monkeypatch.setattr(rt.syncer, "stop", finish_sync)
    p.start()
    try:
        wait_for(marker.exists, timeout=60)  # a minute's picture has started
        wait_for(lambda: p.status().state == "running")
        t0 = time.monotonic()
        for _, step in rt.stop_steps():
            step()
        took = time.monotonic() - t0
    finally:
        p.stop(timeout=10)
    assert took < worker_process.STOP_TIMEOUT  # ended by itself, at once, not killed
    assert p.status().state == "stopped" and p.child_pid is None
    assert "is drawn again at the next start" in log_text(p)
    assert "did not stop within" not in log_text(p)
    conn = db.connect(settings.paths.db_path)
    try:
        assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
        assert conn.execute("SELECT COUNT(*) FROM jobs WHERE status = 'running'").fetchone()[0] == 1
        assert jobs.requeue_stale(conn) == 1  # what the next worker does first
    finally:
        conn.close()


def test_pause_while_a_picture_is_drawn_stops_it_until_resume(
    tmp_path: Path, config_file: Path
) -> None:
    from kitshot.runtime.composition import build_runtime
    from kitshot.runtime.dependencies import Gpu

    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    try:
        run_sync(conn, snapshot(world()), settings, save_file="career.fm")
        marker = tmp_path / "first-render-seed"
        program = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--slow-once")
        rt = build_runtime(
            settings, Gpu(program=program), config=config_file, watch=False, echo_stderr=False
        )
        p = rt.worker
        assert p is not None
        p.start()
        try:
            wait_for(lambda: marker.exists() and marker.stat().st_size > 0, timeout=60)
            wait_for(lambda: p.status().current is not None)
            seed = int(marker.read_text(encoding="utf-8"))
            first = p.status().current
            assert first is not None
            sheet, skipped, tier, rank = conn.execute(
                "SELECT traits_version, skipped, tier, rank FROM jobs WHERE id = ?", (first.id,)
            ).fetchone()
            assert sheet is not None

            p.pause()
            wait_for(
                lambda: p.child_pid is None and p.status().state == "paused",
                timeout=worker_process.STOP_TIMEOUT,
            )
            status = p.status()
            assert p.starts == 1 and status.paused and status.current is None
            assert not status.models_loaded and status.last_error is None
            assert status.done == status.failed == 0
            assert "Starting a new worker process" not in log_text(p)
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
            pack = settings.paths.fm_user_dir / "graphics" / "kitshot"
            assert not list(pack.glob("*/*.png"))
            row = conn.execute(
                "SELECT status, traits_version, skipped, tier, rank FROM jobs WHERE id = ?",
                (first.id,),
            ).fetchone()
            assert tuple(row) == ("queued", sheet, skipped, tier, rank)

            assert p.resume()
            wait_for(lambda: p.status().state == "idle" and p.status().done > 0, timeout=60)
            assert p.starts == 2
            image = conn.execute(
                "SELECT unique_id, seed, traits_version FROM images ORDER BY id LIMIT 1"
            ).fetchone()
            assert tuple(image) == (first.unique_id, seed, sheet)
            assert job_row(settings.paths.db_path, first.id)["status"] == "done"
        finally:
            p.stop(timeout=10)
    finally:
        conn.close()


@pytest.mark.parametrize("control", ["pause", "quit"])
@pytest.mark.parametrize("blocked", ["sqlite", "committed-reply"])
def test_controls_interrupt_a_companion_claim_and_fence_its_revision(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str, blocked: str
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"))
    proxy = WorkerProxy(worker_command(gpu, config_file), db_path=db_path, stop_timeout=10)
    claim_sent, held_reply = threading.Event(), threading.Event()
    claim_request = None
    relay, send = proxy._relay, proxy._send_to

    def observe_claim(message):
        nonlocal claim_request
        if message["method"] == "try_claim" and message["args"]["selected"]["unique_id"] == 1002:
            claim_request = message["id"]
            relay(message)
            claim_sent.set()
        else:
            relay(message)

    def deliver(child, cmd, **fields):
        if cmd == "cpu-reply" and fields["id"] == claim_request and blocked == "committed-reply":
            assert fields["result"]["unique_id"] == 1002
            held_reply.set()
            return True
        return send(child, cmd, **fields)

    monkeypatch.setattr(proxy, "_relay", observe_claim)
    monkeypatch.setattr(proxy, "_send_to", deliver)
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(lambda: proxy.status().done == 1 and proxy.status().state == "idle")
            run_sync(conn, snapshot([player(1001), player(1002)]), settings, save_file="career.fm")
            if blocked == "sqlite":
                conn.execute("BEGIN IMMEDIATE")
            proxy.wake()
            assert claim_sent.wait(10)
            if blocked == "sqlite":
                # The CPU dispatcher has not serviced the next request behind the claim.
                assert proxy._cpu is not None
                with pytest.raises(TimeoutError):
                    proxy._cpu.requests.request("poll").result(0.15)
            else:
                assert held_reply.wait(10)
                assert (
                    conn.execute("SELECT status FROM jobs WHERE unique_id=1002").fetchone()[0]
                    == "running"
                )
            assert proxy.status().models_loaded and proxy.status().current is None
            # Pause/Quit can overtake a late Skip for the previous draw during admission.
            previous = conn.execute("SELECT id, revision FROM jobs WHERE unique_id=1001").fetchone()
            assert proxy._send("skip", job=previous["id"], revision=previous["revision"])
            if control == "pause":
                proxy.pause()
                state = "paused"
            else:
                proxy.request_stop()
                state = "stopped"
            wait_for(lambda: proxy.child_pid is None and proxy.status().state == state, timeout=3)
            assert not proxy.status().models_loaded
            wait_for(lambda: worker_lock_released(db_path.parent), timeout=1)
            conn.rollback()
            row = conn.execute(
                "SELECT status, revision, traits_version FROM jobs WHERE unique_id=1002"
            ).fetchone()
            assert row["status"] == "queued"
            assert row["revision"] == int(blocked == "committed-reply")
            assert (row["traits_version"] is not None) == (blocked == "committed-reply")
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1
            assert "drain incomplete" not in log_text(proxy)
        finally:
            conn.rollback()
            proxy.stop(timeout=10)


@pytest.mark.parametrize(
    ("control", "exit_code"),
    [("pause", worker_process.PAUSED_EXIT), ("stop", worker_process.STOPPED_EXIT)],
)
def test_controls_end_a_gpu_child_while_its_skip_waits_for_the_companion(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str, exit_code: int
) -> None:
    settings = load_settings(defaults_path=config_file)
    marker = tmp_path / "drawing"
    gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--slow")
    proxy = WorkerProxy(worker_command(gpu, config_file), db_path=settings.paths.db_path)
    skip_sent = threading.Event()
    relay = proxy._relay

    def observe_skip(message):
        relay(message)
        if message["method"] == "skip":
            skip_sent.set()

    monkeypatch.setattr(proxy, "_relay", observe_skip)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(marker.exists)
            child, current = proxy._child, proxy.status().current
            assert child is not None and current is not None
            conn.execute("BEGIN IMMEDIATE")  # The companion cannot commit Skip until rollback.
            with ThreadPoolExecutor(1) as pool:
                result = pool.submit(proxy.skip, current.id, revision=current.revision)
                try:
                    assert skip_sent.wait(5)
                    if control == "pause":
                        proxy.pause()
                    else:
                        proxy.request_stop()
                    assert child.wait(timeout=3) == exit_code
                    assert result.result(timeout=1) is None
                finally:
                    conn.rollback()
        finally:
            proxy.stop(timeout=10)


def test_skip_while_a_picture_is_drawn_draws_the_next_one_and_keeps_the_job(
    tmp_path: Path, config_file: Path
) -> None:
    """Phase 17m (D8), with a real worker process and a slow fake renderer: Skip ends the
    process at once, nothing is stored for the job, which waits behind the rest of the queue
    with its sheet, and a new process draws the next job."""
    from kitshot.runtime.composition import build_runtime
    from kitshot.runtime.dependencies import Gpu

    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    conn.close()
    marker = tmp_path / "drawing"
    program = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--slow")
    rt = build_runtime(
        settings, Gpu(program=program), config=config_file, watch=False, echo_stderr=False
    )
    p = rt.worker
    assert p is not None
    p.start()
    try:
        wait_for(marker.exists, timeout=60)  # a minute's picture has started
        wait_for(lambda: p.status().state == "running" and p.status().current is not None)
        first = p.status().current
        assert first is not None
        pid = p.child_pid
        t0 = time.monotonic()
        assert p.skip(first.id)
        wait_for(lambda: p.child_pid not in (None, pid), timeout=30)
        took = time.monotonic() - t0
        wait_for(lambda: (p.status().current or first).id != first.id, timeout=60)
        assert took < 30  # not the minute the picture takes
        assert p.starts == 2
        assert f"Skipped {first.name}: drawn again after the rest of the queue." in log_text(p)
        assert "Starting a new worker process" not in log_text(p)
        conn = db.connect(settings.paths.db_path)
        try:
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
            row = conn.execute(
                "SELECT status, skipped, traits_version FROM jobs WHERE id = ?", (first.id,)
            ).fetchone()
            assert (row[0], row[1]) == ("queued", 1) and row[2] is not None
            order = [
                r[0]
                for r in conn.execute(
                    "SELECT id FROM jobs WHERE status = 'queued' ORDER BY skipped, tier, rank, id"
                )
            ]
            assert order[-1] == first.id
        finally:
            conn.close()
    finally:
        for _, step in rt.stop_steps():
            step()
        p.stop(timeout=10)


def test_exit_test_a_fault_on_the_third_job_is_shown_once_and_drawn_after_a_restart(
    tmp_path: Path, config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Phase 7's exit test: with a renderer that raises a fake fatal error on its third job,
    `kitshot serve` shows the fault once, keeps the job queued, and draws it after an
    automatic restart; no AttributeError appears anywhere."""
    from fastapi.testclient import TestClient

    from kitshot.cli import Gpu, main

    monkeypatch.setattr(worker_process, "DEFAULT_POLICY", RestartPolicy(backoff=(0.2,)))
    settings = load_settings(defaults_path=config_file)
    conn = db.connect(settings.paths.db_path)
    run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    conn.close()
    marker = tmp_path / "faulted"
    gpu = Gpu(program=(sys.executable, str(TESTS / "gpu_child.py"), str(marker)))
    seen: dict[str, str] = {}

    def fake_server(app, host: str, port: int) -> None:  # type: ignore[no-untyped-def]
        with TestClient(app, base_url=f"http://{host}:{port}") as client:

            def all_drawn() -> bool:
                seen["status"] = client.get("/status").text
                about = client.get(
                    "/settings/advanced"
                ).text  # the run's counts are here (Phase 12)
                return "3 made, 0 sent to review" in about and "state-idle" in seen["status"]

            wait_for(all_drawn, timeout=60)
            seen["page"] = client.get("/log").text  # the worker's log has a page (Phase 12)

    log = logging.getLogger("kitshot")
    out = io.StringIO()
    try:
        code = main(
            ["--config", str(config_file), "serve", "--no-watch"],
            gpu=gpu,
            out=out,
            run_server=fake_server,
        )
    finally:
        for handler in list(log.handlers):
            log.removeHandler(handler)
            handler.close()
    assert code == 0 and marker.exists()  # the fault happened
    page = seen["page"]
    assert page.count("GPU fault: RuntimeError: CUDA error: an illegal memory access") == 1
    assert page.count("Starting a new worker process") == 1
    conn = db.connect(settings.paths.db_path)
    try:
        rows = conn.execute("SELECT unique_id, status FROM jobs ORDER BY id").fetchall()
        drawn = conn.execute("SELECT unique_id FROM images WHERE is_current = 1").fetchall()
        errors = [r[0] or "" for r in conn.execute("SELECT error FROM jobs")]
    finally:
        conn.close()
    assert {r["status"] for r in rows} == {"done"}  # the third job too, after the restart
    assert len(drawn) == 3
    text = (settings.paths.data_dir / "logs" / "kitshot.log").read_text(encoding="utf-8")
    assert "Traceback" in text and "illegal memory access" in text  # the real stack is kept
    # Both worker processes ended by themselves: the one that faulted, and the one stopped.
    assert text.count("ended (exit code 0)") == 2 and "Fatal Python error" not in text
    for where in (page, seen["status"], text, *errors, out.getvalue()):
        assert "AttributeError" not in where


@pytest.mark.parametrize("repeat_fault", [False, True], ids=["retry", "review"])
def test_fault_reaches_supervisor_and_stuck_candidate_is_fenced_before_retry(
    config_file: Path, tmp_path: Path, repeat_fault: bool
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    (tmp_path / "stall-encoder-once").touch()
    gpu = [
        sys.executable,
        str(TESTS / "gpu_child.py"),
        str(tmp_path / "first-renderer"),
        "--fault-second-candidate",
    ]
    if repeat_fault:
        gpu.append("--repeat-fault")
    cpu = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    proxy = WorkerProxy(
        worker_command(gpu, config_file),
        db_path=db_path,
        policy=FAST,
        drain_timeout=0.5,
        companion_command=procs.cli_command(cpu, "companion", config=config_file),
    )
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(lambda: (tmp_path / "encoding").exists())
            if repeat_fault:
                wait_for(lambda: proxy.starts == 3 and proxy.status().reason == "queue_empty")
                row = conn.execute("SELECT status, error FROM jobs").fetchone()
                assert row["status"] == "failed" and "graphics driver failed twice" in row["error"]
                assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 0
            else:
                wait_for(lambda: proxy.status().done == 1)
                assert proxy.starts == 2
                assert conn.execute("SELECT status FROM jobs").fetchone()[0] == "done"
                assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1
            assert log_text(proxy).count("Starting a new worker process") == proxy.starts - 1
            assert "GPU fault: RuntimeError: CUDA error" in log_text(proxy)
            assert "drain incomplete" in log_text(proxy)
        finally:
            (tmp_path / "release").touch()
            proxy.stop(timeout=10)


@pytest.mark.parametrize(
    "control", ["pause", "skip", "quit", "gpu-eof", "cpu-eof", "timeout", "crash", "gpu-crash"]
)
def test_admitted_publication_survives_gpu_interruption_or_replays_after_cpu_loss(
    tmp_path: Path, config_file: Path, control: str
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    assert settings.paths.fm_user_dir is not None
    settings.paths.fm_user_dir.mkdir(exist_ok=True)
    drawing = tmp_path / "second-draw"
    cpu_program = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    command = worker_command(
        (sys.executable, str(TESTS / "gpu_child.py"), str(drawing), "--slow-second"), config_file
    )
    proxy = WorkerProxy(
        command,
        db_path=db_path,
        policy=FAST,
        drain_timeout=0.4 if control == "timeout" else 10,
        companion_command=procs.cli_command(cpu_program, "companion", config=config_file),
    )
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot(world()), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(lambda: (tmp_path / "published").exists() and drawing.exists())

            def both_tickets_reported() -> bool:
                # The CPU status reporter and the GPU render marker arrive independently.
                status = proxy.status()
                return (
                    status.done == 1 and status.cpu_stage == "publish" and status.cpu_pending == 2
                )

            wait_for(both_tickets_reported)
            current = proxy.status().current
            assert current is not None and not proxy.skip(current.id, revision=current.revision - 1)
            cpu = proxy._cpu
            assert cpu is not None
            assert conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 1
            if control in ("skip", "gpu-crash"):
                gpu = proxy._child
                assert gpu is not None
                if control == "gpu-crash":
                    gpu.kill()
                else:
                    assert proxy.skip(current.id, revision=current.revision)
                wait_for(lambda: proxy.child_pid not in (None, gpu.pid))
                assert cpu is proxy._cpu and cpu.process.poll() is None
                assert conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 1
            elif control == "crash":
                pid = proxy.child_pid
                cpu.process.kill()
                (tmp_path / "release").touch()
                wait_for(lambda: proxy.child_pid not in (None, pid))
                wait_for(
                    lambda: conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 0
                )
                assert "CPU companion stopped unexpectedly" in log_text(proxy)
                assert "graphics driver failed" not in log_text(proxy)
            else:
                if control == "pause":
                    proxy.pause()
                elif control in ("gpu-eof", "cpu-eof"):
                    gpu = proxy._child
                    assert gpu is not None and gpu.stdin is not None
                    gpu.stdin.close()
                    if control == "cpu-eof":
                        assert cpu.process.stdin is not None
                        cpu.process.stdin.close()
                else:
                    proxy.request_stop()
                wait_for(lambda: proxy.child_pid is None)
                if control != "timeout":
                    assert cpu.process.poll() is None
                    with pytest.raises(WorkerBusy), worker_lock(db_path.parent):
                        pytest.fail("session released worker.lock before CPU drain")
                    (tmp_path / "release").touch()
                if control == "pause":
                    wait_for(lambda: proxy.status().state == "paused")
                else:
                    proxy.stop(timeout=10)
                assert proxy.status().done == 1
                due = conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0]
                assert proxy.status().cpu_pack_due == bool(due)
                if control == "timeout":
                    assert cpu.process.poll() is not None and due == 1
                    assert "drain incomplete" in log_text(proxy)
                else:
                    assert due == 0 and "drain incomplete" not in log_text(proxy)
        finally:
            (tmp_path / "release").touch()
            proxy.stop(timeout=10)


@pytest.mark.parametrize("control", ["pause", "quit"])
def test_initial_cpu_poll_releases_worker_on_control_while_manual_encode_is_locked(
    config_file: Path, control: str
) -> None:
    from kitshot.persistence.image_store import manual_encode_lock

    paths = load_settings(defaults_path=config_file).paths
    proxy = WorkerProxy(
        worker_command(config=config_file), db_path=paths.db_path, drain_timeout=0.4
    )
    try:
        with manual_encode_lock(paths.data_dir, paths.fm_user_dir):
            proxy.start()
            # The GPU's first poll starts the companion, whose startup recovery is blocked.
            wait_for(lambda: proxy._cpu is not None)
            child = proxy._child
            assert child is not None and not worker_lock_released(paths.data_dir)
            if control == "pause":
                proxy.pause()
            else:
                proxy.request_stop()
            wait_for(lambda: worker_lock_released(paths.data_dir), timeout=3)
            assert child.returncode == 0 and proxy.child_pid is None
    finally:
        proxy.stop(timeout=5)


def test_pause_between_draws_bounds_a_stuck_publication_and_releases_worker_lock(
    config_file: Path, tmp_path: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    assert settings.paths.fm_user_dir is not None
    settings.paths.fm_user_dir.mkdir(exist_ok=True)
    gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"))
    cpu = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    proxy = WorkerProxy(
        worker_command(gpu, config_file),
        db_path=db_path,
        drain_timeout=0.3,
        companion_command=procs.cli_command(cpu, "companion", config=config_file),
    )
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(lambda: (tmp_path / "published").exists())
            wait_for(lambda: proxy.status().done == 1 and proxy.status().reason == "next_job")
            assert proxy.status().current is None
            companion = proxy._cpu
            assert companion is not None
            proxy.pause()
            wait_for(
                lambda: proxy.child_pid is None and proxy.status().state == "paused", timeout=5
            )
            assert companion.process.poll() is not None

            wait_for(lambda: worker_lock_released(db_path.parent), timeout=1)
            assert "drain incomplete" in log_text(proxy)
            assert conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 1
        finally:
            (tmp_path / "release").touch()
            proxy.stop(timeout=10)


@pytest.mark.parametrize("interruption", ["skip", "crash"])
def test_finalizer_failure_pauses_gpu_replacement_until_resume(
    config_file: Path, tmp_path: Path, interruption: str
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    marker = tmp_path / "second-draw"
    failure = tmp_path / "fail-master"
    failure.touch()
    (tmp_path / "release").touch()
    gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--slow-second")
    cpu = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    proxy = WorkerProxy(
        worker_command(gpu, config_file),
        db_path=db_path,
        policy=FAST,
        companion_command=procs.cli_command(cpu, "companion", config=config_file),
    )
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot(world()), settings, save_file="career.fm")
        proxy.start()
        try:
            failed_job = "SELECT id FROM jobs WHERE error LIKE '%master disk full%'"
            wait_for(lambda: conn.execute(failed_job).fetchone() is not None)
            failed = conn.execute(failed_job).fetchone()[0]
            drawing = proxy.status().current
            assert drawing is not None and drawing.id != failed
            if interruption == "skip":
                assert proxy.skip(drawing.id)
            else:
                assert proxy._child is not None
                proxy._child.kill()

            wait_for(lambda: proxy.status().reason == "paused_error")
            status = proxy.status()
            assert status.paused and status.last_error == f"Job {failed}: OSError: master disk full"
            assert status.values == {"error": status.last_error}
            assert proxy.child_pid is None and proxy.starts == 1
            assert "Starting a new worker process" not in log_text(proxy)
            assert len(proxy._failures.times) == int(interruption == "crash")
            assert job_row(db_path, failed)["status"] == "queued"
            assert proxy.generate_now() and proxy.status().paused
            failure.unlink()
            assert proxy.resume()
            wait_for(lambda: job_row(db_path, failed)["status"] == "done")
            assert proxy.starts == 2 and proxy.status().last_error is None
        finally:
            failure.unlink(missing_ok=True)
            proxy.stop(timeout=10)


def test_resume_can_overtake_the_gpu_receiving_a_finalizer_failure(
    config_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = load_settings(defaults_path=config_file)
    db_path = settings.paths.db_path
    failure = tmp_path / "fail-master"
    failure.touch()
    (tmp_path / "second-draw").touch()  # fail the first master immediately
    (tmp_path / "release").touch()
    gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"))
    cpu = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    proxy = WorkerProxy(
        worker_command(gpu, config_file),
        db_path=db_path,
        companion_command=procs.cli_command(cpu, "companion", config=config_file),
    )
    polled, deliver = threading.Event(), threading.Event()
    send = proxy._send_to

    def hold_error_reply(child, cmd, **fields):
        result = fields.get("result")
        if cmd == "cpu-reply" and isinstance(result, dict) and result.get("errors"):
            polled.set()
            assert deliver.wait(10)
        return send(child, cmd, **fields)

    monkeypatch.setattr(proxy, "_send_to", hold_error_reply)
    with closing(db.connect(db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            assert polled.wait(20)
            assert proxy.status().paused and "master disk full" in proxy.status().last_error
            failure.unlink()
            assert proxy.resume()
            deliver.set()
            wait_for(lambda: proxy.status().done == 1)
            assert proxy.starts == 2 and not proxy.status().paused
            assert proxy.status().last_error is None
        finally:
            deliver.set()
            proxy.stop(timeout=10)


def test_companion_dies_after_image_commit_before_status(config_file: Path, tmp_path: Path) -> None:
    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        (tmp_path / "crash-after-commit").touch()
        (tmp_path / "release").touch()
        gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"))
        cpu = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
        proxy = WorkerProxy(
            worker_command(gpu, config_file),
            db_path=settings.paths.db_path,
            policy=FAST,
            companion_command=procs.cli_command(cpu, "companion", config=config_file),
        )
        proxy.start()
        try:
            wait_for(lambda: proxy.starts == 2 and proxy.status().reason == "queue_empty")
            assert proxy.status().done == 1 and proxy.status().failed == 0
            assert conn.execute("SELECT COUNT(*) FROM images").fetchone()[0] == 1
            # EOF when waiting between draws also ends the entire session.
            endpoint = proxy._child
            assert endpoint is not None and endpoint.stdin is not None
            endpoint.stdin.close()
            wait_for(lambda: proxy.status().state == "stopped")
            assert proxy.child_pid is None and proxy._cpu is None
        finally:
            proxy.stop(timeout=10)


def test_skip_reports_companion_rejection_after_handoff_and_settles_on_gpu_loss(
    tmp_path: Path, config_file: Path
) -> None:
    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        marker = tmp_path / "master-accepted"
        gpu = (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--hold-handoff")
        proxy = WorkerProxy(
            worker_command(gpu, config_file), db_path=settings.paths.db_path, policy=FAST
        )
        proxy.start()
        try:
            wait_for(marker.exists)
            current = proxy.status().current
            assert current is not None
            pid = proxy.child_pid
            assert proxy.skip(current.id, revision=current.revision) is False
            assert proxy.child_pid == pid
            # Crash just before the next acknowledgement. Its waiting caller completes
            # on reap and the replacement retains the earlier committed image.
            marker.with_suffix(".crash").touch()
            assert proxy.skip(current.id) is None
            wait_for(lambda: proxy.starts == 2 and proxy.status().reason == "queue_empty")
            row = conn.execute(
                "SELECT status, skipped FROM jobs WHERE id=?", (current.id,)
            ).fetchone()
            assert tuple(row) == ("done", 0)
        finally:
            proxy.stop(timeout=10)


def test_cli_companion_close_failure_preserves_the_original_error(tmp_path: Path) -> None:
    from unittest.mock import patch

    from kitshot.runtime.companion_process import companion_client

    with patch("kitshot.runtime.companion_process.CompanionChild") as constructor:
        constructor.return_value.close.side_effect = OSError("drain lost")
        primary = RuntimeError("render failed")
        with pytest.raises(RuntimeError) as raised, companion_client(tmp_path / "db", None):
            raise primary
        assert raised.value is primary
        assert any("drain lost" in note for note in primary.__notes__)
        with pytest.raises(OSError, match="drain lost"), companion_client(tmp_path / "db", None):
            pass


def test_fm_release_keeps_inflight_cpu_publication_across_gpu_replacement(tmp_path, config_file):
    from kitshot.persistence.settings import set_overrides

    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    settings.paths.fm_user_dir.mkdir(exist_ok=True)
    marker = tmp_path / "gpu"
    command = worker_command(
        (sys.executable, str(TESTS / "gpu_child.py"), str(marker), "--fm-running"), config_file
    )
    cpu_program = (sys.executable, str(TESTS / "companion_child.py"), str(tmp_path))
    proxy = WorkerProxy(
        command,
        db_path=path,
        policy=FAST,
        companion_command=procs.cli_command(cpu_program, "companion", config=config_file),
    )
    with closing(db.connect(path)) as conn:
        set_overrides(conn, {"schedule.generate_while_fm_running": True}, config_file)
        run_sync(conn, snapshot([player(1001)]), settings, save_file="career.fm")
        proxy.start()
        try:
            wait_for(lambda: (tmp_path / "published").exists() and proxy.status().done == 1)
            first_pid = proxy.child_pid
            cpu = proxy._cpu
            assert cpu and first_pid is not None
            # Keep publication in flight while FM policy takes back the GPU.
            saved = list(
                map(
                    tuple,
                    conn.execute(
                        "SELECT unique_id, version, seed, traits_version FROM images ORDER BY id"
                    ),
                )
            )
            assert len(saved) == 1 and saved[0][0] == 1001
            reserved = list(
                map(
                    tuple,
                    conn.execute(
                        "SELECT id, revision, reserved_portrait_version, status FROM jobs ORDER BY id"
                    ),
                )
            )
            assert conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 1
            set_overrides(conn, {"schedule.generate_while_fm_running": False}, config_file)
            proxy.wake()
            wait_for(lambda: proxy.child_pid not in (None, first_pid))
            assert proxy._cpu is cpu and cpu.process.poll() is None
            (tmp_path / "release").touch()
            wait_for(lambda: proxy.status().cpu_pending == 0 and proxy.status().state == "idle")
            assert conn.execute("SELECT COUNT(*) FROM worker_pack_due").fetchone()[0] == 0
            assert Path(conn.execute("SELECT published_path FROM images").fetchone()[0]).is_file()
            assert (
                list(
                    map(
                        tuple,
                        conn.execute(
                            "SELECT unique_id, version, seed, traits_version FROM images ORDER BY id"
                        ),
                    )
                )
                == saved
            )
            assert (
                list(
                    map(
                        tuple,
                        conn.execute(
                            "SELECT id, revision, reserved_portrait_version, status FROM jobs ORDER BY id"
                        ),
                    )
                )
                == reserved
            )
            assert proxy.status().done == 1 and not proxy.status().failed
            assert proxy.status().last_error is None and not proxy.status().gpu_fault
            assert "Starting a new worker process" not in log_text(proxy)
            proxy.pause()
            wait_for(lambda: proxy.status().state == "paused" and proxy.child_pid is None)
        finally:
            (tmp_path / "release").touch()
            proxy.stop(timeout=10)
        assert cpu.process.poll() is not None


@pytest.mark.parametrize("control", ["pause_resume", "quit", "reload_skip", "failed_drain"])
def test_idle_cpu_reaping_retains_worker_lock_and_controls(fake, monkeypatch, control):
    from concurrent.futures import Future
    from unittest.mock import Mock

    job_id = a_job_id(fake.db_path)
    proxy = fake.proxy(f"cpu:{job_id},idle", drain_timeout=8)
    monkeypatch.setattr(worker_process, "RESPAWN_SECONDS", 0)
    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (0,))
    commits = []
    proxy._on_portrait_commit = lambda: commits.append(True)
    ready = {
        "revision": 2,
        "stage": None,
        "pending": 0,
        "released": 1,
        "completed": 1,
        "done": 1,
        "failed": 0,
        "error": None,
        "ticket_ids": [],
        "errors": [],
        "outcomes": [],
        "published": [],
        "retire_ready": True,
    }
    cpu = proxy._cpu = Mock()
    cpu.requests.session = "warm"
    poll = Future()
    poll.set_result(ready)
    cpu.requests.request.return_value = poll
    entered, release = threading.Event(), threading.Event()

    def close(timeout, *, abandon):
        assert not abandon and 0 < timeout <= 8
        entered.set()
        assert release.wait(5)
        if control == "failed_drain":
            raise BrokenPipeError("no drain acknowledgement")
        return ready

    cpu.close.side_effect = close
    proxy._observe(ready)
    proxy.start()
    try:
        assert entered.wait(5)
        assert not worker_lock_released(fake.db_path.parent)
        if control == "quit":
            proxy.request_stop()
        elif control == "pause_resume":
            proxy.pause()
            proxy.resume()
        elif control == "reload_skip":
            proxy.reload_environment()
            # Send a real skip. The GPU can exit before the CPU finishes closing.
            proxy._send("skip", job=job_id, revision=0)
    finally:
        release.set()
    if control == "quit":
        proxy.stop()
        assert proxy.starts == 1
    else:
        wait_for(lambda: proxy.starts == 2 and proxy.status().state == "idle")
        assert not proxy.status().paused
        assert not worker_lock_released(fake.db_path.parent)
        assert proxy._cpu_failures == int(control == "failed_drain")
        assert proxy._done == 1
        proxy.stop()
    # The standalone second GPU double reports a separate completed portrait.
    assert proxy.status().done == (1 if control == "quit" else 2)
    assert len(commits) == 1
    assert cpu.close.call_count == 1
    assert worker_lock_released(fake.db_path.parent)
    assert job_row(fake.db_path, job_id)["status"] == "queued"


RETIREMENT_BUDGET = 0.2


def _child_reaped(child: subprocess.Popen[str]) -> bool:
    return child.returncode is not None and all(
        stream is None or stream.closed for stream in (child.stdin, child.stdout, child.stderr)
    )


def _exercise_hung_retirement(
    fake: Fake,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    consumed: float,
    reset_deadline: bool = False,
    leak_cpu: bool = False,
) -> None:
    from kitshot.runtime.companion_process import CompanionChild

    elapsed = 0.0
    job_id = a_job_id(fake.db_path)
    proxy = fake.proxy(f"cpu:{job_id},idle", drain_timeout=RETIREMENT_BUDGET, clock=lambda: elapsed)
    monkeypatch.setattr(worker_process, "COMPANION_RETRY_DELAYS", (0,))
    received = tmp_path / "poll-received"
    cpu = proxy._cpu = CompanionChild(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; from pathlib import Path; "
                "sys.stdin.readline(); Path(sys.argv[1]).touch(); time.sleep(30)"
            ),
            str(received),
        ],
        fake.db_path,
        disconnected=proxy._lost_cpu,
        echo_stderr=False,
    )
    proxy._mirror.retire_ready = True
    gpu_children: list[subprocess.Popen[str]] = []
    gpu_reaped_before_cpu: list[bool] = []
    poll_budgets: list[float] = []
    close_budgets: list[float] = []
    spawn = proxy._spawn
    reap = proxy._reap
    request = cpu.requests.request
    close = cpu.close

    def track_spawn():
        child = spawn()
        gpu_children.append(child)
        return child

    def track_reap(child):
        nonlocal elapsed
        code = reap(child)
        if child is gpu_children[0]:
            elapsed += consumed / 2
        return code

    def time_out_poll(method, **args):
        future = request(method, **args)
        if method == "poll":
            result = future.result

            def wait_for_poll(timeout):
                nonlocal elapsed
                poll_budgets.append(timeout)
                # The real child has read the request and will never reply. Split logical
                # time across this timeout and GPU reaping to exercise one shared deadline.
                wait_for(received.exists, timeout=5)
                try:
                    return result(timeout=0)
                finally:
                    elapsed += consumed / 2

            monkeypatch.setattr(future, "result", wait_for_poll)
        return future

    def observe_close(timeout, *, abandon):
        close_budgets.append(timeout)
        gpu_reaped_before_cpu.append(proxy.child_pid is None and _child_reaped(gpu_children[0]))
        if leak_cpu:
            raise TimeoutError("simulated CPU cleanup omission")
        return close(timeout, abandon=abandon)

    monkeypatch.setattr(proxy, "_spawn", track_spawn)
    monkeypatch.setattr(proxy, "_reap", track_reap)
    monkeypatch.setattr(cpu.requests, "request", time_out_poll)
    monkeypatch.setattr(cpu, "close", observe_close)
    if reset_deadline:
        close_cpu = proxy._close_cpu
        monkeypatch.setattr(proxy, "_close_cpu", lambda deadline=None: close_cpu())

    try:
        proxy.start()
        try:
            wait_for(lambda: proxy.starts == 2 and proxy.status().state == "idle", timeout=5)
            assert poll_budgets == [RETIREMENT_BUDGET]
            assert received.is_file()
            assert close_budgets == [RETIREMENT_BUDGET - consumed], "CPU drain reset the deadline"
            assert gpu_reaped_before_cpu == [True]
            assert _child_reaped(cpu.process), "CPU companion leaked"
            assert proxy._cpu is None
            assert proxy._cpu_failures == 1 and not proxy._cpu_dead.is_set()
            assert job_row(fake.db_path, job_id)["status"] == "queued"
        finally:
            proxy.stop(timeout=5)
        assert len(gpu_children) == 2
        assert all(_child_reaped(child) for child in gpu_children), "GPU worker leaked"
        assert proxy._thread is not None and not proxy._thread.is_alive()
        assert worker_lock_released(fake.db_path.parent)
    finally:
        # The negative control leaves the real child live until the assertion has observed it.
        # Keep test failures from leaking children on the test runner.
        if not _child_reaped(cpu.process):
            with suppress(OSError, TimeoutError, subprocess.TimeoutExpired):
                close(0, abandon=True)
        for child in gpu_children:
            if not _child_reaped(child):
                procs.wait_or_kill(child, timeout=0)
                procs.close_streams(child.stdin, child.stdout, child.stderr)


@pytest.mark.parametrize(
    "consumed",
    [
        pytest.param(RETIREMENT_BUDGET, id="exhausted"),
        pytest.param(RETIREMENT_BUDGET / 2, id="partial"),
    ],
)
def test_hung_retirement_poll_reaps_gpu_and_cpu_with_one_budget(
    fake: Fake, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, consumed: float
) -> None:
    _exercise_hung_retirement(fake, tmp_path, monkeypatch, consumed=consumed)


@pytest.mark.parametrize(
    ("reset_deadline", "leak_cpu", "error"),
    [
        pytest.param(True, False, "CPU drain reset the deadline", id="reset-deadline"),
        pytest.param(False, True, "CPU companion leaked", id="leaked-child"),
    ],
)
def test_hung_retirement_detects_a_broken_cleanup_contract(
    fake: Fake,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reset_deadline: bool,
    leak_cpu: bool,
    error: str,
) -> None:
    with pytest.raises(AssertionError, match=error):
        _exercise_hung_retirement(
            fake,
            tmp_path,
            monkeypatch,
            consumed=RETIREMENT_BUDGET / 2,
            reset_deadline=reset_deadline,
            leak_cpu=leak_cpu,
        )


def test_gpu_reply_router_settles_malformed_and_outstanding_requests():
    from queue import Queue

    from kitshot.runtime.companion_rpc import CompanionDisconnected, Requests

    requests = Requests(lambda _: None, "gpu")
    missing, notes, valid, busy, *pending = [requests.request("poll") for _ in range(7)]
    controls = Queue()
    out = io.StringIO()
    messages = [
        {"session": "gpu", "id": 1, "error_type": "ValueError"},
        {"session": "gpu", "id": 2, "error_type": "ValueError", "error": "bad", "notes": [1]},
        {"session": "foreign", "id": 3, "result": "foreign"},
        {"session": "gpu", "id": 3, "result": None},
        {"session": "gpu", "id": 3, "result": "duplicate"},
        {
            "session": "gpu",
            "id": 4,
            "error_type": "OperationalError",
            "error": "busy",
            "sqlite_errorcode": sqlite3.SQLITE_BUSY,
            "notes": ["retry"],
        },
        {"session": "gpu", "id": True, "result": None},
    ]

    def incoming():
        yield from (encode({"cmd": "cpu-reply", **message}) for message in messages)
        pytest.fail("Router continued reading a broken channel")

    worker_child._route_replies(incoming(), requests, controls, ChildLink(out))
    for future in (missing, notes):
        assert isinstance(future.exception(timeout=0), ValueError)
    assert valid.result(timeout=0) is None
    with pytest.raises(sqlite3.OperationalError, match="busy") as caught:
        busy.result(timeout=0)
    assert caught.value.sqlite_errorcode == sqlite3.SQLITE_BUSY
    assert caught.value.__notes__ == ["retry"]
    for future in pending:
        assert isinstance(future.exception(timeout=0), CompanionDisconnected)
    assert controls.get_nowait() is None
    assert decode(out.getvalue()) == {"type": "input-closed"}


def test_gpu_router_disconnects_even_if_close_notification_fails():
    from queue import Queue

    from kitshot.runtime.companion_rpc import CompanionDisconnected, Requests

    requests = Requests(lambda _: None, "gpu")
    pending = [requests.request("poll") for _ in range(3)]
    controls = Queue()

    class BrokenLink(ChildLink):
        def send(self, message):
            raise BrokenPipeError

    with pytest.raises(BrokenPipeError):
        worker_child._route_replies([], requests, controls, BrokenLink(io.StringIO()))
    for future in pending:
        assert isinstance(future.exception(timeout=0), CompanionDisconnected)
    assert controls.get_nowait() is None


def test_model_folder_configuration_failure_is_recoverable(fake):
    from kitshot.i18n import Translator
    from kitshot.setup.models import worker_cache_env
    from kitshot.web.messages import worker_sentence

    broken = True

    def environment():
        if broken:
            raise PermissionError("synthetic model folder denied")
        return worker_cache_env(None)

    proxy = fake.proxy("idle", environment=environment)
    job_id = a_job_id(fake.db_path)
    proxy.start()
    wait_for(lambda: proxy.status().reason == "model_cache_error")
    assert proxy.child_pid is None and proxy.starts == 0
    assert job_row(fake.db_path, job_id)["status"] == "queued"
    status = proxy.status()
    assert "model cache" in worker_sentence(status, Translator("en"))
    assert "모델 캐시" in worker_sentence(status, Translator("ko"))
    broken = False
    proxy.resume()
    wait_for(lambda: proxy.status().state == "idle")
    broken = True
    proxy.reload_environment()
    # The lightweight idle double exits on Pause; emulate its between-job reload exit.
    proxy._send("pause")
    wait_for(lambda: proxy.status().reason == "model_cache_error")
    assert proxy.child_pid is None
    assert job_row(fake.db_path, job_id)["status"] == "queued"
    broken = False
    proxy.resume()
    wait_for(lambda: proxy.status().state == "idle")


def test_worker_and_companion_follow_the_same_configured_cache_on_reload(
    config_file, tmp_path, monkeypatch
):
    from kitshot.persistence.settings import load_model_cache_dir, local_path
    from kitshot.setup.folder_setup import write_local_path
    from kitshot.setup.models import worker_cache_env

    first, second = tmp_path / "first cache", tmp_path / "second cache"
    first.mkdir()
    second.mkdir()
    write_local_path(local_path(config_file), "model_cache_dir", str(first))
    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    program = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"), "--fm-running")
    launched = []
    popen = procs.popen_json

    def capture(command, **kw):
        launched.append((command[-1], kw["env"]["HF_HUB_CACHE"]))
        return popen(command, **kw)

    monkeypatch.setattr(procs, "popen_json", capture)
    proxy = WorkerProxy(
        worker_command(program, config_file),
        db_path=settings.paths.db_path,
        environment=lambda: worker_cache_env(load_model_cache_dir(config_file)),
        echo_stderr=False,
    )
    proxy.start()
    try:
        wait_for(lambda: proxy.status().reason == "fm_running")
        assert launched == [("worker", str(first / "hub")), ("companion", str(first / "hub"))]
        write_local_path(local_path(config_file), "model_cache_dir", str(second))
        proxy.reload_environment()
        wait_for(lambda: proxy.starts == 2 and proxy.status().reason == "fm_running")
        assert launched[2:] == [("worker", str(second / "hub")), ("companion", str(second / "hub"))]
        assert a_job_id(settings.paths.db_path) is not None
    finally:
        proxy.stop(timeout=10)


@pytest.mark.parametrize("failure", ["denied", "changed"])
def test_configuration_failure_before_companion_launch_keeps_jobs_queued(
    config_file, tmp_path, monkeypatch, failure
):
    from kitshot.setup.models import worker_cache_env

    settings = load_settings(defaults_path=config_file)
    with closing(db.connect(settings.paths.db_path)) as conn:
        run_sync(conn, snapshot(world()), settings, save_file="career.fm")
    program = (sys.executable, str(TESTS / "gpu_child.py"), str(tmp_path / "draw"), "--fm-running")
    calls = 0
    launched = []
    popen = procs.popen_json

    def environment():
        nonlocal calls
        calls += 1
        if calls == 2:
            if failure == "denied":
                raise PermissionError("synthetic failure before companion launch")
            return worker_cache_env(tmp_path / "changed-cache")
        return worker_cache_env(None)

    def capture(command, **kw):
        launched.append(command[-1])
        return popen(command, **kw)

    monkeypatch.setattr(procs, "popen_json", capture)
    proxy = WorkerProxy(
        worker_command(program, config_file),
        db_path=settings.paths.db_path,
        environment=environment,
        echo_stderr=False,
    )
    job_id = a_job_id(settings.paths.db_path)
    proxy.start()
    try:
        wait_for(lambda: proxy.status().reason == "model_cache_error" and proxy.child_pid is None)
        assert launched == ["worker"]
        assert job_row(settings.paths.db_path, job_id)["status"] == "queued"
        if failure == "changed":
            assert "changed during worker launch" in proxy.status().values["error"]
        proxy.resume()
        wait_for(lambda: proxy.status().reason == "fm_running")
        assert launched == ["worker", "worker", "companion"]
    finally:
        proxy.stop(timeout=10)


def test_replacement_gpu_rejects_changed_cache_with_retained_companion(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from kitshot.setup.models import CacheInspectionError, worker_cache_env

    old = worker_cache_env(tmp_path / "old-cache")
    current = worker_cache_env(tmp_path / "new-cache")
    proxy = WorkerProxy(["unused"], db_path=tmp_path / "facegen.db", environment=lambda: current)
    proxy._launch_env = old
    proxy._cpu = Mock()
    spawn = Mock()
    monkeypatch.setattr(procs, "popen_json", spawn)
    with pytest.raises(CacheInspectionError, match="changed during worker launch"):
        proxy._spawn()
    spawn.assert_not_called()
    assert proxy._launch_env == old
