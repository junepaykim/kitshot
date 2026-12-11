"""GPU worker child endpoint: pipe link, log forwarding, command/reply routing, and serve_child."""

from __future__ import annotations

import logging
import os
import threading
from collections.abc import Callable, Iterable
from functools import partial
from pathlib import Path
from queue import Queue
from typing import TYPE_CHECKING, Any, TextIO

from kitshot.core.kit_values import KitError, KitTable
from kitshot.core.settings_values import Settings
from kitshot.datasource.kits import KitInputs, kit_inputs, load_kits
from kitshot.platform.pipes import PipeLink, decode
from kitshot.render.gpu import prepare_environment
from kitshot.render.renderer import Renderer, Tagger
from kitshot.render.rocm_probe import ProbeSession
from kitshot.runtime.companion_process import SESSION_ENV
from kitshot.runtime.companion_rpc import RemoteCompanion, Requests
from kitshot.runtime.contracts import Exit, LogLine, WorkerStatus
from kitshot.runtime.worker_service import WorkerService
from kitshot.runtime.worker_wire import job_to_json, line_to_json, status_to_json

if TYPE_CHECKING:
    from kitshot.setup.hardware import Hardware

logger = logging.getLogger("kitshot")


class ChildLink(PipeLink):
    """The child's runtime.contracts.Link implementation: messages to the parent."""

    def __init__(self, out: TextIO) -> None:
        super().__init__(out)
        self._last_status: dict[str, Any] | None = None

    def line(self, line: LogLine) -> None:
        self.send(line_to_json(line))

    def status(self, read: Callable[[], WorkerStatus]) -> None:
        # Read and send under one lock, so two threads cannot send in the wrong order.
        with self._lock:
            data = status_to_json(read())
            if data != self._last_status:
                self._last_status = data
                self.send({"type": "status", "status": data})

    def generate_now_finished(self, request_id: int) -> None:
        self.send({"type": "generate-now-finished", "request_id": request_id})

    def skip_result(self, request: str, job: int, revision: int, applied: bool | None) -> None:
        self.send(
            {
                "type": "skip-result",
                "request_id": request,
                "job": job,
                "revision": revision,
                "applied": applied,
            }
        )

    def exit(self, ex: Exit) -> None:
        self.send(
            {"type": "exit", "reason": ex.reason, "message": ex.message, "job": job_to_json(ex.job)}
        )


class _ForwardHandler(logging.Handler):
    """Sends the child's "kitshot" log records to the parent, tracebacks included."""

    def __init__(self, link: ChildLink) -> None:
        super().__init__(logging.INFO)
        self._link = link
        self.setFormatter(logging.Formatter("%(message)s"))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._link.send({"type": "log", "level": record.levelno, "text": self.format(record)})
        except Exception:  # noqa: BLE001 - logging must never raise
            self.handleError(record)


def _apply_skips(
    skips: Queue[dict[str, Any] | None],
    svc: WorkerService,
    exit_now: Callable[[int], Any],
    link: ChildLink | None,
) -> None:
    for message in iter(skips.get, None):
        job_id, revision = message.get("job"), message.get("revision")
        if not isinstance(job_id, int):
            continue
        acknowledge = None
        if link is not None and (request := message.get("request_id")):
            acknowledge = partial(link.skip_result, request, job_id, revision)
        try:
            skipped = svc.skip(job_id, exit_now, revision=revision, acknowledge=acknowledge)
        except Exception:
            logger.exception("Could not skip job %d", job_id)
            if acknowledge is not None:
                acknowledge(None)
        else:
            if not skipped:
                logger.info("worker process: job %d is not being drawn: no skip", job_id)


def _read_commands(
    commands: Iterable[str],
    svc: WorkerService,
    exit_now: Callable[[int], Any] = os._exit,
    link: ChildLink | None = None,
) -> None:
    # Keep Skip requests in arrival order while Pause and Quit can interrupt a stalled Skip.
    skips: Queue[dict[str, Any] | None] = Queue()
    threading.Thread(
        target=_apply_skips, args=(skips, svc, exit_now, link), name="kitshot-skips", daemon=True
    ).start()
    last_request_id = 0
    try:
        for raw in commands:
            message = decode(raw)
            match message.get("cmd") if message else None:
                case "pause":
                    svc.pause(exit_now)
                case "resume":
                    svc.resume()
                case "generate-now":
                    career_id, request_id = message.get("career_id"), message.get("request_id")
                    # Concurrent clicks can reach the pipe in the opposite order.
                    if (
                        type(career_id) is int
                        and type(request_id) is int
                        and request_id > last_request_id
                    ):
                        last_request_id = request_id
                        svc.generate_now(career_id, request_id)
                case "wake":
                    svc.wake()
                case "reload":
                    svc.request_reload()
                case "skip":
                    skips.put(message)
                case "stop":
                    break
                case _:
                    logger.warning("worker process: not a command: %r", raw[:200])
    except (OSError, ValueError):
        pass  # the pipe broke: the parent is gone
    finally:
        skips.put(None)
    svc.stop_now(exit_now)


def _route_replies(
    commands: Iterable[str], requests: Requests, controls: Queue[str | None], link: ChildLink
) -> None:
    # Deliver CPU replies even while another thread is handling a control command.
    try:
        for raw in commands:
            message = decode(raw)
            if message and message.get("cmd") == "cpu-reply":
                requests.receive(message)
            else:
                controls.put(raw)
    finally:
        link.send({"type": "input-closed"})
        requests.disconnect()
        controls.put(None)


def serve_child(
    settings: Settings,
    *,
    defaults_path: Path | None,
    renderer_factory: Callable[[str], Renderer],
    tagger_factory: Callable[[], Tagger],
    fm_check: Callable[[], bool | None],
    commands: Iterable[str],
    out: TextIO,
    generate_now: bool = False,
    kits: KitTable | None = None,
    models_ready: Callable[[str], bool] | None = None,
    card_check: Callable[[], Hardware] | None = None,
    exit_now: Callable[[int], Any] = os._exit,
) -> Exit:
    """`kitshot worker`: run the worker loop, talking to the parent, until it ends. Returns
    why it ended, as told to the parent. Pause and Quit while a job is drawn call `exit_now`."""
    prepare_environment()
    probes = ProbeSession()

    def reap_then_exit(code: int) -> Any:
        try:
            probes.cancel()
        finally:
            exit_now(code)

    link = ChildLink(out)
    handler = _ForwardHandler(link)
    saved = logger.level, logger.propagate
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        inputs: KitInputs | None = None  # None: an injected table stays fixed
        if kits is None:
            try:
                inputs = kit_inputs(settings.paths.data_dir, settings.paths.fm_install_dir)
                kits = load_kits(
                    data_dir=settings.paths.data_dir,
                    install_dir=settings.paths.fm_install_dir,
                )
            except KitError as exc:
                ex = Exit("crashed", f"kits: {exc}")
                link.exit(ex)
                return ex
        remote = None
        if session := os.environ.get(SESSION_ENV):
            requests = Requests(link.send, session)
            remote = RemoteCompanion(requests, settings.paths.data_dir)
            controls: Queue[str | None] = Queue()
            threading.Thread(
                target=_route_replies,
                args=(commands, requests, controls, link),
                name="kitshot-replies",
                daemon=True,
            ).start()
            commands = iter(controls.get, None)
        svc = WorkerService(
            settings.paths.db_path,
            renderer_factory=renderer_factory,
            tagger_factory=tagger_factory,
            defaults_path=defaults_path,
            kits=kits,
            kit_inputs=inputs,
            fm_check=fm_check,
            generate_now=generate_now,
            link=link,
            companion=remote,
            models_ready=models_ready,
            card_check=card_check,
        )
        reader = threading.Thread(
            target=_read_commands,
            args=(commands, svc, reap_then_exit, link),
            name="kitshot-commands",
            daemon=True,
        )
        with probes.activate():
            reader.start()
            svc.run()
        ex = svc.exit or Exit("stopped")
        link.exit(ex)
        return ex
    finally:
        logger.removeHandler(handler)
        logger.setLevel(saved[0])
        logger.propagate = saved[1]
