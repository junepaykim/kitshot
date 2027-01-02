"""GPU worker loop; settings and queue changes apply before the next job."""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
import time
import tomllib
import traceback
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import closing
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from kitshot.core.job_records import Job, JobFilter
from kitshot.core.kit_values import KitError, KitTable
from kitshot.core.settings_values import Paths, Settings
from kitshot.datasource.kits import KitInputs, kit_inputs, load_kits, with_pack_kits
from kitshot.persistence import db, jobs, masks, publication
from kitshot.persistence.jobs import JobGone, load_career, queued_counts
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.draw_files import SheetInputs, claim_and_prepare
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.publish import RELOAD_HINT, PublishError, PublishReport
from kitshot.pipeline.worker import (
    PRE_ENCODE_JOBS,
    JobOutcome,
    PostCommitError,
    Worker,
)
from kitshot.render.gpu import is_fatal
from kitshot.render.renderer import Renderer, Tagger
from kitshot.render.rocm_diagnostics import RocmSnapshot, observing
from kitshot.runtime.companion_rpc import CompanionDisconnected
from kitshot.runtime.contracts import (
    Exit,
    ExitReason,
    GenerateNow,
    Link,
    LogLevel,
    LogLine,
    WorkerStatus,
    ZImageExecution,
)
from kitshot.runtime.locks import fm_running
from kitshot.runtime.logging import LOG_LINES, PYTHON_LEVELS, logger, stamp, utc_now
from kitshot.runtime.policy import BUSY_TIMEOUT_MS, FM_POLL_SECONDS, IDLE_UNLOAD_SECONDS
from kitshot.runtime.report import redact, rocm_log
from kitshot.runtime.worker_results import decode_outcome, decode_report, outcome_log
from kitshot.runtime.worker_session import run_worker_session
from kitshot.runtime.worker_wire import (
    PAUSED_EXIT,
    SKIPPED_EXIT,
    STOPPED_EXIT,
    current_queue_career,
)
from kitshot.setup import hardware
from kitshot.setup.models import CacheInspectionError

if TYPE_CHECKING:
    from kitshot.runtime.companion_rpc import RemoteCompanion
    from kitshot.setup.hardware import Hardware

IDLE_POLL_SECONDS = 15.0
PACK_SCAN_INTERVAL = 30.0
"""How often an idle worker looks at the queue when nothing wakes it."""
MODELS_MISSING = (
    "the models are not downloaded yet: download them once from the dashboard (Set up), or"
    " with `kitshot models --download`; {n} job(s) wait"
)
GPU_FAULT_ADVICE = (
    "The graphics driver reported an error, and this run of Kitshot cannot draw any more. "
    "Close Kitshot and start it again to continue; the queue is kept."
)
CHILD_FAULT_DETAIL = "the graphics driver reported an error; this worker process ends"


def _retryable_claim_error(exc: Exception) -> bool:
    if isinstance(exc, sqlite3.OperationalError):
        # Extended SQLite result codes keep their primary code in the low byte.
        code = getattr(exc, "sqlite_errorcode", None)
        return code is None or code & 0xFF in (
            sqlite3.SQLITE_BUSY,
            sqlite3.SQLITE_LOCKED,
            sqlite3.SQLITE_INTERRUPT,
            sqlite3.SQLITE_PROTOCOL,
        )
    return isinstance(exc, ConnectionError)


class WorkerService:
    def __init__(
        self,
        db_path: Path,
        *,
        renderer_factory: Callable[[str], Renderer],
        tagger_factory: Callable[[], Tagger],
        defaults_path: Path | None = None,
        kits: KitTable | None = None,
        kit_inputs: KitInputs | None = None,
        fm_check: Callable[[], bool | None] = fm_running,
        start_paused: bool = False,
        generate_now: bool = False,
        clock: Callable[[], float] = time.monotonic,
        conn: sqlite3.Connection | None = None,
        link: Link | None = None,
        models_ready: Callable[[str], bool] | None = None,
        card_check: Callable[[], Hardware] | None = None,
        mask_processor: MaskProcessor | None = None,
        companion: RemoteCompanion | None = None,
    ) -> None:
        self.db_path = db_path
        self._card_check = cache(card_check) if card_check is not None else None
        self._sample_card = card_check
        self._zimage: ZImageExecution | None = None
        self._zimage_card: Hardware | None = None
        self._mask_processor = mask_processor
        self._companion = companion
        self._cpu_stage: str | None = None
        self._cpu_pending = 0
        self._cpu_pack_due = False
        self._cpu_last_error: str | None = None
        self._cpu_active_error: str | None = None
        self._release_wait: Future[None] | None = None
        self._next_pack_retry = 0.0
        self._models_ready = models_ready
        """Optional check for the files of a configured model, before drawing."""
        self.defaults_path = defaults_path
        self._kits = kits
        self._fixed_kits = kits is not None and kit_inputs is None
        self._kit_inputs = kit_inputs if kits is not None else None
        self._pack_checked = float("-inf")
        self._renderer_factory = renderer_factory
        self._tagger_factory = tagger_factory
        self._fm_check = fm_check
        self._clock = clock
        self._conn = conn
        self._owns_conn = conn is None
        self._in_memory = (
            conn is not None and not conn.execute("PRAGMA database_list").fetchone()["file"]
        )
        self._worker: Worker | None = None
        self._lock = threading.Lock()
        self._claim_changed = threading.Condition(self._lock)
        self._cancel_mask_claim = threading.Event()
        self._admission = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._log: deque[LogLine] = deque(maxlen=LOG_LINES)
        self._state = "starting"
        self._detail = ""
        self._reason = "starting"
        self._values: dict[str, Any] = {}
        self._since: str | None = utc_now()
        self._current: Job | None = None
        self._paused = start_paused
        career_id = current_queue_career(db_path, conn) if generate_now else None
        self._generate_now = GenerateNow(career_id) if career_id is not None else None
        self._done = 0
        self._failed = 0
        self._last_error: str | None = None
        self._gpu_fault = False
        self._rocm: RocmSnapshot | None = None
        self._reload = False
        """The parent asked for a new process (the model folder changed, FEAT-015): leave at
        the next point between jobs. Resume and Generate now do not undo it."""
        self._idle_since: float | None = None
        self._initial_publish = True
        self._reload_hint = False
        """Pictures reached FM27's active pack since the queue last ran out: the Reload Skin
        hint is logged once when it does (Phase 17i)."""
        self._link = link
        self.exit: Exit | None = None
        """In a worker process, why the loop ended; None until it does."""
        self._drawing = False
        """A GPU job is under way. Pause and Quit can end the worker process immediately."""

    def pause(self, exit_now: Callable[[int], Any] | None = None) -> None:
        """Pause between jobs or exit the child immediately if a GPU job is under way."""
        with self._lock:
            self._paused = True
            drawing = self._drawing
            self._cancel_mask_claim.set()
            self._claim_changed.notify_all()
        if drawing and exit_now is not None:
            # The coordinator fences this draw's file writers before requeueing it.
            exit_now(PAUSED_EXIT)
        self.log("Paused.")
        self.wake()

    def resume(self) -> bool:
        """Go on drawing. False, with nothing changed, after a GPU fault."""
        with self._lock:
            if self._gpu_fault:
                return False
            self._paused = False
            self._last_error = None
        self.log("Resumed.")
        self.wake()
        return True

    def generate_now(self, career_id: int | None = None, request_id: int = 0) -> bool:
        """Draw this career's current queue, every group, even while FM27 runs.

        A direct call without a target binds to the active career at the time of the call.
        """
        if career_id is None:
            career_id = current_queue_career(self.db_path, None if self._owns_conn else self._conn)
        with self._lock:
            if self._gpu_fault or career_id is None:
                return False
            self._generate_now = GenerateNow(career_id, request_id)
            self._paused = False
        self.log("Generate now: drawing the whole queue, every group, even if FM27 is running.")
        self.wake()
        return True

    def _finish_generate_now(self, request: GenerateNow) -> None:
        with self._lock:
            if self._generate_now is not request:  # a newer click arrived during this pass
                return
            self._generate_now = None
        if self._link is not None:
            self._link.generate_now_finished(request.request_id)

    def skip(
        self,
        job_id: int,
        exit_now: Callable[[int], Any] | None = None,
        *,
        revision: int | None = None,
        acknowledge: Callable[[bool], None] | None = None,
    ) -> bool:
        """Skip current (Phase 17m, D8): the job being drawn goes back to the queue behind the
        rest (`jobs.skip`), keeping its sheet and seeds. In a worker process, `exit_now`
        (`os._exit`) then ends the process at once, as Quit does, after telling the parent why;
        the parent starts another. In a thread the picture under way cannot be stopped: it is
        dropped when it ends, as its job is no longer running. False, with nothing changed, if
        that job is not being drawn (it finished, or another one is)."""
        with self._admission:
            job = self._skip_current(job_id, revision)
            if acknowledge is not None:
                acknowledge(job is not None)
            if job is not None and exit_now is not None and self._leave("skipped", None, job):
                assert self._link is not None and self.exit is not None
                self._link.exit(self.exit)  # what serve_child would say, had it the chance
                exit_now(SKIPPED_EXIT)
            return job is not None

    def _skip_current(self, job_id: int, revision: int | None) -> Job | None:
        with self._lock:
            job = self._current if self._drawing else None
        if job is None or job.id != job_id or (revision is not None and revision != job.revision):
            return None
        if self._companion is not None:
            status = self._companion.skip(job)
        elif self._in_memory and self._conn is not None:
            status = jobs.skip(self._conn, job_id, revision=job.revision)
        else:
            with closing(db.connect(self.db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)) as conn:
                status = jobs.skip(conn, job_id, revision=job.revision)
        if status is None:
            return None
        if status == "cancelled":
            self.log(f"Skipped {job.name}: no longer selected for automatic portraits.")
        else:
            self.log(f"Skipped {job.name}: drawn again after the rest of the queue.")
        return job

    def wake(self) -> None:
        """Look at the queue now rather than at the next poll."""
        self._wake.set()

    def status(self) -> WorkerStatus:
        with self._lock:
            return WorkerStatus(
                state=self._state,
                detail=self._detail,
                current=self._current,
                paused=self._paused,
                gpu_fault=self._gpu_fault,
                rocm=self._rocm,
                rocm_historical=self._rocm is not None
                and (self._gpu_fault or self._state == "stopped"),
                generate_now=self._generate_now is not None,
                generate_now_career_id=self._generate_now.career_id if self._generate_now else None,
                models_loaded=self._worker is not None and self._worker.models_loaded,
                done=self._done,
                failed=self._failed,
                last_error=self._last_error,
                log=tuple(self._log),
                reason=self._reason,
                values={**self._values, **({"zimage": dict(self._zimage)} if self._zimage else {})},
                resident_model=self._worker.resident_model if self._worker else None,
                since=self._since,
                cpu_stage=self._cpu_stage,
                cpu_pending=self._cpu_pending,
                cpu_pack_due=self._cpu_pack_due,
                cpu_last_error=self._cpu_last_error,
                cpu_active_error=self._cpu_active_error,
            )

    def _record_rocm(self, snapshot: RocmSnapshot) -> None:
        with self._lock:
            self._rocm = snapshot
        # Publish immediately, even if a probe or the next model load kills the child.
        if self._link is not None:
            self._link.status(self.status)
        if "pending" not in (snapshot.flash, snapshot.efficient):
            self.log(redact(rocm_log(snapshot)))

    def log(self, line: str, level: LogLevel = "info") -> None:
        """A line for the Log page and the log file; warnings and errors pass their level."""
        entry = LogLine(stamp(), line, level)
        with self._lock:
            self._log.append(entry)
        logger.log(PYTHON_LEVELS.get(level, logging.INFO), "%s", line)
        if self._link is not None:
            self._link.line(entry)
            self._link.status(self.status)

    def _set(
        self,
        state: str,
        detail: str = "",
        current: Job | None = None,
        *,
        reason: str = "",
        **values: Any,
    ) -> None:
        """A new state, with the English line for the log and the tray (`detail`) and the
        reason code and values the pages word (contracts.WORKER_REASONS)."""
        with self._lock:
            job_now = current.id if current else None
            job_before = self._current.id if self._current else None
            if (state, reason, job_now) != (self._state, self._reason, job_before):
                self._since = utc_now()
            self._state, self._detail, self._current = state, detail, current
            self._reason, self._values = reason, values
            if (
                self._zimage
                and self._zimage["mode"] == "waiting"
                and reason not in ("zimage_insufficient_free_memory", "zimage_recheck_memory")
            ):
                self._zimage = None
        if self._link is not None:
            self._link.status(self.status)

    def request_reload(self) -> None:
        """End this worker process between jobs, never during one, so its parent starts a new
        one with the environment as it is now (FEAT-015). Nothing in a thread of its own."""
        with self._lock:
            self._reload = True
        self.wake()

    def _leave_if_paused(self) -> bool:
        """Release the GPU before waiting for the companion. In a child, end the loop. A
        requested reload ends it too, at the same points between jobs."""
        with self._lock:
            paused = self._paused
            reload = self._reload
        if reload and self._leave("reloaded"):
            return True
        if not paused:
            return False
        if self._worker is not None and self._worker.unload():
            self.log("Paused: the GPU is free.")
        return self._leave("paused")

    def _leave(
        self, reason: ExitReason, message: str | None = None, job: Job | None = None
    ) -> bool:
        """In a worker process, end the loop so the process exits; else do nothing.

        Returns whether the loop ends. The first reason given is the one kept.
        """
        if self._link is None:
            return False
        if self.exit is None:
            self.exit = Exit(reason, message, job)
        self._stop.set()
        self._wake.set()
        return True

    def start(self) -> None:
        self._thread = threading.Thread(target=self._main, name="kitshot-worker", daemon=True)
        self._thread.start()

    def run(self) -> None:
        """The loop in this thread, until stopped: a worker process's main thread."""
        self._main()

    def stop(self, timeout: float | None = None) -> None:
        """Ask the loop to stop after the current job; wait up to `timeout` seconds."""
        with self._claim_changed:
            self._stop.set()
            self._cancel_mask_claim.set()
            self._claim_changed.notify_all()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def stop_now(self, exit_now: Callable[[int], Any]) -> None:
        """Quit, in a worker process: draw nothing more, and while a job is being drawn call
        `exit_now` (`os._exit`), abandoning it. Nothing is lost: pictures and pack files are
        written whole or not at all, the database rolls an open transaction back, and the job,
        left running, goes back to the queue when a worker starts (`_requeue_stale`) and is drawn
        again with the same sheet and seeds. Between jobs the loop ends by itself, finishing a
        publication under way."""
        with self._lock:
            self._stop.set()
            drawing = self._drawing
            self._cancel_mask_claim.set()
            self._claim_changed.notify_all()
        self._wake.set()
        if drawing:
            exit_now(STOPPED_EXIT)

    def _main(self) -> None:
        conn = self._connection()

        def on_started() -> None:
            if self._link is None:
                self.log("Worker started.")
            else:  # one per process: the log file is enough
                logger.info("worker process %d started its loop", os.getpid())

        def on_busy() -> None:
            self._set(
                "waiting",
                "another Kitshot worker is running (kitshot run?)",
                reason="other_worker",
            )
            if not self._leave_if_paused():
                self._wait(FM_POLL_SECONDS)

        def set_companion(cpu: RemoteCompanion | None) -> None:
            self._companion = cpu

        def unload_after_companion() -> None:
            if self._worker is not None:
                self._worker.unload()

        def unload_on_exit() -> None:
            if self._worker is not None and (
                self._worker.models_loaded or self._worker.cutouts.loaded
            ):
                self._worker.unload(faulted=self._gpu_fault)

        try:
            run_worker_session(
                conn,
                self.defaults_path,
                stop=self._stop,
                has_external_companion=self._companion is not None,
                owns_conn=self._owns_conn,
                has_custom_mask_processor=self._mask_processor is not None,
                in_child_process=self._link is not None,
                log=self.log,
                wake=self.wake,
                on_started=on_started,
                on_busy=on_busy,
                on_drained=self._record_cpu if self._link is None else None,
                set_companion=set_companion,
                on_inline_recovery=self._requeue_stale,
                run_loop=lambda owns: self._loop(owns_companion=owns),
                unload_after_companion=unload_after_companion,
                unload_on_exit=unload_on_exit,
            )
        except Exception as exc:  # noqa: BLE001 - never die silently: show it in the UI
            with self._lock:
                self._last_error = str(exc)
            self._set("error", f"worker crashed: {exc}", reason="crashed", error=str(exc))
            self.log("".join(traceback.format_exception_only(exc)).strip(), "error")
            logger.error("worker crashed", exc_info=exc)
            self._leave("crashed", f"worker crashed: {type(exc).__name__}: {exc}")
        finally:
            self._set("stopped", "the worker has stopped", reason="stopped")
            if self._owns_conn:
                conn.close()
                self._conn = None

    def _loop(self, *, owns_companion: bool = False) -> None:
        while not self._stop.is_set():
            try:
                delay = self.step()
            except Exception as exc:
                if owns_companion and isinstance(exc, CompanionDisconnected):
                    raise  # release worker.lock so another session can recover the queue
                message = f"{type(exc).__name__}: {exc}"
                logger.error("worker pass failed", exc_info=exc)
                if is_fatal(exc):  # outside a job, e.g. while publishing frees the card
                    self._fault(message)
                    delay = IDLE_POLL_SECONDS
                else:
                    delay = self._prepare_retry(message)
            if delay is None or delay > 0:
                self._wait(delay)

    def _prepare_retry(self, message: str) -> float:
        if self._worker is not None and not self._offload_tagger(self._worker):
            return IDLE_POLL_SECONDS
        self._set("error", f"{message}; trying again shortly", reason="retrying", error=message)
        self.log(f"Worker error: {message}", "error")
        return FM_POLL_SECONDS

    def _offload_tagger(self, worker: Worker) -> bool:
        try:
            worker.offload_tagger()
        except Exception as exc:  # noqa: BLE001 - offload_tagger propagates fatal GPU faults
            logger.error("tagger offload failed", exc_info=exc)
            self._fault(f"{type(exc).__name__}: {exc}")
            return False
        return True

    def _fault(self, message: str, job: Job | None = None) -> None:
        """A GPU fault: stop drawing for good, let go of the models, say what to do.

        In a worker process the process ends instead and its parent decides what follows;
        the requests (generate now) are left as they were for the next process.
        """
        leaving = self._leave("fault", message, job)
        with self._lock:
            self._gpu_fault = True
            self._last_error = f"{job.name}: {message}" if job else message
            if not leaving:
                self._paused = True
                self._generate_now = None
        if self._worker is not None:
            self._worker.unload(faulted=True)
        self.log(
            f"  GPU fault: {message}" if leaving else f"  GPU fault, drawing stopped: {message}",
            "error",
        )
        if leaving:
            self._set("gpu-fault", CHILD_FAULT_DETAIL, reason="gpu_fault_child", error=message)
        else:
            self._set("gpu-fault", GPU_FAULT_ADVICE, reason="gpu_fault", error=message)

    def _wait(self, seconds: float | None) -> None:
        self._wake.wait(seconds)
        self._wake.clear()

    def _await_admission(self, reply: Future) -> bool:
        def received(_: Future) -> None:
            with self._claim_changed:
                self._claim_changed.notify_all()

        reply.add_done_callback(received)
        with self._claim_changed:
            self._claim_changed.wait_for(
                lambda: reply.done() or self._paused or self._stop.is_set()
            )
            return not self._paused and not self._stop.is_set()

    def _admit_mask(self, career_id: int) -> bool | None:
        assert self._companion is not None
        admitted = self._companion.admit_mask(career_id, wait=self._await_admission)
        if admitted:
            self._set("running", "Removing the portrait background", reason="cutout")
        return admitted

    def _wake_on_release(self, companion: RemoteCompanion) -> None:
        # Register once. Pause, Quit and queue changes use the same wake event and
        # can interrupt the wait without occupying the admission lock or CPU dispatcher.
        released = companion.ticket_released()
        if self._release_wait is not released:
            self._release_wait = released
            released.add_done_callback(lambda _: self.wake())

    def _idle_unload_delay(self, worker: Worker) -> float | None:
        """Start the timer when GPU work stalls and release loaded models when it expires."""
        if not worker.models_loaded and not worker.cutouts.loaded:
            return None
        now = self._clock()
        if self._idle_since is None:
            self._idle_since = now
        remaining = self._idle_since + IDLE_UNLOAD_SECONDS - now
        if remaining > 0:
            return remaining
        if worker.unload():
            self.log("No drawing for five minutes: the GPU is free.")
            self._leave("freed")
        return None

    def _wait_for_cpu(self, worker: Worker, generate_now: bool) -> float | None:
        assert self._companion is not None
        self._wake_on_release(self._companion)
        deadline = self._idle_unload_delay(worker)
        if not generate_now and not worker.settings.schedule.generate_while_fm_running:
            return min(FM_POLL_SECONDS, deadline) if deadline is not None else FM_POLL_SECONDS
        return deadline

    def _connection(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = db.connect(self.db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)
        return self._conn

    def _requeue_stale(self, conn: sqlite3.Connection) -> None:
        career = load_career(conn)
        if career is None:
            return
        worker = self._worker_for(conn)
        if worker is not None and (n := worker.requeue_stale()):
            self.log(f"Put {n} interrupted job(s) back in the queue.")

    def _kits_for(self, paths: Paths) -> KitTable:
        if not self._fixed_kits:
            inputs = kit_inputs(paths.data_dir, paths.fm_install_dir, paths.graphics_dir)
            previous = self._kit_inputs
            if previous is not None and previous.graphics_dir is None:
                # Legacy preloaded tables did not carry the graphics location.
                previous = replace(previous, graphics_dir=inputs.graphics_dir)
            if inputs != previous:
                try:
                    self._kits = load_kits(
                        data_dir=paths.data_dir, install_dir=paths.fm_install_dir
                    )
                except (KitError, tomllib.TOMLDecodeError, OSError) as exc:
                    if self._kits is None:
                        raise KitError(f"Could not load kits: {exc}") from exc
                    self.log(f"Could not reload kits. Keeping the previous kits: {exc}", "warning")
                self._pack_checked = float("-inf")
            self._kit_inputs = inputs
            now = self._clock()
            # Incremental pack scans are throttled across consecutive image jobs.
            if paths.graphics_dir is not None and now - self._pack_checked >= PACK_SCAN_INTERVAL:
                assert self._kits is not None
                self._kits = with_pack_kits(self._kits, paths.graphics_dir, paths.data_dir)
                self._pack_checked = self._clock()
        assert self._kits is not None
        return self._kits

    def _worker_for(self, conn: sqlite3.Connection) -> Worker | None:
        """The worker for the latest career, with fresh settings; models are kept."""
        career = load_career(conn)
        if career is None:
            return None
        settings = load_settings(conn, self.defaults_path)
        if self._worker is None:
            self._worker = Worker(
                conn,
                settings,
                self._kits_for,
                career,
                renderer_factory=self._renderer_factory,
                mask_processor=self._mask_processor,
                tagger_factory=self._tagger_factory,
                fm_check=self._fm_check,
                read_settings=lambda: load_settings(conn, self.defaults_path),
                models_ready=self._models_ready,
                log=self.log,
                execution_mode_for=self._execution_mode_for,
                reduced_retry=self._reduced_retry,
            )
        else:
            if self._worker.career.id != career.id:
                self.log(f"Now working on career {career.display_name} (its save is the newest).")
            self._worker.career = career
            self._worker.settings = settings
        return self._worker

    def step(self) -> float | None:
        """Run at most one job. Return seconds until the next pass, or None to await a wake."""
        with observing(self._record_rocm, self._rocm):
            return self._step()

    def _step(self) -> float | None:
        conn = self._connection()
        companion = self._companion
        if companion is not None:
            ok, delay = self._poll_before_step()
            if not ok:
                return delay
        with self._lock:
            request = self._generate_now
        if companion is not None:
            ok, delay = self._handle_career_switch(conn, companion, request)
            if not ok:
                return delay
        worker = self._worker_for(conn)
        if request is not None and (worker is None or worker.career.id != request.career_id):
            self._finish_generate_now(request)
        if worker is None:
            if self._worker is not None:  # the previous career is no longer active
                self._worker.set_tagger_residency(False)
            self._set("idle", "no career yet: sync a save", reason="no_career")
            self._leave_if_paused()
            return IDLE_POLL_SECONDS
        settings = worker.settings
        with self._lock:
            paused = self._paused
            generate_now = request is not None and request is self._generate_now
            gpu_fault = self._gpu_fault

        if gpu_fault:
            self._publish_pending(worker, flush_masks=True)
            with self._lock:
                error = self._last_error or ""
            self._set("gpu-fault", GPU_FAULT_ADVICE, reason="gpu_fault", error=error)
            return IDLE_POLL_SECONDS
        if paused:
            return self._handle_paused(worker, companion)
        if companion is None and masks.has_work(conn, worker.career.id) and worker.cutouts.ready():
            handled, delay = self._step_inline_cutout(conn, worker, generate_now)
            if handled:
                return delay

        if generate_now:
            f = JobFilter(manual_always=True)
        else:
            f = JobFilter(groups=settings.schedule.auto_groups, manual_always=True)
        ready = (
            worker.runnable(f, limit=PRE_ENCODE_JOBS)
            if companion is None
            else worker.runnable_companion(companion, f, PRE_ENCODE_JOBS)
        )
        if not ready:
            return self._step_empty_queue(conn, worker, companion, f, request, generate_now)
        try:
            missing = worker.missing_models()
        except CacheInspectionError as exc:
            return self._step_models_missing(
                conn, worker, companion, f, generate_now, error=str(exc)
            )
        if missing:
            return self._step_models_missing(conn, worker, companion, f, generate_now)
        if self._waiting_for_fm(
            worker, generate_now, lambda: sum(queued_counts(conn, worker.career.id, f).values())
        ):
            return FM_POLL_SECONDS
        job = ready[0]
        if job.portrait_model(settings.style) == "zimage_turbo" and self._sample_card is not None:
            if not self._select_zimage(worker, request):
                return FM_POLL_SECONDS
        else:
            with self._lock:
                self._zimage = None
            if self._card_blocked(request):
                return FM_POLL_SECONDS
        return self._draw(worker, job, ready[1:], generate_now)

    def _poll_before_step(self) -> tuple[bool, float | None]:
        if self._leave_if_paused():
            return False, IDLE_POLL_SECONDS
        # A fresh companion can still be waiting for a manual encode to finish.
        # An inline service with admitted work retains its normal Pause drain.
        wait = self._await_admission if self._link is not None or self._worker is None else None
        if not self._collect_cpu(wait=wait):
            if self._leave_if_paused() or self._stop.is_set():
                return False, 0.0
            self._set("paused", reason="paused")
            return False, None  # Resume or Stop wakes a paused thread with no admitted work.
        return True, None

    def _handle_career_switch(
        self,
        conn: sqlite3.Connection,
        companion: RemoteCompanion,
        request: GenerateNow | None,
    ) -> tuple[bool, float | None]:
        previous = self._worker
        if (
            previous is None
            or not self._cpu_pending
            or (active := db.active_career_id(conn)) == previous.career.id
        ):
            return True, None
        if request is not None and request.career_id != active:
            self._finish_generate_now(request)
        previous.offload_tagger()
        if previous.models_loaded:
            self._release_for_fm(previous, generate_now=False)
        if self._link is not None or previous.models_loaded:
            return False, self._wait_for_cpu(previous, generate_now=False)
        companion.drain()
        self._collect_cpu()
        return True, None

    def _handle_paused(self, worker: Worker, companion: RemoteCompanion | None) -> float:
        if worker.unload():
            self.log("Paused: the GPU is free.")
        if companion is not None and self._leave("paused"):
            return IDLE_POLL_SECONDS  # the supervisor bounds the CPU drain
        # Drain existing work. Starting a new pack reconciliation here would
        # wait on the same sync writer that Pause just cancelled admission for.
        self._publish_pending(worker, flush_masks=True, reconcile=False)
        if companion is not None:
            companion.drain()
            self._collect_cpu()
        with self._lock:
            error = self._last_error
        if error:
            self._set("paused", error, reason="paused_error", error=error)
        else:
            self._set("paused", "", reason="paused")
        self._leave("paused")
        return IDLE_POLL_SECONDS

    def _step_inline_cutout(
        self, conn: sqlite3.Connection, worker: Worker, generate_now: bool
    ) -> tuple[bool, float | None]:
        worker.set_tagger_residency(False)
        if self._waiting_for_fm(
            worker, generate_now, lambda: masks.queued_count(conn, worker.career.id)
        ):
            return True, FM_POLL_SECONDS
        with self._lock:
            if self._paused or self._stop.is_set():
                return True, 0.0
            self._cancel_mask_claim.clear()
        try:
            task = masks.claim(conn, worker.career.id, cancelled=self._cancel_mask_claim)
        except JobGone:
            return True, 0.0
        if self._cancel_mask_claim.is_set():
            if task is not None:
                masks.release(conn, task)
            return True, 0.0
        if task is not None:
            self._set("running", "Removing the portrait background", reason="cutout")
            worker.process_mask(task)
            self._idle_since = None
            if not masks.has_work(conn, worker.career.id):
                self._publish_pending(worker)
            return True, 0.0
        return False, None

    def _step_empty_queue(
        self,
        conn: sqlite3.Connection,
        worker: Worker,
        companion: RemoteCompanion | None,
        f: JobFilter,
        request: GenerateNow | None,
        generate_now: bool,
    ) -> float | None:
        if not self._offload_tagger(worker):
            return IDLE_POLL_SECONDS
        if companion is not None:
            if self._cpu_pending and queued_counts(conn, worker.career.id, f):
                # Only ticketed people matched. Subscribe using the poll before selection
                # so a release during the queue read wakes us for a fresh selection.
                if worker.models_loaded:
                    self._release_for_fm(worker, generate_now)
                return self._wait_for_cpu(worker, generate_now)
            if masks.has_work(conn, worker.career.id) and worker.cutouts.ready():
                if self._waiting_for_fm(
                    worker, generate_now, lambda: masks.queued_count(conn, worker.career.id)
                ):
                    return FM_POLL_SECONDS
                if self._admit_mask(worker.career.id) is not False:
                    return 0.0
            had_pending = self._cpu_pending
            if not self._publish_pending(worker):
                return 0.0
            if self._cpu_pending:
                if worker.models_loaded:
                    self._release_for_fm(worker, generate_now)
                return self._wait_for_cpu(worker, generate_now)
            if had_pending:
                # A commit between our empty queue read and the last poll may have
                # replanned a transfer. Keep Generate Now until a fresh selection.
                return 0.0
        if request is not None:
            self._finish_generate_now(request)
        if companion is None:
            self._publish_pending(worker)
        if self._reload_hint:
            self._reload_hint = False
            self.log(f"Queue done. {RELOAD_HINT}")
        if worker.models_loaded or worker.cutouts.loaded:
            # A newer click can arrive during selection, publication, or the FM process probe.
            # Restart selection so its career is rechecked before drawing or expiring it.
            if self._idle_request_pending(conn):
                return 0.0
            running = self._fm_status(worker, generate_now=False)
            if self._idle_request_pending(conn):
                return 0.0
            if running is not False:
                self._free_for_fm(worker)
        deadline = self._idle_unload_delay(worker)
        self._idle(worker)
        return min(IDLE_POLL_SECONDS, deadline) if deadline is not None else IDLE_POLL_SECONDS

    def _step_models_missing(
        self,
        conn: sqlite3.Connection,
        worker: Worker,
        companion: RemoteCompanion | None,
        f: JobFilter,
        generate_now: bool,
        *,
        error: str | None = None,
    ) -> float:
        # The model chosen before may still be loaded: free the GPU while we wait.
        if worker.unload():
            self.log("A configured model is unavailable. The GPU is free.")
            self._leave("freed")
        if (
            companion is not None
            and masks.has_work(conn, worker.career.id)
            and worker.cutouts.ready()
        ):
            if self._waiting_for_fm(
                worker, generate_now, lambda: masks.queued_count(conn, worker.career.id)
            ):
                return FM_POLL_SECONDS
            if self._admit_mask(worker.career.id) is not False:
                return 0.0
        pending_before_publish = self._cpu_pending
        if not self._publish_pending(worker):
            return 0.0
        count = sum(queued_counts(conn, worker.career.id, f).values())
        if error is not None:
            self._set("error", error, reason="model_cache_error", error=error)
        else:
            self._set(
                "setup",
                MODELS_MISSING.format(n=count),
                reason="models_missing",
                count=count,
            )
        if self._cpu_pending < pending_before_publish:
            return 0.0  # a ticket freed between mask admission and the publication poll
        if companion is not None and self._cpu_pending:
            self._wake_on_release(companion)
        return FM_POLL_SECONDS

    def _drawing_card(self) -> Hardware:
        assert self._sample_card is not None
        if self._sample_card is not hardware.detect:
            return self._sample_card()
        # Torch is used only here, on the drawing thread, with the production factory.
        from kitshot.render.gpu import prepare_environment

        prepare_environment()
        try:
            import torch
        except (ImportError, OSError):
            return hardware.detect()

        if getattr(torch.version, "hip", None):
            assert self._card_check is not None
            return self._card_check()
        if not torch.cuda.is_available():
            return hardware.detect()
        device = torch.cuda.current_device()
        card = hardware.detect(device=device)
        if card.reason and is_fatal(RuntimeError(card.reason)):
            raise RuntimeError(card.reason)
        if card.has_gpu:
            try:
                free, total = torch.cuda.mem_get_info(device)
                # Reserved memory belongs to this allocator, including resident weights.
                # Compare the cold budget to the capacity available to this process.
                free = (
                    min(total, free + torch.cuda.memory_reserved(device))
                    if 0 <= free <= total
                    else None
                )
            except (RuntimeError, AttributeError) as exc:
                if is_fatal(exc):
                    raise
                free = None
            card = replace(card, free_bytes=free)
        return card

    def _select_zimage(self, worker: Worker, request: GenerateNow | None) -> bool:
        if worker.resident_model not in (None, "zimage_turbo"):
            worker.unload(propagate_fatal=True)
        for _ in range(2):
            card = self._drawing_card()
            if self._card_blocked(request, card):
                return False
            if not card.has_gpu and self._zimage_card is not None:
                card = replace(self._zimage_card, free_bytes=None)
            recommendation = hardware.recommend_zimage(card, allow_8gb=True)
            self._zimage_card = card if recommendation.eligible else None
            if recommendation.mode != "waiting" or not worker.models_loaded:
                break
            # Release a resident model once before waiting if its allocation was not
            # visible in the sample. Never hold a claim while waiting for memory.
            worker.unload(propagate_fatal=True)
        if recommendation.mode == "waiting":
            self._flush_on_wait(worker)
        with self._lock:
            self._zimage = {
                "tier": card.memory_gb,
                "device": card.device,
                "mode": recommendation.mode or "normal",
                "reason": recommendation.reason,
                "eligible": recommendation.eligible,
            }
        if recommendation.mode == "waiting":
            detail = (
                "Z-Image needs at least 5.5 GiB of available VRAM. Free GPU memory to continue."
            )
            if recommendation.reason == "zimage_recheck_memory":
                detail = "Z-Image memory could not be checked. Waiting to recheck the GPU."
            self._set("waiting", detail, reason=recommendation.reason)
            return False
        return True

    def _execution_mode_for(self, settings: Settings, job: Job) -> Literal["normal", "reduced"]:
        if (
            job.portrait_model(settings.style) == "zimage_turbo"
            and self._zimage is not None
            and self._zimage["mode"] == "reduced"
        ):
            return "reduced"
        return "normal"

    def _reduced_retry(self, job: Job) -> bool:
        with self._lock:
            if (
                self._zimage is None
                or not self._zimage["eligible"]
                or self._paused
                or self._stop.is_set()
            ):
                return False
            self._zimage.update({"mode": "reduced", "reason": "zimage_oom_retry"})
        if self._link is not None:
            self._link.status(self.status)
        return True

    def _card_blocked(self, request: GenerateNow | None, card: Hardware | None = None) -> bool:
        if card is None:
            card = self._card_check() if self._card_check is not None else None
        if card is None or not card.blocked:
            return False
        with self._lock:
            self._zimage = None
        self._zimage_card = None
        if request is not None:
            self._finish_generate_now(request)
        self._set(
            "setup",
            card.describe(),
            reason="card_blocked",
            problem=card.problem,
            **card.problem_values,
        )
        return True

    def _draw(
        self, worker: Worker, job: Job, upcoming: list[Job], generate_now: bool
    ) -> float | None:
        conn, companion = worker.conn, self._companion
        # Let a successful Skip finish before admitting the next draw. While the claim
        # is pending there is no current draw to skip, so controls need this lock free.
        with self._admission, self._lock:
            if self._paused or self._stop.is_set():
                return 0.0
        if companion is not None and not self._cpu_pending:
            # Reserve one of the two tickets for this draw. An older career's pack
            # retry and a standalone mask share the other ticket.
            publishing = False
            if self._clock() >= self._next_pack_retry:
                publishing = companion.retry_publish(wait=self._await_admission)
                if publishing is None:
                    return 0.0
                self._next_pack_retry = self._clock() + FM_POLL_SECONDS
            if (
                not publishing
                and masks.has_work(conn, worker.career.id)
                and self._admit_mask(worker.career.id) is None
            ):
                return 0.0
        # Resolve once for this draw and its lookahead, before taking a durable claim.
        try:
            worker.refresh_kits()
        except KitError as exc:
            return self._prepare_retry(str(exc))
        try:
            inputs = SheetInputs.for_job(job, worker.settings)
            if companion is None:
                claimed = claim_and_prepare(conn, worker.career, job, inputs, active_only=True)
            else:
                claimed = companion.try_claim(
                    worker.career, job, inputs, wait=self._await_admission
                )
        except JobGone:
            return 0.0
        except Exception as exc:
            if _retryable_claim_error(exc):
                raise
            return self._job_error(worker, job, exc)
        if claimed is None:
            assert companion is not None
            if not self._offload_tagger(worker):
                return IDLE_POLL_SECONDS
            return self._wait_for_cpu(worker, generate_now)
        with self._lock:
            admitted = not self._paused and not self._stop.is_set()
            self._drawing = admitted
        if not admitted:
            if companion is not None:
                companion.cancel_claim(job)
            else:
                jobs.release(
                    conn, claimed.id, "interrupted before rendering", revision=claimed.revision
                )
            return 0.0
        self._idle_since = None
        self._set(
            "running",
            f"{job.name}: {job.kind} {job.group.upper()}",
            claimed,
            reason="drawing",
            name=job.name,
            kind=job.kind,
            group=job.group.upper(),
        )
        self.log(f"{job.name} ({job.unique_id}), {job.kind} {job.group.upper()}")
        try:
            try:
                if companion is None:
                    outcome = worker.run_claimed_inline(claimed, upcoming, offload_when_idle=False)
                else:
                    worker.handoff(
                        claimed, upcoming, companion, fence_on_exit=self._link is not None
                    )
                    outcome = None
            finally:
                with self._lock:
                    self._drawing = False
                    self._current = None
        except JobGone:
            return 0.0  # cancelled or changed meanwhile (a settings change); look again
        except CompanionDisconnected:
            raise
        except Exception as exc:  # noqa: BLE001 - model load, out of memory: pause and report
            return self._job_error(worker, claimed, exc)
        if outcome is not None:
            self._record_outcome(outcome)
            self._publish_pending(worker)
        if (
            not upcoming
            and not (outcome and outcome.mask_queued)
            and not self._offload_tagger(worker)
        ):
            return IDLE_POLL_SECONDS
        self._set("running", "next job", reason="next_job")
        return 0.0

    def _job_error(self, worker: Worker, job: Job, exc: Exception) -> float:
        if isinstance(exc, PostCommitError):
            self._record_outcome(exc.outcome)
            message, failed_job = str(exc), None
        else:
            message, failed_job = f"{type(exc).__name__}: {exc}", job
        logger.error("worker error for %s (%s)", job.name, job.unique_id, exc_info=exc)
        if is_fatal(exc):
            self._fault(message, failed_job)
        else:
            detail = f"{job.name}: {message}"
            with self._lock:
                self._paused = True
                self._last_error = detail
            worker.unload()
            self.log(f"  error, worker paused: {message}", "error")
            self._set("error", detail, reason="job_error", name=job.name, error=message)
            self._leave("error", detail, failed_job)
        if failed_job is None:
            self._publish_pending(worker, flush_masks=True)
        return IDLE_POLL_SECONDS

    def _record_outcome(self, outcome: JobOutcome, *, indented: bool = True) -> None:
        with self._lock:
            if outcome.status == "done":
                self._done += 1
            else:
                self._failed += 1
        text, level = outcome_log(outcome, indented=indented)
        self.log(text, level)

    def _collect_cpu(self, *, wait: Callable[[Future], bool] | None = None) -> bool:
        assert self._companion is not None
        event = self._companion.poll(wait=wait)
        if event is None:
            return False
        self._record_cpu(event)
        return True

    def _record_cpu(self, event: dict) -> None:
        with self._lock:
            self._cpu_stage = event["stage"]
            self._cpu_pending = event["pending"]
            self._cpu_pack_due = event.get("pack_due", False)
            if event["error"]:
                self._cpu_last_error = event["error"]
            self._cpu_active_error = event.get("active_error")
        for data in event["outcomes"]:
            self._record_outcome(decode_outcome(data), indented=False)
        for report in event["published"]:
            self._record_publish(decode_report(report))
        for failure in event["errors"]:
            message = f"Job {failure['job_id']}: {failure['error']}"
            with self._lock:
                self._paused = True
                self._last_error = message
            self.log(message, "error")
            self._leave("error", message)

    def _idle_request_pending(self, conn: sqlite3.Connection) -> bool:
        with self._lock:
            request = self._generate_now
        if request is None:
            return False
        if request.career_id == db.active_career_id(conn):
            return True
        self._finish_generate_now(request)
        with self._lock:
            return self._generate_now is not None  # completion can race another click

    def _fm_status(self, worker: Worker, generate_now: bool) -> bool | None:
        if generate_now or worker.settings.schedule.generate_while_fm_running:
            return False
        return self._fm_check()

    def _free_for_fm(self, worker: Worker) -> None:
        cutout_loaded = worker.cutouts.loaded
        if worker.unload() or cutout_loaded:
            self.log("FM27 is running: the GPU is free.")
            self._leave("freed")

    def _release_for_fm(self, worker: Worker, generate_now: bool) -> bool | None:
        running = self._fm_status(worker, generate_now)
        if running is not False:
            self._free_for_fm(worker)
        return running

    def _waiting_for_fm(
        self, worker: Worker, generate_now: bool, queued: Callable[[], int]
    ) -> bool:
        """Generation and mask inference follow the same GPU-use policy."""
        running = self._release_for_fm(worker, generate_now)
        if running is False:
            return False
        self._flush_on_wait(worker)
        why = (
            "FM27 is running"
            if running
            else "cannot tell whether FM27 is running (tasklist.exe failed)"
        )
        count = queued()
        self._set(
            "waiting",
            f"{why}; {count} job(s) wait. Generate now overrides.",
            reason="fm_running" if running else "fm_unknown",
            count=count,
        )
        return True

    def _flush_on_wait(self, worker: Worker) -> None:
        checked = self._publish_pending(worker, flush_masks=True)
        if checked and self._companion is not None and self._cpu_pending:
            if self._link is None:
                self._companion.drain()
                self._collect_cpu()
            else:
                self._wake_on_release(self._companion)

    def _idle(self, worker: Worker) -> None:
        """Why nothing is drawn: the queue is empty, or what is held back."""
        held = queued_counts(worker.conn, worker.career.id, JobFilter())
        if not held:
            self._set("idle", "the queue is empty", reason="queue_empty")
            return
        groups = ", ".join(g.upper() for g in sorted(held))
        count = sum(held.values())
        self._set(
            "idle",
            f"{count} job(s) in group {groups} are not drawn automatically"
            " (Settings, Worker); Generate now draws them",
            reason="held",
            count=count,
            groups=groups,
        )

    def _publish_pending(
        self, worker: Worker, *, flush_masks: bool = False, reconcile: bool = True
    ) -> bool:
        """Return False when a control interrupts admission to the companion."""
        initial = self._initial_publish and reconcile
        if self._companion is not None:
            scheduled = self._companion.retry_publish(
                worker.career.id if initial else None,
                flush_masks=flush_masks,
                wait=self._await_admission,
            )
            if scheduled is None:
                return False
            if initial:
                self._initial_publish = False
            self._collect_cpu()
            return True
        generation = publication.worker_generation(worker.conn, worker.career.id)
        pack_due = publication.worker_due(worker.conn)
        with self._lock:
            self._cpu_pack_due = pack_due
        if (generation is None and not initial) or worker.settings.paths.fm_user_dir is None:
            return True  # without FM27's folder the pictures wait; the next sync publishes them
        try:
            report = worker.publish()
        except PublishError as exc:
            self.log(f"Publishing failed: {exc}", "error")
            with self._lock:
                self._last_error = f"publishing failed: {exc}"
            return True
        self._initial_publish = False
        pack_due = publication.worker_due(worker.conn)
        with self._lock:
            self._cpu_pack_due = pack_due
        self._record_publish(report)
        return True

    def _record_publish(self, report: PublishReport) -> None:
        if not report.written:
            return
        if report.active:  # the Reload Skin hint once, when the queue runs out (Phase 17i)
            self._reload_hint = True
            self.log(f"Published {report.written} picture(s).")
        else:
            self.log(
                f"Published {report.written} picture(s); not shown in FM27: another career's"
                " save is newer."
            )
