"""The surviving owner of worker claims, RGB files, image commits and FM publication.

The RPC dispatcher calls the public methods serially. Two I/O threads own the file
tasks, one finalizer consumes master results and one CPU thread masks and publishes.
Each SQLite owner uses its own connection, including its settings reads.
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.settings_values import Settings
from kitshot.persistence import db, jobs, masks, publication
from kitshot.persistence.image_store import begin_encode_session
from kitshot.persistence.settings import load_paths, load_settings
from kitshot.pipeline import draw_files
from kitshot.pipeline.draw_files import CandidateFiles, MasterRecord, SheetInputs
from kitshot.pipeline.masking import Masker, MaskProcessor
from kitshot.pipeline.publish import FolderNotSetError, publish_pack
from kitshot.runtime.contracts import LogFn, LogLevel, no_log
from kitshot.runtime.pixel_slots import PixelSlots, write_slot
from kitshot.runtime.policy import BUSY_TIMEOUT_MS, FM_POLL_SECONDS, IDLE_UNLOAD_SECONDS

__all__ = ["Companion", "claim_key", "cpu_environment", "write_slot"]

type _Operation = tuple[int, str] | tuple[int, str, int, str]


def claim_key(job: Job) -> str:
    return f"{job.id}:{job.revision}"


def _cpu_budget() -> int:
    if hasattr(os, "sched_getaffinity"):
        usable = len(os.sched_getaffinity(0))
    else:
        usable = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        if os.name == "nt":
            # Python 3.12 has no affinity-aware os.process_cpu_count on Windows.
            # The current-process pseudo-handle works in either pointer width.
            import ctypes

            mask, system = ctypes.c_size_t(), ctypes.c_size_t()
            if (
                ctypes.windll.kernel32.GetProcessAffinityMask(
                    ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)
                )
                and mask.value
            ):
                usable = mask.value.bit_count()
    return max(1, min(4, usable // 2))


def cpu_environment() -> dict[str, str]:
    return dict.fromkeys(
        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), str(_cpu_budget())
    )


def _cpu_factory() -> Callable[[str], Masker]:
    configured = False

    def create(model: str) -> Masker:
        nonlocal configured
        from kitshot.render.cutout import create_masker
        from kitshot.render.gpu import prepare_environment

        prepare_environment()
        import torch

        if not configured:
            torch.set_num_threads(_cpu_budget())
            torch.set_num_interop_threads(1)
            configured = True
        return create_masker(model, cpu_only=True)

    return create


def _settle_all(actions: Iterable[Callable[[], object]]) -> None:
    first: BaseException | None = None
    for action in actions:
        try:
            action()
        except BaseException as exc:  # noqa: BLE001 - settle every sibling, then re-raise
            if first is None:
                first = exc
            elif exc is not first:
                first.add_note(f"Additional companion cleanup failed: {exc!r}")
    if first is not None:
        raise first


@dataclass
class _Draw:
    career: Career
    job: Job
    defer_publish: bool
    candidates: list[Future[CandidateFiles]] = field(default_factory=list)
    allocation: Future[str | None] | None = None
    interrupted: threading.Event = field(default_factory=threading.Event)

    def settle(self) -> None:
        futures, self.candidates = self.candidates, []
        _settle_all(future.result for future in futures)


class Companion:
    def __init__(
        self,
        db_path: Path,
        defaults_path: Path | None = None,
        *,
        log: LogFn = no_log,
        mask_processor: MaskProcessor | None = None,
    ) -> None:
        self.defaults_path = defaults_path
        self.log = log
        self.masker = mask_processor or MaskProcessor(_cpu_factory())
        paths = load_paths(defaults_path)
        db.check_database_path(db_path, paths.fm_user_dir)
        self.data_dir = paths.data_dir
        self._encode_session = begin_encode_session(self.data_dir, paths.fm_user_dir)
        self._interrupted_draw = False
        self._slots = PixelSlots(self.data_dir, paths.fm_user_dir)
        self._allocator = ThreadPoolExecutor(1, thread_name_prefix="rgb-slot")
        self._files = ThreadPoolExecutor(2, thread_name_prefix="portrait-files")
        self._final = ThreadPoolExecutor(1, thread_name_prefix="image-commit")
        self._post = ThreadPoolExecutor(1, thread_name_prefix="cutout-publish")
        self._posts: deque[Future[None]] = deque()

        def connect() -> sqlite3.Connection:
            return db.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)

        self.conn = connect()
        # The status timer reads committed changes even while the dispatcher waits for a writer.
        self._status_db = connect()
        self._final_db = self._final.submit(connect).result()
        self._post_db = self._post.submit(connect).result()
        self._draws: dict[str, _Draw] = {}
        self._finalizing: Future[None] | None = None
        self._lock = threading.Lock()
        self._mask_unload_at: float | None = None
        self._state_revision = 0
        self._previous_state: dict[str, Any] | None = None
        self._tickets: dict[str, tuple[int, int | None]] = {}
        self._reserved_masks: dict[str, tuple[int, masks.Task]] = {}
        self._released = 0
        self._completed = 0
        self._next_release: Future[None] = Future()
        self._cpu_stage: str | None = None
        self._committing = False
        self._pack_due = publication.worker_due(self.conn)
        self._outcomes: list[dict[str, Any]] = []
        self._errors: list[dict[str, Any]] = []
        self._reports: list[dict[str, Any]] = []
        self._done = self._failed = 0
        self._converted = 0
        self._last_error: str | None = None
        self._active_errors: dict[_Operation, str] = {}
        self._reconcile_cutout_errors(self.conn)
        self._retry_at: dict[int, float] = {}
        self._standalone_mask_packs: set[int] = set()

    def _settings(self, conn: sqlite3.Connection) -> Settings:
        return load_settings(conn, self.defaults_path)

    def _has_capacity(self, career_id: int, uid: int | None = None) -> bool:
        # The dispatcher is the only ticket producer. CPU threads only release.
        with self._lock:
            return (
                not self._errors
                and len(self._tickets) < 2
                and (uid is None or (career_id, uid) not in self._tickets.values())
            )

    def _ticketed_people(self, career_id: int) -> tuple[int, ...]:
        with self._lock:
            return tuple(
                uid for c, uid in self._tickets.values() if c == career_id and uid is not None
            )

    def runnable(self, career_id: int, selection: JobFilter, limit: int) -> list[Job]:
        return jobs.queued_jobs(
            self.conn,
            career_id,
            selection,
            limit=limit,
            exclude_people=self._ticketed_people(career_id),
        )

    def try_claim(
        self,
        career: Career,
        selected: Job,
        inputs: SheetInputs | None = None,
        *,
        active_only: bool = True,
        defer_publish: bool = False,
        cancelled: threading.Event | None = None,
    ) -> Job | None:
        if not self._has_capacity(career.id, selected.unique_id):
            return None
        if inputs is None:
            inputs = SheetInputs.for_job(selected, self._settings(self.conn))
        job = draw_files.claim_and_prepare(
            self.conn, career, selected, inputs, active_only=active_only, cancelled=cancelled
        )
        claim = claim_key(job)
        self._draws[claim] = _Draw(career, job, defer_publish)
        with self._lock:
            self._tickets[claim] = (career.id, job.unique_id)
        return job

    def require_running(self, job: Job) -> None:
        if claim_key(job) not in self._draws:
            raise jobs.JobGone(f"Job {job.id} was handed off or interrupted")
        jobs.require_running(self.conn, job.id, revision=job.revision)

    def skip(self, job: Job) -> str | None:
        draw = self._draws.get(claim_key(job))
        if draw is None:
            return None
        # The supervisor reaps the writer before fence() discards its RGB slot.
        status = jobs.skip(self.conn, job.id, revision=job.revision)
        if status is not None:
            draw.interrupted.set()
            self._slots.wake_waiters()
        return status

    def master_ready(self) -> Future[None]:
        if self._finalizing is not None:
            return self._finalizing
        ready: Future[None] = Future()
        ready.set_result(None)
        return ready

    def request_slot(
        self, claim: str, kind: str, width: int, height: int, *, wait_for_capacity: bool = True
    ) -> Future[str | None]:
        draw = self._draws[claim]
        self.require_running(draw.job)
        if draw.allocation is not None and not draw.allocation.done():
            raise ValueError("Another RGB slot is already requested")
        previous = self._finalizing if kind == "master" else None

        def allocate() -> str | None:
            # Keep the dispatcher free to process Skip even while an encoder is blocked.
            if previous is not None:
                if not wait_for_capacity and not previous.done():
                    return None
                previous.result()
            try:
                return self._slots.acquire(
                    claim,
                    kind,
                    width,
                    height,
                    draw.interrupted,
                    wait_for_capacity=wait_for_capacity,
                )
            except InterruptedError as exc:
                if draw.interrupted.is_set():
                    raise jobs.JobGone(str(exc)) from exc
                raise

        draw.allocation = self._allocator.submit(allocate)
        return draw.allocation

    def slot(self, claim: str, kind: str, width: int, height: int) -> str:
        name = self.request_slot(claim, kind, width, height).result()
        assert name is not None  # blocking allocation
        return name

    def candidate(self, claim: str, slot: str, path: str, aspect: str) -> Future[CandidateFiles]:
        draw = self._draws[claim]
        self.require_running(draw.job)
        target = PurePosixPath(path)
        person = PurePosixPath("masters", draw.career.key, str(draw.job.unique_id))
        if (
            target.parent.parent != person
            or not re.fullmatch(r"v[0-9]{3,}-candidates", target.parent.name)
            or not re.fullmatch(r"a[0-9]+c[0-9]+-[0-9]+\.webp", target.name)
        ):
            raise ValueError("Candidate path does not belong to this draw")
        self._slots.submit(claim, slot, "candidate")

        def save() -> CandidateFiles:
            try:
                with self._slots.read(slot) as pixels:
                    return draw_files.save_candidate(self.data_dir, path, pixels, aspect)
            finally:
                self._slots.release(slot)

        future = self._files.submit(save)
        draw.candidates.append(future)
        return future

    def master(self, claim: str, slot: str | None, record: MasterRecord) -> None:
        draw = self._draws[claim]
        if draw.job != record.job or (draw.career.id, draw.career.key) != (
            record.career_id,
            record.career_key,
        ):
            raise ValueError("Master metadata does not match its claim")
        draw.settle()
        self.require_running(record.job)
        self._wait_final()  # unknown-age failures have no RGB slot
        if slot is not None:
            self._slots.submit(claim, slot, "master")

        def encode() -> None:
            if slot is None:
                draw_files.save_master(self.data_dir, record, None)
            else:
                try:
                    with self._slots.read(slot) as pixels:
                        draw_files.save_master(self.data_dir, record, pixels)
                finally:
                    self._slots.release(slot)

        saved = self._files.submit(encode)
        with self._lock:
            self._committing = True
        self._finalizing = self._final.submit(
            self._finalize, claim, record, saved, draw.defer_publish
        )
        del self._draws[claim]

    def _wait_final(self) -> None:
        if self._finalizing is not None:
            self._finalizing.result()
            self._finalizing = None

    def _finalize(
        self, claim: str, record: MasterRecord, saved: Future[None], defer_publish: bool
    ) -> None:
        conn = self._final_db
        try:
            saved.result()
            outcome = draw_files.finalize_master(
                conn,
                self.data_dir,
                record,
                lambda: self._settings(conn),
                mask_ready=self.masker.ready,
            )
        except jobs.JobGone:
            self._release_ticket(claim)
        except Exception as exc:  # noqa: BLE001 - release the job and report any encoder or commit failure
            error = f"{type(exc).__name__}: {exc}"
            try:
                # Tell admission about the failure before releasing the row. Otherwise
                # a scheduler between polls could claim the just-failed draw again.
                with self._lock:
                    self._errors.append({"claim": claim, "job_id": record.job.id, "error": error})
                    self._last_error = error
                jobs.release(conn, record.job.id, error[:500], revision=record.job.revision)
            finally:
                self._release_ticket(claim)
        else:
            with self._lock:
                self._outcomes.append(asdict(outcome))
                if outcome.status == "done":
                    self._done += 1
                    if record.publish:
                        self._pack_due = True
                else:
                    self._failed += 1
            if outcome.status == "done" and (
                outcome.mask_queued or (record.publish and not defer_publish)
            ):
                source = None
                if outcome.mask_queued:
                    assert record.master_path is not None
                    source = (outcome.image_id, record.master_path)
                self._submit_post(
                    partial(
                        self._postprocess,
                        claim,
                        record.career_id,
                        source=source,
                        publish=record.publish,
                        defer_publish=defer_publish,
                    )
                )
            else:
                self._release_ticket(claim, completed=outcome.status == "done")
            if outcome.status == "done":
                self._reconcile_cutout_errors(conn)
        finally:
            with self._lock:
                self._committing = False

    def _release_ticket(self, ticket: str, *, completed: bool = False) -> None:
        with self._lock:
            self._tickets.pop(ticket)
            self._released += 1
            if completed:
                self._completed += 1
            released, self._next_release = self._next_release, Future()
        released.set_result(None)

    def ticket_released(self, since: int) -> Future[None]:
        """Notify the scheduler when a ticket frees, including releases since its poll."""
        with self._lock:
            if since == self._released:
                return self._next_release
        ready: Future[None] = Future()
        ready.set_result(None)
        return ready

    def abort(self, claim: str, error: str = "interrupted", *, abandon: bool = False) -> None:
        draw = self._draws.pop(claim, None)
        if draw is None:
            return
        draw.interrupted.set()
        self._slots.wake_waiters()
        try:
            try:
                draw.settle()
            except Exception as exc:  # noqa: BLE001 - an interrupted GPU may never collect this result
                self._log_error(f"Interrupted candidate for {draw.job.name}: {exc}")
            if draw.allocation is not None:
                try:
                    draw.allocation.result()
                except (jobs.JobGone, ValueError, OSError):
                    pass  # also delivered to the waiter, if its process survived
            self._slots.discard_unsubmitted(claim)
            if not abandon:
                jobs.release(self.conn, draw.job.id, error[:500], revision=draw.job.revision)
        finally:
            self._release_ticket(claim)

    def _set_stage(self, stage: str | None) -> None:
        with self._lock:
            self._cpu_stage = stage

    def _log_error(
        self, message: str, level: LogLevel = "error", *, operation: _Operation | None = None
    ) -> None:
        with self._lock:
            self._last_error = message
            if operation is not None:
                self._active_errors[operation] = message
                if operation[1] == "publish":
                    self._pack_due = True
        self.log(message, level)

    def _mask_log(self, operation: _Operation, message: str, level: LogLevel = "info") -> None:
        if level in ("warning", "error"):
            self._log_error(message, level, operation=operation)
        else:
            self.log(message, level)

    def _submit_post(self, action: Callable[[], None]) -> None:
        # Both the dispatcher and finalizer submit to the same serial lane. Collect
        # completed results continuously so the lane holds only its bounded tickets.
        finished = []
        with self._lock:
            while self._posts and self._posts[0].done():
                finished.append(self._posts.popleft())
            self._posts.append(self._post.submit(action))
        _settle_all(future.result for future in finished)

    def _join_post(self) -> None:
        with self._lock:
            remaining, self._posts = self._posts, deque()
        _settle_all(future.result for future in remaining)

    def _postprocess(
        self,
        ticket: str,
        career_id: int,
        *,
        task: masks.Task | None = None,
        source: tuple[int, str] | None = None,
        publish: bool = True,
        defer_publish: bool = False,
    ) -> None:
        conn = self._post_db
        operation: _Operation = (career_id, "publish")
        completed = False
        try:
            mask_finished = source is None and task is None
            if source is not None:
                operation = (career_id, "cutout", *source)
                task = masks.claim(conn, career_id, image_id=source[0])
            if task is not None:
                operation = (career_id, "cutout", task.image_id, task.master)
                self._set_stage("cutout")
                try:
                    mask_finished = self.masker.process(
                        conn,
                        career_id,
                        self.data_dir,
                        task,
                        lambda: self._settings(conn).picture.background == "cutout",
                        partial(self._mask_log, operation),
                        publish=publish,
                        publisher="worker",
                    )
                except Exception as exc:  # noqa: BLE001 - leave the checked studio portrait publishable
                    masks.fail(conn, task, str(exc))
                    self._log_error(
                        f"Portrait mask failed for {task.master}: {exc}",
                        "warning",
                        operation=operation,
                    )
                else:
                    if mask_finished:
                        with self._lock:
                            if source is None:
                                self._converted += 1
                            self._active_errors.pop(operation, None)
                finally:
                    if self.masker.loaded:
                        with self._lock:
                            self._mask_unload_at = time.monotonic() + IDLE_UNLOAD_SECONDS
            if publish and not defer_publish:
                operation = (career_id, "publish")
                if not self._publish(career_id):
                    return
            completed = mask_finished
        except Exception as exc:  # noqa: BLE001 - surface CPU errors without restarting CUDA
            self._log_error(
                f"Postprocessing failed: {type(exc).__name__}: {exc}", operation=operation
            )
        finally:
            try:
                with self._lock:
                    self._cpu_stage = None
                    # A failed, deferred or superseded publication can leave a generation due
                    # even after the last CPU ticket disappears.
                    self._reconcile_publication(conn)
            finally:
                self._release_ticket(ticket, completed=completed)

    def unload_idle_masker(self) -> None:
        """Called by the CPU status timer, including while the GPU is busy or restarting."""
        with self._lock:
            if self._mask_unload_at is None or time.monotonic() < self._mask_unload_at:
                return
            self._mask_unload_at = None
        self._post.submit(self._unload_masker)

    def _unload_masker(self) -> None:
        # Another cutout ahead of this call on the serial lane can renew the deadline.
        with self._lock:
            if self._mask_unload_at is not None:
                return
        self.masker.unload()

    def _publish(self, career_id: int) -> bool:
        """Return whether the requested generation was published or already covered."""
        with self._lock:
            if time.monotonic() < self._retry_at.get(career_id, 0):
                return False
        conn = self._post_db
        if publication.worker_generation(conn, career_id) is None:
            return True

        def configured() -> Settings:
            current = self._settings(conn)
            folder = current.paths.fm_user_dir
            if folder is None or not folder.is_dir():
                raise FolderNotSetError()
            return current

        try:
            settings = configured()
        except FolderNotSetError:
            return False
        self._set_stage("publish")
        key = conn.execute("SELECT key FROM careers WHERE id=?", (career_id,)).fetchone()
        if not key:
            return False
        try:
            report = publish_pack(conn, settings, career_id, key[0], read_settings=configured)
        except Exception as exc:  # noqa: BLE001 - retry publication independently of drawing
            with self._lock:
                self._retry_at[career_id] = time.monotonic() + FM_POLL_SECONDS
            self._log_error(f"Publishing failed: {exc}", operation=(career_id, "publish"))
            return False
        with self._lock:
            self._retry_at.pop(career_id, None)
            self._active_errors.pop((career_id, "publish"), None)
            self._reports.append({**asdict(report), "folder": str(report.folder)})
        return True

    def admit_mask(
        self, career_id: int, *, ticket: str | None = None, cancelled: threading.Event | None = None
    ) -> bool | None:
        if not self._has_capacity(career_id) or not self.masker.ready():
            return False
        # A master finalizer can just have enqueued its own portrait's mask. Its
        # existing ticket owns that handoff, even before the serial CPU thread starts.
        try:
            task = masks.claim(
                self.conn,
                career_id,
                exclude_people=self._ticketed_people(career_id),
                cancelled=cancelled,
            )
        except jobs.JobGone:
            return None
        if task is None:
            return False
        key = ticket or uuid4().hex
        self._reserved_masks[key] = (career_id, task)
        with self._lock:
            self._tickets[key] = (career_id, None)
        # A remote caller checks Pause/Quit again when its claim reply arrives.
        return True if ticket is not None else self.start_mask(key)

    def cancel_mask(self, ticket: str) -> None:
        reserved = self._reserved_masks.get(ticket)
        if reserved is not None:
            masks.release(self.conn, reserved[1])
            del self._reserved_masks[ticket]
            self._release_ticket(ticket)

    def start_mask(self, ticket: str) -> bool:
        reserved = self._reserved_masks.pop(ticket, None)
        if reserved is None:
            return False
        career_id, task = reserved
        # Each mask still commits its durable pack generation. The idle publisher or
        # a drain picks up every completed conversion in a single scan.
        self._standalone_mask_packs.add(career_id)
        self._submit_post(
            partial(self._postprocess, ticket, career_id, task=task, defer_publish=True)
        )
        return True

    def retry_publish(
        self,
        career_id: int | None = None,
        *,
        flush_masks: bool = False,
        cancelled: threading.Event | None = None,
    ) -> bool:
        if career_id is not None:
            # At startup, also reconcile packs from builds without durable worker intent.
            # Pause/Quit can interrupt the lock wait. Once acquired, finish the handoff.
            try:
                with jobs.claim_transaction(self.conn, cancelled):
                    publication.mark_worker_due(self.conn, career_id)
                with self._lock:
                    self._pack_due = True
            except jobs.JobGone:
                return False
        return self._retry_publish(career_id, flush_masks=flush_masks)

    def _retry_publish(self, career_id: int | None, *, flush_masks: bool) -> bool:
        folder = self._settings(self.conn).paths.fm_user_dir
        if folder is None or not folder.is_dir():
            return False
        if career_id is None:
            due = self.conn.execute(
                "SELECT career_id FROM worker_pack_due ORDER BY career_id"
            ).fetchall()
        else:
            due = self.conn.execute(
                "SELECT career_id FROM worker_pack_due WHERE career_id=?", (career_id,)
            ).fetchall()
        if self._standalone_mask_packs and not flush_masks:
            # Tickets can finish between a declined mask admission and this retry.
            # Hold the pack only when the next mask can run in the current career.
            active = db.active_career_id(self.conn)
            if (
                active is not None
                and active in self._standalone_mask_packs
                and masks.has_work(self.conn, active)
                and self.masker.ready()
            ):
                due = [row for row in due if row[0] != active]
        now = time.monotonic()
        with self._lock:
            if len(self._tickets) >= 2:
                return False
            busy = {c for c, _ in self._tickets.values()}
            selected = next(
                (c for (c,) in due if c not in busy and self._retry_at.get(c, 0) <= now), None
            )
            if selected is None:
                return False
            ticket = uuid4().hex
            self._tickets[ticket] = (selected, None)
        self._submit_post(partial(self._postprocess, ticket, selected))
        self._standalone_mask_packs.discard(selected)
        return True

    def _state(self) -> dict[str, Any]:
        state = {
            "stage": self._cpu_stage or ("finalize" if self._committing else None),
            "pending": len(self._tickets),
            "pack_due": self._pack_due,
            "released": self._released,
            "completed": self._completed,
            "error": self._last_error,
            "active_error": next(iter(self._active_errors.values()), None),
            "done": self._done,
            "failed": self._failed,
            "converted": self._converted,
        }
        if state != self._previous_state:
            self._state_revision += 1
            self._previous_state = state
        return {**state, "revision": self._state_revision}

    def _reconcile_publication(self, conn: sqlite3.Connection) -> None:
        """Under the state lock, account for generations acknowledged by any publisher."""
        due = {row[0] for row in conn.execute("SELECT career_id FROM worker_pack_due")}
        self._pack_due = bool(due)
        for operation in tuple(self._active_errors):
            career_id, kind = operation[:2]
            if kind == "publish" and career_id not in due:
                del self._active_errors[operation]
                self._retry_at.pop(career_id, None)

    def _reconcile_cutout_errors(self, conn: sqlite3.Connection) -> None:
        # A manual pick can change just the master, and a restore can change the image ID.
        # Serialize the snapshot and its application across the poller and finalizer.
        with self._lock:
            failed: dict[_Operation, str] = {}
            for career_id, image_id, master, error in masks.current_failures(conn):
                message = f"Portrait mask failed for {master}"
                failed[career_id, "cutout", image_id, master] = (
                    f"{message}: {error}" if error else message
                )
            for key in self._active_errors.keys() - failed.keys():
                if key[1] == "cutout":
                    del self._active_errors[key]
            self._active_errors.update(failed)

    def state(self) -> dict[str, Any]:
        """Read status from any thread without consuming completion events."""
        with self._lock:
            if self._pack_due:
                self._reconcile_publication(self._status_db)
            return self._state()

    def poll(self) -> dict[str, Any]:
        """Read CPU state and collect completions since the last poll."""
        self._reconcile_cutout_errors(self.conn)
        with self._lock:
            self._reconcile_publication(self.conn)
            result = {
                **self._state(),
                "ticket_ids": list(self._tickets),
                "outcomes": self._outcomes,
                "errors": self._errors,
                "published": self._reports,
            }
            self._outcomes, self._errors, self._reports = [], [], []
        return result

    def fence(self, *, abandon: bool = False) -> None:
        if self._draws:
            # The GPU can die while encoding its reference crop. Its partial file
            # needs startup recovery even if this companion subsequently closes cleanly.
            self._interrupted_draw = True
        interrupted = [partial(self.abort, claim, abandon=abandon) for claim in self._draws]
        masks_to_release = [partial(self.cancel_mask, ticket) for ticket in self._reserved_masks]
        _settle_all([*interrupted, *masks_to_release, self._wait_final])

    def drain(self, *, abandon: bool = False) -> None:
        # All finalizers have dispatched their cutout/publish work to this serial lane.
        _settle_all((partial(self.fence, abandon=abandon), self._join_post))
        for career_id in tuple(self._standalone_mask_packs):
            self._standalone_mask_packs.discard(career_id)
            if self._retry_publish(career_id, flush_masks=True):
                self._join_post()

    def close(self) -> None:
        _settle_all(
            (
                partial(self.drain, abandon=True),
                self._allocator.shutdown,
                self._files.shutdown,
                lambda: self._final.submit(self._final_db.close).result(),
                self._final.shutdown,
                lambda: self._post.submit(self._post_db.close).result(),
                self._post.shutdown,
                self._status_db.close,
                self.conn.close,
            )
        )
        if not self._interrupted_draw:
            self._encode_session.unlink(missing_ok=True)
