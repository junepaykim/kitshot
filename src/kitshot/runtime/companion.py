"""The surviving owner of worker claims, RGB files, image commits and FM publication.

The RPC dispatcher calls the public methods serially. Two I/O threads own the file
tasks, one finalizer consumes master results and one CPU thread masks and publishes.
Each SQLite owner uses its own connection, including its settings reads.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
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
from kitshot.pipeline.masking import MaskProcessor
from kitshot.runtime import cpu_budget
from kitshot.runtime.companion_postprocess import (
    Operation as _Operation,
)
from kitshot.runtime.companion_postprocess import (
    PostOutcome,
    PostProcessor,
)
from kitshot.runtime.companion_postprocess import (
    settle_all as _settle_all,
)
from kitshot.runtime.contracts import LogFn, LogLevel, no_log
from kitshot.runtime.pixel_slots import PixelSlots, write_slot
from kitshot.runtime.policy import BUSY_TIMEOUT_MS, FM_POLL_SECONDS

__all__ = ["Companion", "claim_key", "write_slot"]

PUBLISH_BATCH_SIZE = 10
PUBLISH_CADENCE_SECONDS = 30.0


def claim_key(job: Job) -> str:
    return f"{job.id}:{job.revision}"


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
        publish_batch_size: int = PUBLISH_BATCH_SIZE,
        publish_cadence_seconds: float = PUBLISH_CADENCE_SECONDS,
    ) -> None:
        self.defaults_path = defaults_path
        self.log = log
        self.masker = mask_processor or MaskProcessor(cpu_budget._cpu_factory())
        paths = load_paths(defaults_path)
        db.check_database_path(db_path, paths.fm_user_dir)
        self.data_dir = paths.data_dir
        self._encode_session = begin_encode_session(
            self.data_dir, paths.fm_user_dir, database=db_path
        )
        self._interrupted_draw = False
        self._slots = PixelSlots(self.data_dir, paths.fm_user_dir)
        self._allocator = ThreadPoolExecutor(1, thread_name_prefix="rgb-slot")
        self._files = ThreadPoolExecutor(2, thread_name_prefix="portrait-files")
        self._final = ThreadPoolExecutor(1, thread_name_prefix="image-commit")

        def connect() -> sqlite3.Connection:
            return db.connect(db_path, busy_timeout_ms=BUSY_TIMEOUT_MS)

        self.conn = connect()
        # The status timer reads committed changes even while the dispatcher waits for a writer.
        self._status_db = connect()
        self._final_db = self._final.submit(connect).result()
        self._post = PostProcessor(
            connect,
            self.data_dir,
            self.masker,
            read_settings=lambda conn: self._settings(conn),
            can_publish=self._can_publish,
            on_stage=self._set_stage,
            on_mask_log=self._mask_log,
            on_complete=self._finish_post,
        )
        self._draws: dict[str, _Draw] = {}
        self._finalizing: Future[None] | None = None
        self._lock = threading.Lock()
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
        self._publish_batch_size = publish_batch_size
        self._publish_cadence_seconds = publish_cadence_seconds
        # The ticket distinguishes successful publishes even on a coarse monotonic clock.
        self._last_publish: dict[int, tuple[str, float]] = {}
        self._deferred_draw_counts: dict[int, int] = {}
        self._deferred_draw_packs: set[int] = set()
        self._deferred_mask_tickets: set[str] = set()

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

    def runnable(
        self,
        career_id: int,
        selection: JobFilter,
        limit: int,
        *,
        role_models: tuple[str, str, str] | None = None,
        resident_model: str | None = None,
    ) -> list[Job]:
        self._flush_previous_careers(career_id, reserved_tickets=0)
        return jobs.queued_jobs(
            self.conn,
            career_id,
            selection,
            limit=limit,
            exclude_people=self._ticketed_people(career_id),
            role_models=role_models,
            resident_model=resident_model,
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
        self._flush_previous_careers(career.id, reserved_tickets=1)
        return job

    def _flush_previous_careers(self, career_id: int, *, reserved_tickets: int) -> None:
        # Leave room for the new career's draw when called before admission.
        with self._lock:
            if len(self._tickets) > reserved_tickets:
                return
            previous = self._deferred_draw_packs - {career_id}
        for other in previous:
            if not self._can_publish(other):
                continue
            try:
                if self._retry_publish(other, flush_masks=True):
                    break
            except Exception as exc:  # noqa: BLE001 - keep the new career's claim alive
                with self._lock:
                    self._retry_at[other] = time.monotonic() + FM_POLL_SECONDS
                self._log_error(f"Publishing failed: {exc}", operation=(other, "publish"))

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
            or target.parent.name != f"v{draw.job.reserved_portrait_version:03d}-candidates"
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
        if (
            draw.job != record.job
            or draw.job.reserved_portrait_version != record.version
            or (draw.career.id, draw.career.key) != (record.career_id, record.career_key)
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
            defer_if_published = None
            with self._lock:
                self._outcomes.append(asdict(outcome))
                if outcome.status == "done":
                    self._done += 1
                    if record.publish and not outcome.held:
                        self._pack_due = True
                        if not defer_publish:
                            defer_publish = self._defer_draw_publish(conn, record.career_id)
                            if defer_publish and outcome.mask_queued:
                                self._deferred_mask_tickets.add(claim)
                            if not defer_publish:
                                # Keep backpressure while a preceding ticket publishes.
                                # Its success may start a new batch before this one runs.
                                defer_if_published = partial(
                                    self._defer_after_publish,
                                    record.career_id,
                                    self._last_publish.get(record.career_id),
                                )
                else:
                    self._failed += 1
            if (
                outcome.status == "done"
                and not outcome.held
                and (outcome.mask_queued or (record.publish and not defer_publish))
            ):
                source = None
                if outcome.mask_queued:
                    assert record.master_path is not None
                    source = (outcome.image_id, record.master_path)
                self._post.submit(
                    claim,
                    record.career_id,
                    source=source,
                    publish=record.publish,
                    defer_publish=defer_publish,
                    defer_if_published=defer_if_published,
                )
            else:
                self._release_ticket(claim, completed=outcome.status == "done")
            if outcome.status == "done":
                self._reconcile_cutout_errors(conn)
        finally:
            with self._lock:
                self._committing = False

    def _defer_after_publish(
        self, career_id: int, previous: tuple[str, float] | None, conn: sqlite3.Connection
    ) -> bool:
        with self._lock:
            return previous != self._last_publish.get(career_id) and self._defer_draw_publish(
                conn, career_id
            )

    def _defer_draw_publish(self, conn: sqlite3.Connection, career_id: int) -> bool:
        """Decide under the state lock, after the checked master and its intent commit."""
        last = self._last_publish.get(career_id)
        count = self._deferred_draw_counts.get(career_id, 0) + 1
        if (
            last is None
            or time.monotonic() - last[1] >= self._publish_cadence_seconds
            or count >= self._publish_batch_size
            or db.active_career_id(conn) != career_id
        ):
            self._deferred_draw_counts[career_id] = 0
            return False
        self._deferred_draw_packs.add(career_id)
        self._deferred_draw_counts[career_id] = count
        return True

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

    def _can_publish(self, career_id: int) -> bool:
        with self._lock:
            return time.monotonic() >= self._retry_at.get(career_id, 0)

    def _finish_post(self, conn: sqlite3.Connection, result: PostOutcome) -> None:
        try:
            if result.publish_conflict or result.publish_error is not None:
                with self._lock:
                    self._last_publish.pop(result.career_id, None)
                    self._retry_at[result.career_id] = time.monotonic() + FM_POLL_SECONDS
            if result.publish_error is not None:
                self._log_error(result.publish_error, operation=(result.career_id, "publish"))
            if result.fatal_error is not None:
                operation, message = result.fatal_error
                self._log_error(message, operation=operation)
        finally:
            try:
                with self._lock:
                    if result.converted:
                        self._converted += 1
                    if result.cleared_cutout is not None:
                        self._active_errors.pop(result.cleared_cutout, None)
                    if result.ticket in self._deferred_mask_tickets:
                        self._deferred_mask_tickets.remove(result.ticket)
                        # A manual publish may have acknowledged the studio master
                        # while this cutout was running. Its mask has a new generation.
                        self._deferred_draw_packs.add(result.career_id)
                    if result.publish_report is not None:
                        self._last_publish[result.career_id] = (result.ticket, time.monotonic())
                        self._deferred_draw_counts[result.career_id] = 0
                        self._retry_at.pop(result.career_id, None)
                        self._active_errors.pop((result.career_id, "publish"), None)
                        self._reports.append(result.publish_report)
                    self._cpu_stage = None
                    # A failed, deferred or superseded publication can leave a generation due
                    # even after the last CPU ticket disappears.
                    self._reconcile_publication(conn)
            finally:
                self._release_ticket(result.ticket, completed=result.completed)

    def unload_idle_masker(self) -> None:
        """Called by the CPU status timer, including while the GPU is busy or restarting."""
        self._post.unload_idle_masker()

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
        self._post.submit(ticket, career_id, task=task, defer_publish=True)
        return True

    def retry_publish(
        self,
        career_id: int | None = None,
        *,
        flush_masks: bool = False,
        cancelled: threading.Event | None = None,
        only_due: bool = False,
    ) -> bool:
        if career_id is not None and not only_due:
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
        try:
            self._post.submit(ticket, selected)
        except Exception:
            self._release_ticket(ticket)
            raise
        self._standalone_mask_packs.discard(selected)
        return True

    def _state(self) -> dict[str, Any]:
        state = {
            "stage": self._cpu_stage or ("finalize" if self._committing else None),
            "pending": len(self._tickets),
            "pack_due": self._pack_due,
            # The reporter offers a hint. The supervisor polls again with admissions
            # fenced before shutdown. poll() reconciles durable publication first.
            "retire_ready": not (
                self._tickets
                or self._committing
                or self._cpu_stage
                or self._pack_due
                or self._outcomes
                or self._errors
                or self._reports
                or self._retry_at
            )
            and self._post.cutout_idle(),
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
        self._deferred_draw_packs.intersection_update(due)
        for career_id in self._deferred_draw_counts.keys() - due:
            del self._deferred_draw_counts[career_id]
        for career_id in self._retry_at.keys() - due:
            del self._retry_at[career_id]
        for operation in tuple(self._active_errors):
            career_id, kind = operation[:2]
            if kind == "publish" and career_id not in due:
                del self._active_errors[operation]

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
        _settle_all((partial(self.fence, abandon=abandon), self._post.join))
        with self._lock:
            pending = self._standalone_mask_packs | self._deferred_draw_packs
        for career_id in pending:
            self._standalone_mask_packs.discard(career_id)
            if self._retry_publish(career_id, flush_masks=True):
                self._post.join()

    def close(self) -> None:
        _settle_all(
            (
                partial(self.drain, abandon=True),
                self._allocator.shutdown,
                self._files.shutdown,
                lambda: self._final.submit(self._final_db.close).result(),
                self._final.shutdown,
                self._post.close,
                self._status_db.close,
                self.conn.close,
            )
        )
        if not self._interrupted_draw:
            self._encode_session.unlink(missing_ok=True)
