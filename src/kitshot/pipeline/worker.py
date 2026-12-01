"""Generate, check and store 3:4 portraits through injected Renderer/Tagger interfaces.

Each job keeps the best passing candidate and optionally adds a checked detail pass.
Masters live under data/masters/<career key>/<unique_id>/. After three failed attempts,
the job goes to review and publishes nothing. Interrupted jobs retry with the same seeds.

Generation waits for FM27 to stop unless Generate now overrides it. Keep-face redraws use
the current portrait's face crop when `reference_scale` permits, the file is available and
the current picture shows the same gender drawn by the same model; Z-Image-Turbo takes no
reference. Player shoots use the career's in-game season; staff and media use their role's
wardrobe and poses. Each job resolves the subject's gender from the role settings
and save facts. A man's sheet is stored with his sheet version.
Fakes can run the orchestration without a GPU or save.
"""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.core.age import age_wording
from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.kit_values import Kit, KitSource, KitTable
from kitshot.core.man_traits import ManSheet
from kitshot.core.planner import reference_scale
from kitshot.core.prompt import Prompt, Wear
from kitshot.core.records import is_first_team_manager
from kitshot.core.settings_values import (
    IMAGE_MODELS,
    MAN,
    RENDER_SIZES,
    GroupSpec,
    ImageModel,
    MyClubSettings,
    Settings,
)
from kitshot.core.shoot import (
    DEFAULT_BACKDROP,
    HAIR_FAMILIES,
    Backdrop,
    Pose,
    Shoot,
    clothes_families,
    pick_backdrop,
    shoot_for,
)
from kitshot.core.style import portrait_prompt, shoot_hair
from kitshot.core.traits import CharacterSheet, pick_pose, picture_seed
from kitshot.core.wardrobe import Outfit, media_pose, outfit_for
from kitshot.persistence import jobs, masks
from kitshot.persistence.db import transaction, uses_database
from kitshot.persistence.image_store import ImageStore, master_dir, reference_problem, save_webp
from kitshot.persistence.jobs import JobGone, queued_jobs
from kitshot.persistence.sheet_store import (
    load_man_sheet,
    load_sheet,
    next_sheet_version,
)
from kitshot.pipeline.draw_files import (
    CandidateFiles,
    DrawFiles,
    ImageRecord,
    InlineDrawFiles,
    JobOutcome,
    MasterRecord,
    SheetInputs,
    claim_and_prepare,
    finalize_master,
    master_output_path,
)
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.publish import PublishReport, publish_pack
from kitshot.pipeline.reclassification import (
    reconcile_facepacks,
    reconcile_human_managers,
)
from kitshot.platform import platform_info, procs
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.memory import release_free_memory
from kitshot.platform.pipes import wait_result
from kitshot.render import quality_checks as qc
from kitshot.render.gpu import is_cuda_oom, is_fatal
from kitshot.render.picture import face_box
from kitshot.render.renderer import Reference, Renderer, Tagger
from kitshot.runtime.contracts import LogFn, print_line

MAX_ATTEMPTS = 3
PRE_ENCODE_JOBS = 32
"""How many jobs' prompts one trip of the text encoders encodes: the job about to run and
the next ones in the queue (`Renderer.prepare`, `prompt_cache`)."""

if TYPE_CHECKING:
    from PIL.Image import Image

    from kitshot.runtime.companion_process import RemoteCompanion


def fm_running() -> bool | None:
    """Whether FM27 (fm.exe) runs; None if it cannot be told.

    On Windows and WSL Windows's `tasklist.exe` is asked (from System32 when it is not on
    PATH), with no console window. On another Linux FM27 can only run under Wine or Proton,
    where its process keeps its name.
    """
    kind = platform_info.current()
    if kind == "linux":
        return procs.linux_process_running(_process_names())
    tasklist = procs.windows_tool("tasklist.exe", kind, os.environ)
    if tasklist is None:
        return None
    try:
        out = procs.run_quiet(procs.tasklist_command(tasklist), capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return procs.tasklist_says_running(out.stdout)


def _process_names() -> list[str]:
    names = []
    for comm in Path("/proc").glob("[0-9]*/comm"):
        try:
            names.append(comm.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return names


class WorkerBusy(RuntimeError):
    """Another worker holds the lock."""


@contextmanager
def _exclusive_worker_lock(path: Path) -> Iterator[None]:
    if path.is_symlink():
        raise OSError(f"Worker lock must be inside Kitshot data: {path}")
    try:
        with file_lock(path, blocking=False):
            yield
    except LockBusy as exc:
        raise WorkerBusy("another Kitshot worker is running") from exc


def worker_lock(data_dir: Path) -> AbstractContextManager[None]:
    """The session owner keeps the queue reserved across renderer replacements."""
    return _exclusive_worker_lock(data_dir / "worker.lock")


def gpu_lock(data_dir: Path) -> AbstractContextManager[None]:
    """The process drawing on the GPU retains ownership even if its supervisor dies."""
    return _exclusive_worker_lock(data_dir / "gpu.lock")


def _handle_cleanup_error(original: BaseException, cleanup: BaseException) -> None:
    """Surface a newly discovered dead CUDA context so the worker stops drawing."""
    if not is_fatal(original) and is_fatal(cleanup):
        cleanup.add_note(f"Worker failed before cleanup: {type(original).__name__}: {original}")
        raise cleanup
    original.add_note(f"Worker cleanup also failed: {type(cleanup).__name__}: {cleanup}")


@contextmanager
def _on_run_exit(action: Callable[[BaseException | None], None]) -> Iterator[None]:
    """Run a finalizer, preserving the first failure unless cleanup discovers a GPU fault."""
    try:
        yield
    except BaseException as original:
        try:
            action(original)
        except Exception as secondary:  # noqa: BLE001 - retain both failures
            _handle_cleanup_error(original, secondary)
        raise
    else:
        action(None)


@dataclass
class Candidate:
    attempt: int
    index: int
    seed: int
    image: Image
    tags: qc.TagResult
    result: qc.CheckResult
    path: str = ""

    def to_json(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "index": self.index,
            "seed": self.seed,
            "path": self.path,
            **self.result.to_json(self.tags),
        }


class PostCommitError(RuntimeError):
    """GPU cleanup or mask processing failed after the portrait outcome was committed."""

    def __init__(self, outcome: JobOutcome, cause: Exception) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.outcome = outcome


@dataclass(frozen=True, slots=True)
class Setup:
    """What one picture shows besides the character sheet: clothes, pose and backdrop."""

    wear: Wear
    pose: str | Pose
    backdrop: Backdrop
    kit_source: KitSource
    """Where the kit's colours came from: config/kits.toml, the kit catalog, the bundled
    catalog or the fallback."""
    shoot: Shoot | None = None
    """A player's shoot; None for staff."""

    def pose_text(self) -> str:
        if isinstance(self.pose, Pose):
            return self.pose.describe()
        return self.pose or "no arm pose"

    def describe(self) -> str:
        """Clothes, pose and backdrop in a few words, for logs and previews."""
        return f"{self.wear.describe()}, {self.pose_text()}, {self.backdrop.describe()} backdrop"


@dataclass(frozen=True, slots=True)
class _PreparedPortrait:
    version: int
    wording: str | None
    setup: Setup
    my_club: MyClubSettings | None
    prompt: Prompt | None
    gender: str
    """The resolved gender recorded with the picture."""


@dataclass(frozen=True, slots=True)
class Preview:
    job: Job
    sheet: CharacterSheet
    wording: str | None
    kit: str
    kit_source: KitSource
    pose: str
    prompt: Prompt | None
    reference_scale: float | None = None
    """The strength of the reference picture this job would use, None for none."""
    man: ManSheet | None = None
    """The men's sheet when this job would draw a man."""


@dataclass
class RunSummary:
    done: list[JobOutcome] = field(default_factory=list)
    failed: list[JobOutcome] = field(default_factory=list)
    stopped: str | None = None
    publish: PublishReport | None = None
    publish_pending: str | None = None


class Worker:
    def __init__(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        kits: KitTable,
        career: Career,
        *,
        renderer_factory: Callable[[str], Renderer],
        tagger_factory: Callable[[], Tagger],
        fm_check: Callable[[], bool | None] = fm_running,
        log: LogFn = print_line,
        clock: Callable[[], float] = time.perf_counter,
        read_settings: Callable[[], Settings] | None = None,
        mask_processor: MaskProcessor | None = None,
    ) -> None:
        self.conn = conn
        self._custom_mask_processor = mask_processor is not None
        self.cutouts = mask_processor if mask_processor is not None else MaskProcessor()
        self.settings = settings
        self._read_settings = read_settings
        self.kits = kits
        self.career = career
        self._renderer_factory = renderer_factory
        self._tagger_factory = tagger_factory
        self._renderer: Renderer | None = None
        self._renderer_model: str | None = None
        """The `style.model` the loaded renderer was built for."""
        self._tagger: Tagger | None = None
        # After a render OOM, park the tagger between checks until the renderer reloads.
        self._tagger_residency_oom = False
        self.fm_check = fm_check
        self.log = log
        self.clock = clock
        self.data_dir = settings.paths.data_dir

    @property
    def images(self) -> ImageStore:
        """Use the current career when the service reuses this worker's loaded models."""
        return ImageStore(self.conn, self.data_dir, self.career)

    def _output_name(self, path: Path) -> str:
        relative = self.images.rel(path)
        checked = master_output_path(self.data_dir, relative)
        require_outside_fm(self.settings.paths.fm_user_dir, checked)
        return relative

    @property
    def renderer(self) -> Renderer:
        """The selected model's renderer, loaded on first use. After `style.model` changes
        (settings are read again before each job), the old model is unloaded first."""
        model = self.settings.style.model
        if self._renderer is not None and self._renderer_model != model:
            self.set_tagger_residency(False)
            old, self._renderer, self._renderer_model = self._renderer, None, None
            self.log(f"The image model is now {model}: unloading {old.model}.")
            self._close(old)
            release_free_memory()
        if self._renderer is None:
            t0 = self.clock()
            self.log("Loading the image model...")
            self._renderer = self._renderer_factory(model)
            self._renderer_model = model
            self._tagger_residency_oom = False
            self.log(f"  loaded in {self.clock() - t0:.0f} s")
        return self._renderer

    @property
    def tagger(self) -> Tagger:
        if self._tagger is None:
            self._tagger = self._tagger_factory()
        self.set_tagger_residency(self.settings.render.tagger_keep_on_gpu)
        return self._tagger

    def set_tagger_residency(self, keep: bool) -> None:
        """Change placement on the drawing thread without loading an unused tagger."""
        set_keep = getattr(self._tagger, "set_keep_on_gpu", None)
        if set_keep is not None:
            set_keep(keep and not self._tagger_residency_oom)

    def _retry_after_tagger_offload[T, **P](
        self, stage: str, operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Retry the same operation once if offloading the resident tagger can free VRAM."""
        try:
            return operation(*args, **kwargs)
        except RuntimeError as exc:
            if (
                not getattr(self._tagger, "gpu_resident", False)
                or not is_cuda_oom(exc)
                or is_fatal(exc)
            ):
                raise
        # Leave the failed call's traceback and its tensors behind before reclaiming VRAM.
        self._tagger_residency_oom = True
        self.set_tagger_residency(False)
        release_free_memory()
        self.log(
            f"{stage} ran out of VRAM. Retrying with the tagger offloaded between checks.",
            "warning",
        )
        return operation(*args, **kwargs)

    @property
    def models_loaded(self) -> bool:
        return self._renderer is not None or self._tagger is not None

    def unload(self, *, faulted: bool = False) -> bool:
        """Free the GPU: drop the model and the tagger; they load again on the next job.

        Returns whether anything was loaded. Never raises: the models are let go of first,
        so a `close` that fails (after a CUDA fault every GPU call does) cannot leave a
        closed model behind for the next job.
        """
        self.cutouts.unload()
        models = (self._renderer, self._tagger)
        self._renderer = self._tagger = self._renderer_model = None
        if not faulted:  # Closing a model can issue CUDA calls on a dead context.
            for model in models:
                self._close(model)
        release_free_memory()
        return any(m is not None for m in models)

    def _close(self, model: object, *, original: BaseException | None = None) -> None:
        """Free a discarded model. During error recovery, propagate a new fatal GPU fault."""
        close = getattr(model, "close", None)
        if close is None:
            return
        try:
            close()
        except Exception as exc:  # noqa: BLE001 - report it; the model is gone either way
            self.log(f"  could not free the GPU cleanly: {type(exc).__name__}: {exc}", "warning")
            if original is not None:
                _handle_cleanup_error(original, exc)

    def runnable(self, f: JobFilter, *, limit: int | None = None) -> list[Job]:
        """Queued jobs that match the filter, in queue order."""
        return queued_jobs(self.conn, self.career.id, f, limit=limit)

    def reference_scale(self, job: Job) -> float | None:
        """The reference strength for a job, judged where the player is now (spec section 5)."""
        return reference_scale(job.kind, job.at_my_club, self.settings.reference)

    @property
    def image_model(self) -> ImageModel:
        """What the selected model (`style.model`) draws and takes."""
        return IMAGE_MODELS[self.settings.style.model]

    def preview(self, f: JobFilter, limit: int | None = None) -> list[Preview]:
        """What the next jobs would draw, without a GPU and without storing anything.

        A player with no sheet yet is shown with the sheet they would get.
        """
        if limit is not None and limit < 0:
            # Preserve the earlier Python slice for callers that omit the last N jobs.
            limit = max(0, sum(jobs.queued_counts(self.conn, self.career.id, f).values()) + limit)
        return [self._preview(job) for job in self.runnable(f, limit=limit)]

    def _preview(self, job: Job, *, check_reference: bool = True) -> Preview:
        """What one queued job would draw; reads only."""
        gender = job.portrait_gender(self.settings.style)
        found = load_sheet(self.conn, self.career.id, job.unique_id, job.traits_version)
        man = None
        if found is None or (job.kind == "reroll" and job.traits_version is None):
            sheet_version = next_sheet_version(self.conn, self.career.id, job.unique_id)
            sheet = jobs.preview_sheet(self.career.key, job, sheet_version, self.settings)
        else:
            sheet_version, sheet = found
            if gender == MAN:
                man = load_man_sheet(self.conn, self.career.id, job.unique_id, sheet_version)
        if gender == MAN and man is None:
            man = jobs.preview_man_sheet(self.career.key, job, sheet_version, self.settings)
        portrait = self._prepare_portrait(job, sheet, man, gender)
        setup = portrait.setup
        scale = (
            self.reference_scale(job) if check_reference and self.image_model.reference else None
        )
        if scale is not None and reference_problem(
            self.settings, self.images.current_reference(job.unique_id), gender=gender
        ):
            scale = None
        return Preview(
            job,
            sheet,
            portrait.wording,
            setup.wear.describe(),
            setup.kit_source,
            f"{setup.pose_text()}, {setup.backdrop.describe()} backdrop",
            portrait.prompt,
            scale,
            man,
        )

    def requeue_stale(self) -> int:
        """Jobs left 'running' by a worker that died go back to the queue, in any career.

        Called while holding the worker lock, so no other worker can be running them.
        """
        stale = jobs.requeue_stale(self.conn)
        with transaction(self.conn):
            settings = self._read_settings() if self._read_settings else self.settings
            reconcile_human_managers(self.conn, settings)
            reconcile_facepacks(self.conn, settings)
        return stale

    def run(
        self,
        f: JobFilter,
        *,
        limit: int | None = None,
        publish: bool = True,
        generate_now: bool = False,
        unload: bool = False,
    ) -> RunSummary:
        """Park the tagger after drawing. Set unload to close models before releasing gpu.lock."""
        from kitshot.runtime.batch_results import BatchResults
        from kitshot.runtime.companion import claim_key
        from kitshot.runtime.companion_process import companion_client

        configured_db = self.settings.paths.db_path
        endpoint = (
            companion_client(configured_db, self.settings.defaults_path, log=self.log)
            if not self._custom_mask_processor
            and self.settings.defaults_path is not None
            and uses_database(self.conn, configured_db)
            else nullcontext()
        )
        with worker_lock(self.data_dir), gpu_lock(self.data_dir), endpoint as cpu:
            if cpu is None:  # The inline worker owns claim and mask recovery itself.
                masks.recover(self.conn)
                stale = self.requeue_stale()
                if stale:
                    self.log(f"Put {stale} interrupted job(s) back in the queue.")
            results = BatchResults(self, cpu, publish)
            total: int | None = None
            with (
                _on_run_exit(results.finish),
                _on_run_exit(partial(self._finish_batch_models, unload=unload)),
            ):
                while True:
                    pending = results.collect()
                    if total is None:
                        # The companion's first poll waits for interrupted jobs to be requeued.
                        total = sum(jobs.queued_counts(self.conn, self.career.id, f).values())
                        if limit is not None:
                            total = min(total, limit)
                    completed = len(results.summary.done) + len(results.summary.failed)
                    if limit is not None and completed >= limit:
                        break
                    admitted = completed + len(results.awaiting_outcome)
                    batch = (
                        PRE_ENCODE_JOBS if limit is None else min(PRE_ENCODE_JOBS, limit - admitted)
                    )
                    if batch == 0:
                        # Every draw has been handed off. Settle the last master to
                        # see if it consumed a slot, without waiting for cutouts.
                        self.offload_tagger()
                        assert cpu is not None
                        cpu.call("master_ready")
                        continue
                    ready = (
                        self.runnable(f, limit=batch)
                        if cpu is None
                        else cpu.runnable(self.career.id, f, batch)
                    )
                    if not ready:
                        if pending and cpu is not None:
                            self.offload_tagger()
                            # A finalizing master may enqueue a new kit job before its mask is done.
                            wait_result(cpu.ticket_released())
                            continue
                        break
                    if not generate_now and not self.settings.schedule.generate_while_fm_running:
                        running = self.fm_check()
                        if running is None:
                            results.summary.stopped = (
                                "cannot tell whether FM27 is running (tasklist.exe failed); "
                                "close it and pass --now to generate anyway"
                            )
                            break
                        if running:
                            results.summary.stopped = (
                                "FM27 is running; close it first (the queue is kept)"
                            )
                            break
                    job = ready[0]
                    try:
                        inputs = SheetInputs.for_job(job, self.settings)
                        if cpu is None:
                            claimed = claim_and_prepare(self.conn, self.career, job, inputs)
                        else:
                            claimed = cpu.try_claim(
                                self.career,
                                job,
                                inputs,
                                active_only=False,
                                defer_publish=True,
                            )
                            if claimed is None:
                                self.offload_tagger()
                                wait_result(cpu.ticket_released())
                                continue
                        admitted += 1
                        total = max(total, admitted)
                        self.log(
                            f"[{admitted}/{total}] {job.name} ({job.unique_id}), {job.kind} {job.group}"
                        )
                        if cpu is None:
                            results.record(
                                self.run_claimed_inline(
                                    claimed, ready[1:], offload_when_idle=True, publish=publish
                                )
                            )
                        else:
                            self.handoff(
                                claimed, ready[1:], cpu, publish=publish, fence_on_exit=True
                            )
                            results.awaiting_outcome.add(claim_key(claimed))
                    except JobGone:
                        continue
        return results.summary

    def _finish_batch_models(self, error: BaseException | None, *, unload: bool) -> None:
        faulted = error is not None and is_fatal(error)
        try:
            if not faulted:
                self.set_tagger_residency(False)
        except BaseException as exc:
            faulted = is_fatal(exc)
            unload = True
            raise
        finally:
            if unload or faulted:
                self.unload(faulted=faulted)

    def publish(self) -> PublishReport:
        """Publish this career's pictures; FM27 is shown them only if it is the active career."""
        return publish_pack(
            self.conn,
            self.settings,
            self.career.id,
            self.career.key,
            read_settings=self._read_settings,
        )

    def handoff(
        self,
        claimed: Job,
        upcoming: Sequence[Job],
        companion: RemoteCompanion,
        *,
        publish: bool = True,
        fence_on_exit: bool = False,
    ) -> None:
        """Draw a reserved claim. The companion owns it after acknowledging the master."""
        try:
            self.draw_claimed(
                claimed,
                upcoming,
                companion.files(claimed, on_backpressure=self.offload_tagger),
                publish=publish,
                remote_writers=True,
            )
        except BaseException as exc:
            if fence_on_exit and (isinstance(exc, KeyboardInterrupt) or is_fatal(exc)):
                # The supervisor or batch shutdown fences under its drain deadline.
                raise
            try:
                companion.abort(claimed, str(exc)[:500])
            except Exception as cleanup:  # noqa: BLE001 - preserve the original draw failure
                exc.add_note(f"CPU claim cleanup failed: {cleanup}")
            raise

    def run_job(
        self,
        job: Job,
        upcoming: Sequence[Job] = (),
        *,
        offload_when_idle: bool = True,
        publish: bool = True,
    ) -> JobOutcome:
        """Synchronously draw, finalize and process the mask for an individual caller."""
        job = claim_and_prepare(
            self.conn, self.career, job, SheetInputs.for_job(job, self.settings)
        )
        return self.run_claimed_inline(
            job, upcoming, offload_when_idle=offload_when_idle, publish=publish
        )

    def run_claimed_inline(
        self, job: Job, upcoming: Sequence[Job], *, offload_when_idle: bool, publish: bool = True
    ) -> JobOutcome:
        """Await all file work and finalize on the caller's SQLite connection."""
        idle = offload_when_idle and not upcoming
        offload_error = None
        try:
            with ThreadPoolExecutor(max_workers=2, thread_name_prefix="portrait-file") as pool:
                files = InlineDrawFiles(self.data_dir, pool)
                self.draw_claimed(job, upcoming, files, publish=publish)
                if idle:
                    try:
                        self.offload_tagger()
                    except BaseException as exc:  # noqa: BLE001 - re-raised with committed outcome
                        # The file owner still finishes the already handed-off portrait.
                        offload_error = exc
                record = files.saved_master()
            result = finalize_master(
                self.conn,
                self.data_dir,
                record,
                self._read_settings or (lambda: self.settings),
                mask_ready=self.cutouts.ready,
            )
        except BaseException as exc:
            jobs.release(
                self.conn,
                job.id,
                f"interrupted: {type(exc).__name__}: {exc}"[:500],
                revision=job.revision,
            )
            if offload_error is not None:
                _handle_cleanup_error(exc, offload_error)
            raise
        try:
            if offload_error is not None:
                raise offload_error
            if result.mask_queued:
                if not idle:
                    self.offload_tagger()
                task = masks.claim(self.conn, self.career.id, image_id=result.image_id)
                if task:
                    self.process_mask(task, publish=publish)
        except Exception as exc:
            raise PostCommitError(result, exc) from exc
        return result

    def draw_claimed(
        self,
        job: Job,
        upcoming: Sequence[Job],
        files: DrawFiles,
        *,
        publish: bool = True,
        remote_writers: bool = False,
    ) -> None:
        """Render on the GPU thread. The claim owner commits after master handoff."""
        try:
            if not self.settings.render.tagger_keep_on_gpu:
                self.set_tagger_residency(False)
            self._run_job(job, upcoming, files, publish, remote_writers=remote_writers)
        except BaseException as exc:
            tagger, self._tagger = self._tagger, None
            if not is_fatal(exc):
                self._close(tagger, original=exc)
            raise

    def offload_tagger(self) -> None:
        """Park the tagger or discard it if the transfer fails. Propagate fatal GPU faults."""
        try:
            self.set_tagger_residency(False)
        except Exception as exc:
            if is_fatal(exc):
                raise
            tagger, self._tagger = self._tagger, None
            self._close(tagger, original=exc)
            self.log(f"  could not offload the tagger: {type(exc).__name__}: {exc}", "warning")

    def process_mask(self, task: masks.Task, *, publish: bool = True) -> None:
        def publishing_cutouts() -> bool:
            current = self._read_settings() if self._read_settings else self.settings
            return current.picture.background == "cutout"

        self.cutouts.process(
            self.conn,
            self.career.id,
            self.data_dir,
            task,
            publishing_cutouts,
            self.log,
            publish=publish,
            publisher="worker",
        )

    def _group(self, group: str) -> GroupSpec:
        return getattr(self.settings.groups, group)

    def _require_running(self, job: Job) -> None:
        jobs.require_running(self.conn, job.id, revision=job.revision)

    def _run_job(
        self,
        job: Job,
        upcoming: Sequence[Job],
        files: DrawFiles,
        publish: bool,
        *,
        remote_writers: bool,
    ) -> None:
        t0 = self.clock()
        group = self._group(job.group)
        self._require_running(job)
        found = load_sheet(self.conn, self.career.id, job.unique_id, job.traits_version)
        if job.traits_version is None or found is None:
            raise RuntimeError(f"job {job.id}'s assigned character sheet is missing")
        sheet_version, sheet = found
        gender = job.portrait_gender(self.settings.style)
        man = None
        if gender == MAN:
            man = load_man_sheet(self.conn, self.career.id, job.unique_id, sheet_version)
            if man is None:
                raise RuntimeError(f"job {job.id}'s assigned men's sheet is missing")
        portrait = self._prepare_portrait(job, sheet, man, gender)
        version, wording, prompt = portrait.version, portrait.wording, portrait.prompt
        if wording is None or prompt is None:
            self._finish_failed(
                files, publish, job, version, None, [], t0, portrait.gender, "age unknown"
            )
            return
        setup = portrait.setup
        wear = setup.wear
        if man is not None and job.age is not None:  # a man has a prompt only with his age
            expect = qc.man_expectation(man, job.age, wear)
        else:
            expect = qc.expectation(
                sheet,
                wear,
                portrait.my_club,
                framing=self.settings.style.framing,
            )
        self._configure_renderer()
        self._require_running(job)
        self._pre_encode(prompt, upcoming)

        folder = master_dir(self.data_dir, self.career.key, job.unique_id)
        reference, reference_info = None, None
        scale = self.reference_scale(job)
        if scale is not None:
            self._require_running(job)
            reference, reference_info = self._retry_after_tagger_offload(
                "Reference preparation", self._reference, job, scale, folder, version, gender
            )
        cand_dir = folder / f"v{version:03d}-candidates"
        candidates: list[Candidate] = []
        winner: Candidate | None = None
        # The shape of pictures drawn from now on (Phase 16g); the picture keeps it.
        aspect = self.settings.picture.aspect
        size = RENDER_SIZES[aspect]
        for attempt in range(MAX_ATTEMPTS):
            batch: list[tuple[int, int, Image, Future[CandidateFiles]]] = []
            try:
                for k in range(group.candidates):
                    self._require_running(job)
                    seed = picture_seed(sheet.base_seed, version, attempt, k)
                    image = self._retry_after_tagger_offload(
                        "Candidate render", self.renderer.render, prompt, seed, reference, size=size
                    )
                    path = self._output_name(cand_dir / f"a{attempt}c{k}-{seed}.webp")
                    future = files.candidate(path, image, aspect)
                    batch.append((k, seed, image, future))
                self._require_running(job)
                tagger = self.tagger
                tagger_name = getattr(tagger, "name", "tagger")
                tag_results = tagger([image for _, _, image, _ in batch])
                for (k, seed, image, future), tags in zip(batch, tag_results, strict=True):
                    if not future.done() and not wait((future,), timeout=0.05).done:
                        self.offload_tagger()
                    saved = wait_result(future)
                    result = qc.check(tags, expect, saved.head_top)
                    candidates.append(
                        Candidate(attempt, k, seed, image, tags, result, saved.relative_path)
                    )
            except BaseException as original:
                if is_fatal(original) or (
                    remote_writers and isinstance(original, KeyboardInterrupt)
                ):
                    raise
                # A retry can target the same paths. On interruption the companion
                # fences its writers; the inline thread pool always joins on exit.
                offload_error = None
                try:
                    self.offload_tagger()
                except BaseException as error:  # noqa: BLE001 - retain the cleanup fault
                    if remote_writers and is_fatal(error):
                        _handle_cleanup_error(original, error)
                    offload_error = error
                for _, _, _, future in batch:
                    try:
                        wait_result(future)
                    except KeyboardInterrupt:
                        raise
                    except BaseException as secondary:  # noqa: BLE001 - retain all writer errors
                        if secondary is not original:
                            original.add_note(f"Candidate writer also failed: {secondary!r}")
                if offload_error is not None:
                    _handle_cleanup_error(original, offload_error)
                raise
            this_round = candidates[-len(batch) :]
            pick = qc.best([c.result for c in this_round])
            if pick is not None:
                winner = this_round[pick]
                break
            reasons = "; ".join(sorted({r for c in this_round for r in c.result.failures}))
            self.log(f"  attempt {attempt + 1} failed the check: {reasons}", "warning")

        shoot = setup.shoot.context() if setup.shoot else None
        if shoot is not None and not setup.pose:
            shoot.update(arms=None, angle=None)
        context = {
            "wording": wording,
            "framing": self.settings.style.framing,
            "pose": setup.pose_text(),
            "kit": wear.describe(),
            "kit_known": setup.kit_source != "fallback",
            "kit_source": setup.kit_source,
            "backdrop": setup.backdrop.describe(),
            "shoot": shoot,
            "goalkeeper": job.goalkeeper,
            "staff": job.staff,
            "media": job.media_role,
            "outfit": wear.look if isinstance(wear, Outfit) else None,
            "my_club": job.at_my_club,
            "sheet_version": sheet_version,
            "man_sheet": man.describe() if man is not None else None,
            "reference": reference_info,
            "prompt": prompt,
            "aspect": aspect,
        }
        if winner is None:
            self._require_running(job)
            self._finish_failed(
                files, publish, job, version, context, candidates, t0, portrait.gender
            )
            return

        final, detail_info = winner.image, None
        detail_size = group.detail_size(aspect)
        if detail_size is not None:
            self._require_running(job)
            final, detail_info = self._detail(winner, prompt, expect, reference, detail_size, job)
        self._require_running(job)
        master = folder / f"v{version:03d}.png"
        check_result = {
            "passed": True,
            "attempts": winner.attempt + 1,
            "chosen": {"attempt": winner.attempt, "index": winner.index, "seed": winner.seed},
            "result": winner.result.to_json(winner.tags),
            "candidates": [c.to_json() for c in candidates],
            "tagger": tagger_name,
        }
        passed = sum(1 for c in candidates if c.result.passed)
        detail_note = ""
        if detail_info is not None:
            detail_note = ", detail pass" if detail_info["used"] else ", detail pass rejected"
        reference_note = ""
        if reference_info is not None:
            reference_note = (
                f", reference v{reference_info['version']} at {reference_info['scale']}"
                if reference_info["used"]
                else f", no reference ({reference_info['why']})"
            )
        message = (
            f"v{version} {wording}, {setup.describe()}: {passed}/{len(candidates)} passed, "
            f"chose seed {winner.seed} (score {winner.result.score:.2f}){detail_note}"
            f"{reference_note}"
        )
        meta = self._image_record(winner.seed, {"detail": detail_info, **context}, check_result, t0)
        files.master(
            MasterRecord(
                job=job,
                career_id=self.career.id,
                career_key=self.career.key,
                version=version,
                status="done",
                attempts=winner.attempt + 1,
                seconds=self.clock() - t0,
                message=message,
                error=None,
                master_path=self._output_name(master),
                image=meta,
                gender=portrait.gender,
                cutout=self.settings.picture.background == "cutout",
                publish=publish,
            ),
            final,
        )

    def _prepare_portrait(
        self, job: Job, sheet: CharacterSheet, man: ManSheet | None, gender: str
    ) -> _PreparedPortrait:
        """Choose the next picture's setup and prompt without assigning a sheet or rendering.

        The age wording is the picture's age band for everyone: a man is re-drawn when it
        changes too, and his prompt states his age in years (user, 2026-11-20)."""
        style = self.settings.style
        version = self.images.next_version(job.unique_id)
        wording = job.target_band or age_wording(
            job.age,
            job.group,
            job.at_my_club,
            self.settings.age,
            staff=job.staff,
            media=job.media_role is not None,
        )
        setup = self._setup(job, sheet, version, man)
        if style.framing == "face":
            setup = replace(setup, pose="")
        my_club = self.settings.my_club if job.at_my_club else None
        prompt = None
        if wording is not None:
            prompt = portrait_prompt(
                style.model,
                gender,
                sheet=sheet,
                man=man,
                wording=wording,
                age=job.age,
                wear=setup.wear,
                pose=setup.pose,
                backdrop=setup.backdrop,
                my_club=my_club,
                framing=style.framing,
                image_version=version,
            )
        return _PreparedPortrait(version, wording, setup, my_club, prompt, gender)

    def _setup(
        self, job: Job, sheet: CharacterSheet, version: int, man: ManSheet | None = None
    ) -> Setup:
        """Select a player shoot or a staff/media outfit with its role's pose and backdrop."""
        if job.staff or job.media_role:
            manager = job.staff and is_first_team_manager(job.staff_job)
            home, source = self.kits.kit_for(job.target_club_id, False)
            outfit = outfit_for(
                home, job.media_role or job.staff_job, job.age, sheet.base_seed, version
            )
            pose = (
                media_pose(outfit, sheet.base_seed, version)
                if job.media_role or manager
                else pick_pose(sheet.base_seed, version)
            )
            backdrop = DEFAULT_BACKDROP
            if self.settings.style.framing == "varied":
                avoid = clothes_families(home) | HAIR_FAMILIES.get(sheet.hair_colour, frozenset())
                backdrop = pick_backdrop(sheet.base_seed, version, avoid)
            return Setup(outfit, pose, backdrop, source)
        kit, source = self.kits.kit_for(job.target_club_id, job.goalkeeper)
        home: Kit = kit
        if job.goalkeeper:
            home, _ = self.kits.kit_for(job.target_club_id, False)
        shoot = shoot_for(
            kit,
            shoot_hair(sheet, man, job.age),
            sheet.base_seed,
            version,
            home=home,
            age=job.age,
            game_date=self.career.game_date,
        )
        return Setup(shoot.wear, shoot.pose, shoot.backdrop, source, shoot)

    def _pre_encode(self, prompt: Prompt, upcoming: Sequence[Job]) -> None:
        """Encode this job's prompt and the next jobs' in one trip of the text encoders.

        Only when this job's prompt is not encoded yet: so once per PRE_ENCODE_JOBS jobs, or
        for a job queued after the last trip. The next jobs' prompts are the ones `preview`
        shows, which the jobs draw unless something changes first; a prompt that changed is
        encoded when its job draws it. A renderer without `prepare` encodes as it draws.
        """
        renderer = self.renderer
        prepare = getattr(renderer, "prepare", None)
        encoded = getattr(renderer, "encoded", None)
        if prepare is None or encoded is None or encoded(prompt):
            return
        prompts = [prompt]
        for job in upcoming[: PRE_ENCODE_JOBS - 1]:
            try:
                p = self._preview(job, check_reference=False).prompt
            except Exception as exc:  # noqa: BLE001 - the job reports it again when it runs
                self.log(
                    f"  not encoded ahead: {job.name} ({type(exc).__name__}: {exc})", "warning"
                )
                continue
            if p is not None:
                prompts.append(p)
        texts = self._retry_after_tagger_offload("Prompt encoding", prepare, prompts)
        if len(prompts) > 1:
            self.log(f"  encoded the prompts of the next {len(prompts)} jobs ({texts} texts)")

    def _image_record(
        self, seed: int, context: dict[str, Any], check_result: dict[str, Any], t0: float
    ) -> ImageRecord:
        """Capture the renderer, prompt and QC metadata while this job owns the GPU."""
        aspect = context["aspect"]
        prompt: Prompt = context["prompt"]
        width, height = RENDER_SIZES[aspect]
        drawn = {
            **self.renderer.settings(),
            "width": width,
            "height": height,
            "tagger_keep_on_gpu": self.settings.render.tagger_keep_on_gpu,
        }
        model = self.renderer.model
        render = {**drawn, **_model_extras(self.renderer, prompt)}
        render.update({k: v for k, v in context.items() if k != "prompt"})
        render["seconds"] = round(self.clock() - t0, 2)
        return ImageRecord(
            prompt,
            model,
            aspect,
            context["sheet_version"],
            context["wording"],
            seed,
            json.dumps(drawn),
            json.dumps(render),
            json.dumps(check_result),
        )

    def _configure_renderer(self) -> None:
        """Apply this job's render settings before it prepares any prompts."""
        set_tiling = getattr(self.renderer, "set_vae_tiling", None)
        if set_tiling is not None:
            set_tiling(self.settings.render.vae_tiling)
        set_offload = getattr(self.renderer, "set_unet_cpu_offload", None)
        if set_offload is not None:
            set_offload(self.settings.render.unet_cpu_offload)
        set_cfg_skip = getattr(self.renderer, "set_sdxl_late_cfg_skip", None)
        if set_cfg_skip is not None:
            set_cfg_skip(self.settings.render.sdxl_late_cfg_skip)

    def _detail(
        self,
        winner: Candidate,
        prompt: Prompt,
        expect: qc.Expectation,
        reference: Reference | None,
        size: tuple[int, int],
        job: Job,
    ) -> tuple[Image, dict[str, Any]]:
        """The detail pass at the group's `detail_size`. Its result is checked again; a failure
        keeps the original."""
        t0 = self.clock()
        detailed = self._retry_after_tagger_offload(
            "Detail pass",
            self.renderer.detail,
            winner.image,
            prompt,
            winner.seed,
            reference,
            size=size,
        )
        self._require_running(job)
        tags = self.tagger([detailed])[0]
        result = qc.check(tags, expect, qc.head_top(detailed))
        info: dict[str, Any] = {
            **_detail_settings(self.renderer),
            "target": list(size),
            "used": result.passed,
            "seconds": round(self.clock() - t0, 2),
            "size": list(detailed.size),
            "check": result.to_json(tags),
        }
        return (detailed if result.passed else winner.image), info

    def _finish_failed(
        self,
        files: DrawFiles,
        publish: bool,
        job: Job,
        version: int,
        context: dict[str, Any] | None,
        candidates: list[Candidate],
        t0: float,
        gender: str,
        why: str | None = None,
    ) -> None:
        """Nothing passed: keep the best try for the review list; publish nothing."""
        best = max(candidates, key=lambda c: c.result.score, default=None)
        reasons = why or "; ".join(sorted({r for c in candidates for r in c.result.failures}))
        error = f"failed the quality check {MAX_ATTEMPTS} times: {reasons}" if not why else why
        meta, path = None, None
        if best is not None and context is not None:
            folder = master_dir(self.data_dir, self.career.key, job.unique_id)
            path = self._output_name(folder / f"v{version:03d}-rejected.png")
            meta = self._image_record(
                best.seed,
                context,
                {
                    "passed": False,
                    "attempts": MAX_ATTEMPTS,
                    "failures": reasons,
                    "candidates": [c.to_json() for c in candidates],
                },
                t0,
            )
        files.master(
            MasterRecord(
                job=job,
                career_id=self.career.id,
                career_key=self.career.key,
                version=version,
                status="failed",
                attempts=MAX_ATTEMPTS if candidates else 0,
                seconds=self.clock() - t0,
                message=f"to review: {error}",
                error=error[:500],
                master_path=path,
                image=meta,
                gender=gender,
                cutout=False,
                publish=publish,
            ),
            best.image if best is not None else None,
        )

    def _reference(
        self, job: Job, scale: float, folder: Path, version: int, gender: str
    ) -> tuple[Reference | None, dict[str, Any]]:
        """The player's current picture as a reference, and what to record about it.

        The face is cropped from the current master (`picture.face_box`) and kept next to the
        new picture as vNNN-reference.webp. The job is drawn without a reference, and the
        record says why, when the model takes none (Z-Image-Turbo), with no current picture
        or its file gone, or when the current picture shows another gender or was drawn by
        another model.
        """
        renderer = self.renderer
        adapter = self.image_model.reference and getattr(renderer, "reference_adapter", True)
        info: dict[str, Any] = {"scale": scale}
        row = None
        if adapter:
            info.update(_reference_settings(renderer))
            row = self.images.current_reference(job.unique_id)
        why = reference_problem(
            self.settings, row, gender=gender, renderer_model=renderer.model, adapter=adapter
        )
        if why is not None:
            self.log(f"  drawn without a reference: {why}")
            return None, {"used": False, "why": why, **info}
        assert row is not None
        master = self.data_dir / row["master_path"]
        from PIL import Image as PILImage

        with PILImage.open(master) as im:
            picture = im.convert("RGB")
        headshot = row["framing"] == "face"
        box = face_box(picture, headshot=headshot)
        crop = picture.crop(box)
        path = folder / f"v{version:03d}-reference.webp"
        relative = self._output_name(path)
        save_webp(self.data_dir / relative, crop)
        info.update(
            used=True,
            image_id=row["id"],
            version=row["version"],
            master=row["master_path"],
            box=list(box),
            crop=relative,
        )
        return Reference(f"{row['master_path']}|{box}", crop, scale), info


def _model_extras(renderer: Renderer, prompt: Prompt) -> dict[str, Any]:
    """The prompt's length as the model reads it: SDXL's 75-token chunks, or Z-Image-Turbo's
    tokens."""
    chunks = getattr(renderer, "prompt_chunks", None)
    if chunks:
        return {"prompt_chunks": chunks(prompt)}
    tokens = getattr(renderer, "prompt_tokens", None)
    return {"prompt_tokens": tokens(prompt)} if tokens else {}


def _detail_settings(renderer: Renderer) -> dict[str, Any]:
    fn = getattr(renderer, "detail_settings", None)
    return fn() if fn else {}


def _reference_settings(renderer: Renderer) -> dict[str, Any]:
    fn = getattr(renderer, "reference_settings", None)
    return fn() if fn else {}
