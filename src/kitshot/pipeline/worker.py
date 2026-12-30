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

import gc
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.kit_values import KitSource, KitTable
from kitshot.core.man_traits import ManSheet
from kitshot.core.planner import reference_scale
from kitshot.core.prompt import Prompt
from kitshot.core.records import HUMAN_MANAGER_JOB
from kitshot.core.settings_values import (
    ASPECTS,
    IMAGE_MODELS,
    MAN,
    MASKED_BACKGROUNDS,
    GroupSpec,
    Paths,
    Settings,
)
from kitshot.core.shoot import ResolvedShot
from kitshot.core.traits import CharacterSheet
from kitshot.core.wardrobe import Outfit
from kitshot.persistence import club_queries, encode_journal, jobs, masks
from kitshot.persistence.db import transaction, uses_database
from kitshot.persistence.image_store import (
    ImageStore,
    direct_encode_session,
    master_dir,
    reference_problem,
    save_webp,
)
from kitshot.persistence.jobs import JobGone, queued_jobs
from kitshot.persistence.sheet_store import load_man_sheet, load_sheet
from kitshot.pipeline.draw_candidates import (
    Candidate,
    CandidateImage,
    draw_candidate_rounds,
    handle_cleanup_error,
    run_detail_pass,
)
from kitshot.pipeline.draw_files import (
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
from kitshot.pipeline.portrait_setup import (
    Setup,
    _PreparedPortrait,
    _reference_settings,
    build_image_record,
    prepare_portrait,
    preview_sheets,
    setup_portrait,
)
from kitshot.pipeline.publish import PublishReport, publish_pack
from kitshot.pipeline.reclassification import reconcile_stored_selections
from kitshot.platform.fm_paths import require_outside_fm
from kitshot.platform.memory import release_free_memory
from kitshot.platform.pipes import wait_result
from kitshot.render import quality_checks as qc
from kitshot.render.framing import CoarseMasker, Framing, analyze, create_coarse_masker
from kitshot.render.gpu import is_cuda_oom, is_fatal
from kitshot.render.picture import aspect_box, crop_to_aspect, face_box, mirror
from kitshot.render.renderer import Reference, Renderer, Tagger
from kitshot.runtime.contracts import LogFn, print_line
from kitshot.runtime.locks import fm_running, gpu_lock, worker_lock

MAX_ATTEMPTS = 3
PRE_ENCODE_JOBS = 32
"""How many jobs' prompts one trip of the text encoders encodes: the job about to run and
the next ones in the queue (`Renderer.prepare`, `prompt_cache`)."""

if TYPE_CHECKING:
    from PIL.Image import Image

    from kitshot.runtime.companion_rpc import RemoteCompanion


@contextmanager
def _on_run_exit(action: Callable[[BaseException | None], None]) -> Iterator[None]:
    """Run a finalizer, preserving the first failure unless cleanup discovers a GPU fault."""
    try:
        yield
    except BaseException as original:
        try:
            action(original)
        except Exception as secondary:  # noqa: BLE001 - retain both failures
            handle_cleanup_error(original, secondary)
        raise
    else:
        action(None)


class PostCommitError(RuntimeError):
    """GPU cleanup or mask processing failed after the portrait outcome was committed."""

    def __init__(self, outcome: JobOutcome, cause: Exception) -> None:
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.outcome = outcome


@dataclass(frozen=True, slots=True)
class Preview:
    job: Job
    sheet: CharacterSheet
    wording: str | None
    kit: str
    kit_source: KitSource
    pose: str
    prompt: Prompt | None
    model_key: str
    reference_scale: float | None = None
    """The strength of the reference picture this job would use, None for none."""
    man: ManSheet | None = None
    """The men's sheet when this job would draw a man."""
    shot: ResolvedShot | None = None


@dataclass
class RunSummary:
    done: list[JobOutcome] = field(default_factory=list)
    failed: list[JobOutcome] = field(default_factory=list)
    stopped: str | None = None
    publish: PublishReport | None = None
    publish_pending: str | None = None


def _default_content_check(_settings: Settings, _job: Job) -> bool:
    """Enforce content checks for every portrait by default."""
    return True


def _default_execution_mode(_settings: Settings, _job: Job) -> Literal["normal", "reduced"]:
    return "normal"


class Worker:
    def __init__(
        self,
        conn: sqlite3.Connection,
        settings: Settings,
        kits: KitTable | Callable[[Paths], KitTable],
        career: Career,
        *,
        renderer_factory: Callable[[str], Renderer],
        tagger_factory: Callable[[], Tagger],
        fm_check: Callable[[], bool | None] = fm_running,
        log: LogFn = print_line,
        clock: Callable[[], float] = time.perf_counter,
        read_settings: Callable[[], Settings] | None = None,
        models_ready: Callable[[str], bool] | None = None,
        mask_processor: MaskProcessor | None = None,
        content_check_for: Callable[[Settings, Job], bool] = _default_content_check,
        execution_mode_for: Callable[[Settings, Job], Literal["normal", "reduced"]] = (
            _default_execution_mode
        ),
        reduced_retry: Callable[[Job], bool] | None = None,
    ) -> None:
        self.conn = conn
        self._coarse_masker: CoarseMasker | None = None
        self._custom_mask_processor = mask_processor is not None
        self.cutouts = mask_processor if mask_processor is not None else MaskProcessor()
        self.settings = settings
        self._read_settings = read_settings
        self._models_ready = models_ready
        self._content_check_for = content_check_for
        self._execution_mode_for = execution_mode_for
        self._reduced_retry = reduced_retry
        self._master_handoff_started = False
        self._tagger_retry_used = False
        self._bounded_tagger_retry = False
        self._execution_mode: Literal["normal", "reduced"] = "normal"
        self._read_kits = kits if callable(kits) else None
        self._kits = None if callable(kits) else kits
        self.career = career
        self._renderer_factory = renderer_factory
        self._tagger_factory = tagger_factory
        self._renderer: Renderer | None = None
        self._renderer_model: str | None = None
        """The registry key the resident renderer was built for."""
        self._tagger: Tagger | None = None
        # After a render OOM, park the tagger between checks until the renderer reloads.
        self._tagger_residency_oom = False
        self.fm_check = fm_check
        self.log = log
        self.clock = clock
        self.data_dir = settings.paths.data_dir

    def refresh_kits(self) -> KitTable:
        """Pin the current table for a prompt, its lookahead and the saved kit signature."""
        if self._read_kits is not None:
            self._kits = self._read_kits(self.settings.paths)
        assert self._kits is not None
        return self._kits

    @property
    def kits(self) -> KitTable:
        return self._kits if self._kits is not None else self.refresh_kits()

    @property
    def images(self) -> ImageStore:
        """Use the current career when the service reuses this worker's loaded models."""
        return ImageStore(self.conn, self.data_dir, self.career)

    def _output_name(self, path: Path) -> str:
        relative = self.images.rel(path)
        checked = master_output_path(self.data_dir, relative)
        require_outside_fm(self.settings.paths.fm_user_dir, checked)
        if path.parent.name.endswith("-candidates"):
            staged = encode_journal.candidate_staging_path(self.data_dir, relative)
            require_outside_fm(self.settings.paths.fm_user_dir, staged)
        return relative

    @property
    def resident_model(self) -> str | None:
        """Registry key of the loaded renderer, without loading a model."""
        return self._renderer_model

    @property
    def renderer(self) -> Renderer:
        """Explicit access to the Players renderer for callers outside a draw."""
        return self.renderer_for(self.settings.style.model)

    def renderer_for(self, model_key: str) -> Renderer:
        """Reuse this draw's renderer or free the old model before constructing its replacement."""
        if self._renderer is not None and self._renderer_model != model_key:
            self.offload_tagger()
            old, self._renderer, self._renderer_model = self._renderer, None, None
            self.log(f"The image model is now {model_key}: unloading {old.model}.")
            self._close(old, propagate_fatal=True)
            del old
            release_free_memory()
        if self._renderer is None:
            t0 = self.clock()
            self.log("Loading the image model...")
            self._renderer = self._renderer_factory(model_key)
            self._renderer_model = model_key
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
            set_keep(keep and not self._tagger_residency_oom and self._execution_mode == "normal")

    def _retry_after_tagger_offload[T, **P](
        self, stage: str, operation: Callable[P, T], /, *args: P.args, **kwargs: P.kwargs
    ) -> T:
        """Retry the same operation once if offloading the resident tagger can free VRAM."""
        try:
            return operation(*args, **kwargs)
        except RuntimeError as exc:
            if (
                (self._bounded_tagger_retry and self._tagger_retry_used)
                or not getattr(self._tagger, "gpu_resident", False)
                or not is_cuda_oom(exc)
                or is_fatal(exc)
                or getattr(self._renderer, "_placement_failed", False)
            ):
                raise
        # Leave the failed call's traceback and its tensors behind before reclaiming VRAM.
        self._tagger_retry_used = True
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

    def unload(self, *, faulted: bool = False, propagate_fatal: bool = False) -> bool:
        """Free the GPU: drop the model and the tagger; they load again on the next job.

        Returns whether anything was loaded. Models are let go of first,
        so a `close` that fails (after a CUDA fault every GPU call does) cannot leave a
        closed model behind for the next job. A caller preparing another draw can request
        propagation of fatal cleanup faults.
        """
        self.cutouts.unload()
        self._coarse_masker = None
        models = (self._renderer, self._tagger)
        self._renderer = self._tagger = self._renderer_model = None
        if not faulted:  # Closing a model can issue CUDA calls on a dead context.
            for model in models:
                self._close(model, propagate_fatal=propagate_fatal)
        release_free_memory()
        return any(m is not None for m in models)

    def _close(
        self,
        model: object,
        *,
        original: BaseException | None = None,
        propagate_fatal: bool = False,
    ) -> None:
        """Free a discarded model. During error recovery, propagate a new fatal GPU fault."""
        close = getattr(model, "close", None)
        if close is None:
            return
        try:
            close()
        except Exception as exc:
            self.log(f"  could not free the GPU cleanly: {type(exc).__name__}: {exc}", "warning")
            if original is not None:
                handle_cleanup_error(original, exc)
            if propagate_fatal and is_fatal(exc):
                raise

    def runnable(self, f: JobFilter, *, limit: int | None = None) -> list[Job]:
        """Queued jobs that match the filter, in queue order."""
        return queued_jobs(
            self.conn,
            self.career.id,
            f,
            limit=limit,
            role_models=self.settings.style.role_models(),
            resident_model=self.resident_model,
        )

    def runnable_companion(self, companion: RemoteCompanion, f: JobFilter, limit: int) -> list[Job]:
        """Ask the claim owner for the same selection, excluding people it still holds."""
        return companion.runnable(
            self.career.id,
            f,
            limit,
            role_models=self.settings.style.role_models(),
            resident_model=self.resident_model,
        )

    def missing_models(self) -> tuple[str, ...]:
        """Check each distinct configured model once, including roles with disabled targets."""
        check = self._models_ready
        if check is None:
            return ()
        from kitshot.setup.models import CacheInspectionError

        try:
            return tuple(key for key in self.settings.style.active_models() if not check(key))
        except CacheInspectionError:
            raise
        except Exception as exc:
            raise CacheInspectionError(str(exc)) from exc

    def reference_scale(self, job: Job) -> float | None:
        """The reference strength for a job, judged where the player is now (spec section 5)."""
        if job.drafts is not None:
            return None
        return reference_scale(job.kind, job.at_my_club, self.settings.reference)

    def preview(self, f: JobFilter, limit: int | None = None) -> list[Preview]:
        """What the next jobs would draw, without a GPU and without storing anything.

        A player with no sheet yet is shown with the sheet they would get.
        """
        if limit is not None and limit < 0:
            # Preserve the earlier Python slice for callers that omit the last N jobs.
            limit = max(0, sum(jobs.queued_counts(self.conn, self.career.id, f).values()) + limit)
        ready = self.runnable(f, limit=limit)
        if ready:
            self.refresh_kits()
        return [self._preview(job) for job in ready]

    def _preview(self, job: Job, *, check_reference: bool = True) -> Preview:
        """What one queued job would draw; reads only."""
        gender = job.portrait_gender(self.settings.style)
        version, sheet, man = preview_sheets(
            self.conn, self.career, job, self.settings, include_man=gender == MAN
        )
        portrait = self._prepare_portrait(replace(job, traits_version=version), sheet, man, gender)
        setup = portrait.setup
        scale = self.reference_scale(job) if check_reference else None
        if scale is not None:
            renderer = self._renderer if self.resident_model == portrait.model_key else None
            if reference_problem(
                self.settings,
                self.images.current_reference(job.unique_id),
                gender=gender,
                model_key=portrait.model_key,
                renderer_model=renderer.model if renderer is not None else None,
                adapter=getattr(renderer, "reference_adapter", True),
            ):
                scale = None
        return Preview(
            job,
            portrait.sheet,
            portrait.wording,
            setup.wear.describe(),
            setup.kit_source,
            f"{portrait.pose_text()}, {portrait.backdrop_text()} backdrop",
            portrait.prompt,
            portrait.model_key,
            scale,
            portrait.man,
            setup.shot,
        )

    def requeue_stale(self) -> int:
        """Jobs left 'running' by a worker that died go back to the queue, in any career.

        Called while holding the worker lock, so no other worker can be running them.
        """
        stale = jobs.requeue_stale(self.conn)
        with transaction(self.conn):
            settings = self._read_settings() if self._read_settings else self.settings
            reconcile_stored_selections(self.conn, settings)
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
        with (
            worker_lock(self.data_dir),
            gpu_lock(self.data_dir),
            endpoint as cpu,
            (
                direct_encode_session(self.data_dir, self.settings.paths.fm_user_dir, self.conn)
                if cpu is None
                else nullcontext()
            ),
        ):
            if cpu is None:  # The inline worker owns claim and mask recovery itself.
                masks.recover(self.conn)
                stale = self.requeue_stale()
                if stale:
                    self.log(f"Put {stale} interrupted job(s) back in the queue.")
            summary = RunSummary()
            results = BatchResults(self, cpu, publish, summary=summary)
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
                    completed = len(summary.done) + len(summary.failed)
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
                        else self.runnable_companion(cpu, f, batch)
                    )
                    if not ready:
                        if pending and cpu is not None:
                            self.offload_tagger()
                            # A finalizing master may enqueue a new kit job before its mask is done.
                            wait_result(cpu.ticket_released())
                            continue
                        break
                    try:
                        missing = self.missing_models()
                    except OSError as exc:
                        self.unload()
                        summary.stopped = (
                            f"Cannot inspect model cache: {exc}. Check the model folder and retry."
                        )
                        break
                    if missing:
                        self.unload()
                        summary.stopped = (
                            f"Models {', '.join(missing)} are not downloaded yet. "
                            "Use the Dashboard or run `kitshot models --download`."
                        )
                        break
                    if not generate_now and not self.settings.schedule.generate_while_fm_running:
                        running = self.fm_check()
                        if running is None:
                            summary.stopped = (
                                "cannot tell whether FM27 is running (tasklist.exe failed); "
                                "close it and pass --now to generate anyway"
                            )
                            break
                        if running:
                            summary.stopped = "FM27 is running; close it first (the queue is kept)"
                            break
                    job = ready[0]
                    self.refresh_kits()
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
                            f"[{admitted}/{total}] {job.name} ({job.unique_id}), "
                            f"{'season outfit' if job.season_outfit else job.kind} {job.group}"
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
        return summary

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
        self.refresh_kits()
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
                handle_cleanup_error(exc, offload_error)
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
            self._execution_mode = self._execution_mode_for(self.settings, job)
            self._master_handoff_started = False
            self._tagger_retry_used = False
            self._bounded_tagger_retry = job.portrait_model(self.settings.style) == "zimage_turbo"
            if self._execution_mode == "reduced" or not self.settings.render.tagger_keep_on_gpu:
                self.set_tagger_residency(False)
            try:
                self._run_job(job, upcoming, files, publish, remote_writers=remote_writers)
                return
            except RuntimeError as exc:
                if (
                    self._master_handoff_started
                    or self._reduced_retry is None
                    or job.portrait_model(self.settings.style) != "zimage_turbo"
                    or not is_cuda_oom(exc)
                    or is_fatal(exc)
                    or not self._reduced_retry(job)
                ):
                    raise
            # Candidate writers have settled and the failed call's tensors are released.
            # Keep the durable claim and sheet, including the original deterministic seeds.
            self._execution_mode = "reduced"
            if getattr(self._renderer, "_placement_failed", False):
                self._renderer = self._renderer_model = None
            gc.collect()
            release_free_memory()
            self.log("Z-Image ran out of VRAM. Retrying this job in reduced mode.", "warning")
            self.offload_tagger()
            self._require_running(job)
            self._run_job(job, upcoming, files, publish, remote_writers=remote_writers)
        except BaseException as exc:
            # A failed placement restoration closes the renderer inside Z-Image.
            if getattr(self._renderer, "_placement_failed", False):
                self._renderer = self._renderer_model = None
            tagger, self._tagger = self._tagger, None
            if not is_fatal(exc):
                self._close(tagger, original=exc)
            raise
        finally:
            self._execution_mode = "normal"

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
            return current.picture.background in MASKED_BACKGROUNDS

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
        if job.reserved_portrait_version is None:
            raise RuntimeError(f"job {job.id}'s portrait version has not been reserved")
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
        if (
            self.settings.picture.background == "gunzo"
            and portrait.model_key == "zimage_turbo"
            and not (job.staff and job.staff_job == HUMAN_MANAGER_JOB)
        ):
            if portrait.prompt_mode == "studio":
                self.log(
                    "BiRefNet unavailable; using standard studio prompts for Classic Gunzo.",
                    "warning",
                )
            elif self._coarse_masker is None:
                try:
                    self._coarse_masker = create_coarse_masker()
                except (FileNotFoundError, ImportError):
                    self.log(
                        "BiRefNet unavailable; using standard studio prompts for Classic Gunzo.",
                        "warning",
                    )
                    portrait = self._prepare_portrait(job, sheet, man, gender, birefnet_ready=False)
        version, wording, prompt = portrait.version, portrait.wording, portrait.prompt
        if wording is None or prompt is None:
            self._finish_failed(
                files, publish, job, version, None, [], t0, portrait.gender, "age unknown"
            )
            return
        setup = portrait.setup
        sheet, man = portrait.sheet, portrait.man
        wear = setup.wear
        model_key = portrait.model_key
        model = IMAGE_MODELS[model_key]
        enforce_content = self._content_check_for(self.settings, job)
        if portrait.appearance_prompt is not None:
            # The studio owns the face. Scoring against the old sheet would still
            # favour the old hair or beard when the user replaces or clears it.
            expect = qc.Expectation(
                rank=wear.rank_tags(),
                man=gender == MAN,
                one_boy_counts=gender != MAN and model.photo,
                enforce_content=enforce_content,
            )
        elif man is not None and job.age is not None:  # a man has a prompt only with his age
            expect = qc.man_expectation(
                man,
                job.age,
                wear,
                shot=setup.shot,
                photo=model.photo,
                enforce_content=enforce_content,
            )
        else:
            expect = qc.expectation(
                sheet,
                wear,
                portrait.my_club,
                framing=self.settings.style.framing,
                photo=model.photo,
                shot=setup.shot,
                enforce_content=enforce_content,
            )
        renderer = self.renderer_for(model_key)
        self._configure_renderer(renderer)
        self._require_running(job)
        self._pre_encode(renderer, model_key, prompt, upcoming)

        folder = master_dir(self.data_dir, self.career.key, job.unique_id)
        reference, reference_info = None, None
        scale = self.reference_scale(job)
        if scale is not None:
            self._require_running(job)
            reference, reference_info = self._retry_after_tagger_offload(
                "Reference preparation",
                self._reference,
                job,
                scale,
                folder,
                version,
                gender,
                renderer=renderer,
                model_key=model_key,
            )
        cand_dir = folder / f"v{version:03d}-candidates"
        first_seed = None
        if job.drafts and job.kind == "redraw":
            # Keep Current Face anchors one draft to the chosen candidate, including a
            # restored alternate. Other drafts and retries still use fresh seeds.
            active_image = self.images.current_reference(job.unique_id)
            if active_image is not None:
                first_seed = active_image["seed"]
        # The shape of pictures drawn from now on (Phase 16g); the picture keeps it.
        aspect = self.settings.picture.aspect
        analyze_framing = None
        if portrait.prompt_mode != "studio":
            masker = self._coarse_masker
            assert masker is not None

            def analyze_framing(image: Image) -> Framing:
                # Candidate files have the requested aspect and are saved unmirrored.
                master = crop_to_aspect(image, ASPECTS[aspect])
                return analyze(masker(master), master.size)

        candidates, selected, tagger_name = draw_candidate_rounds(
            job=job,
            sheet=sheet,
            version=version,
            group=group,
            prompt=prompt,
            expect=expect,
            reference=reference,
            first_seed=first_seed,
            cand_dir=cand_dir,
            aspect=aspect,
            files=files,
            remote_writers=remote_writers,
            max_attempts=MAX_ATTEMPTS,
            require_running=self._require_running,
            render_candidate=lambda p, seed, ref, size: self._retry_after_tagger_offload(
                "Candidate render", renderer.render, p, seed, ref, size=size
            ),
            output_name=self._output_name,
            get_tagger=lambda: self.tagger,
            offload_tagger=self.offload_tagger,
            log=self.log,
            analyze_framing=analyze_framing,
            match_photo=portrait.prompt_mode == "match",
        )

        shoot = setup.shoot.context() if setup.shoot else None
        if shoot is not None and not setup.pose:
            shoot.update(arms=None, angle=None)
        if shoot is not None and portrait.prompt_mode == "match":
            shoot["backdrop"] = portrait.backdrop_text()
        context = {
            **portrait.render_context(self.settings, job),
            "wording": wording,
            "framing": self.settings.style.framing,
            "pose": portrait.pose_text(),
            "kit": wear.describe(),
            "kit_known": setup.kit_source != "fallback",
            "kit_source": setup.kit_source,
            "kit_signature": self.kits.signature_for(
                job.target_club_id, job.goalkeeper and not job.staff and not job.media_role
            ),
            "backdrop": portrait.backdrop_text(),
            "shoot": shoot,
            "goalkeeper": job.goalkeeper,
            "staff": job.staff,
            "media": job.media_role,
            "outfit": wear.look if isinstance(wear, Outfit) else None,
            "qc_content_enforced": enforce_content,
            "my_club": job.at_my_club,
            "sheet_version": sheet_version,
            "man_sheet": man.describe() if man is not None else None,
            "reference": reference_info,
            "prompt": prompt,
            "aspect": aspect,
        }
        if portrait.appearance_prompt is not None:
            context.update(
                appearance_prompt=portrait.appearance_prompt,
                outfit_prompt=portrait.outfit_prompt,
                gender=gender,
            )
            if portrait.outfit_prompt:
                context["studio_prompt"] = portrait.outfit_prompt
        if job.season_outfit and isinstance(wear, Outfit):
            context.update(season_outfit=True, outfit_tone=wear.tone)
        if selected is None or not selected.candidate.result.passed:
            self._require_running(job)
            self._finish_failed(
                files,
                publish,
                job,
                version,
                context,
                candidates,
                t0,
                portrait.gender,
                selected=selected,
                renderer=renderer,
            )
            return

        winner = selected.candidate
        final, detail_info = selected.image, None
        detail_size = group.detail_size(aspect)
        if detail_size is not None:
            self._require_running(job)
            final, detail_info = self._detail(
                renderer,
                selected,
                prompt,
                expect,
                reference,
                detail_size,
                job,
                analyze_framing,
                portrait.prompt_mode == "match",
            )
        if winner.framing is not None:
            crop = (
                detail_info["crop_box"]
                if detail_info is not None and detail_info["used"]
                else winner.framing.crop_box
            )
            if crop is not None and context["mirrored"]:
                # A manual candidate pick uses the unmirrored candidate crop. The automatic
                # master flips the original before its aspect crop, including odd side margins.
                x0, y0, x1, y1 = crop
                left, _, right, _ = aspect_box(*final.size, ASPECTS[aspect])
                width, side = right - left, x1 - x0
                x = max(0, min(width - side, final.width - 2 * left - x1))
                crop = (x, y0, x + side, y1)
            context["crop_box"] = crop
        if context["mirrored"]:
            # Once, on the chosen picture: the master, its cutout mask and the pack agree.
            final = mirror(final)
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
            f"v{version} {wording}, {wear.describe()}, {portrait.pose_text()}, "
            f"{portrait.backdrop_text()} backdrop: {passed}/{len(candidates)} passed, "
            f"chose seed {winner.seed} (score {winner.result.score:.2f}){detail_note}"
            f"{reference_note}"
        )
        meta = self._image_record(
            renderer, winner.seed, {"detail": detail_info, **context}, check_result, t0
        )
        self._master_handoff_started = True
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
                cutout=self.settings.picture.background in MASKED_BACKGROUNDS,
                publish=publish,
            ),
            final,
        )

    def _prepare_portrait(
        self,
        job: Job,
        sheet: CharacterSheet,
        man: ManSheet | None,
        gender: str,
        *,
        birefnet_ready: bool | None = None,
    ) -> _PreparedPortrait:
        studio = None
        if job.staff and job.staff_job == HUMAN_MANAGER_JOB:
            studio = club_queries.studio_settings(self.conn, self.career.id, job.unique_id)
        if (
            birefnet_ready is None
            and self.settings.picture.background == "gunzo"
            and job.portrait_model(self.settings.style) == "zimage_turbo"
            and not (job.staff and job.staff_job == HUMAN_MANAGER_JOB)
        ):
            birefnet_ready = self.cutouts.ready()
        return prepare_portrait(
            self.settings,
            self.kits,
            self.career,
            self.images,
            job,
            sheet,
            man,
            gender,
            studio=studio,
            birefnet_ready=birefnet_ready,
        )

    def _setup(
        self, job: Job, sheet: CharacterSheet, version: int, man: ManSheet | None = None
    ) -> Setup:
        return setup_portrait(self.settings, self.kits, self.career, job, sheet, version, man)

    def _pre_encode(
        self, renderer: Renderer, model_key: str, prompt: Prompt, upcoming: Sequence[Job]
    ) -> None:
        """Encode this job's prompt and the next jobs' in one trip of the text encoders.

        Only when this job's prompt is not encoded yet: so once per PRE_ENCODE_JOBS jobs, or
        for a job queued after the last trip. The next jobs' prompts are the ones `preview`
        shows, which the jobs draw unless something changes first; a prompt that changed is
        encoded when its job draws it. A renderer without `prepare` encodes as it draws.
        """
        prepare = getattr(renderer, "prepare", None)
        encoded = getattr(renderer, "encoded", None)
        if prepare is None or encoded is None or encoded(prompt):
            return
        prompts = [prompt]
        style = self.settings.style
        compatible = (job for job in upcoming if job.portrait_model(style) == model_key)
        for job in islice(compatible, PRE_ENCODE_JOBS - 1):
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
        self,
        renderer: Renderer,
        seed: int,
        context: dict[str, Any],
        check_result: dict[str, Any],
        t0: float,
    ) -> ImageRecord:
        return build_image_record(
            renderer, self.settings, seed, context, check_result, self.clock() - t0
        )

    def _configure_renderer(self, renderer: Renderer) -> None:
        """Apply this job's render settings before it prepares any prompts."""
        set_mode = getattr(renderer, "set_execution_mode", None)
        if set_mode is not None:
            set_mode(self._execution_mode)
        set_tiling = getattr(renderer, "set_vae_tiling", None)
        if set_tiling is not None:
            set_tiling(self.settings.render.vae_tiling)
        set_offload = getattr(renderer, "set_unet_cpu_offload", None)
        if set_offload is not None:
            set_offload(self.settings.render.unet_cpu_offload)
        set_cfg_skip = getattr(renderer, "set_sdxl_late_cfg_skip", None)
        if set_cfg_skip is not None:
            set_cfg_skip(self.settings.render.sdxl_late_cfg_skip)

    def _detail(
        self,
        renderer: Renderer,
        winner: CandidateImage,
        prompt: Prompt,
        expect: qc.Expectation,
        reference: Reference | None,
        size: tuple[int, int],
        job: Job,
        analyze_framing: Callable[[Image], Framing] | None = None,
        match_photo: bool = True,
    ) -> tuple[Image, dict[str, Any]]:
        return run_detail_pass(
            winner=winner,
            prompt=prompt,
            expect=expect,
            reference=reference,
            size=size,
            job=job,
            renderer=renderer,
            render_detail=lambda im, p, seed, ref, sz: self._retry_after_tagger_offload(
                "Detail pass", renderer.detail, im, p, seed, ref, size=sz
            ),
            require_running=self._require_running,
            get_tagger=lambda: self.tagger,
            clock=self.clock,
            analyze_framing=analyze_framing,
            match_photo=match_photo,
        )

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
        *,
        selected: CandidateImage | None = None,
        renderer: Renderer | None = None,
    ) -> None:
        """Nothing passed: keep the best try for the review list; publish nothing."""
        reasons = why or "; ".join(sorted({r for c in candidates for r in c.result.failures}))
        error = f"failed the quality check {MAX_ATTEMPTS} times: {reasons}" if not why else why
        meta, path = None, None
        if selected is not None and context is not None:
            assert renderer is not None
            folder = master_dir(self.data_dir, self.career.key, job.unique_id)
            path = self._output_name(folder / f"v{version:03d}-rejected.png")
            meta = self._image_record(
                renderer,
                selected.candidate.seed,
                context,
                {
                    "passed": False,
                    "attempts": MAX_ATTEMPTS,
                    "failures": reasons,
                    "candidates": [c.to_json() for c in candidates],
                },
                t0,
            )
        self._master_handoff_started = True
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
            selected.image if selected is not None else None,
        )

    def _reference(
        self,
        job: Job,
        scale: float,
        folder: Path,
        version: int,
        gender: str,
        *,
        renderer: Renderer,
        model_key: str,
    ) -> tuple[Reference | None, dict[str, Any]]:
        """The player's current picture as a reference, and what to record about it.

        The face is cropped from the current master (`picture.face_box`) and kept next to the
        new picture as vNNN-reference.webp. The job is drawn without a reference, and the
        record says why, when the model takes none (Z-Image-Turbo), with no current picture
        or its file gone, or when the current picture shows another gender or was drawn by
        another model.
        """
        adapter = IMAGE_MODELS[model_key].reference and getattr(renderer, "reference_adapter", True)
        info: dict[str, Any] = {"scale": scale}
        row = None
        if adapter:
            info.update(_reference_settings(renderer))
            row = self.images.current_reference(job.unique_id)
        why = reference_problem(
            self.settings,
            row,
            gender=gender,
            model_key=model_key,
            renderer_model=renderer.model,
            adapter=adapter,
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
        with encode_journal.generated_output(self.data_dir):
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
