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

import os
import sqlite3
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.core.age import age_wording
from kitshot.core.domain import FinishedStatus
from kitshot.core.job_records import Career, Job, JobFilter
from kitshot.core.kit_values import Kit, KitSource, KitTable
from kitshot.core.man_traits import ManSheet
from kitshot.core.planner import reference_scale
from kitshot.core.prompt import Prompt, Wear
from kitshot.core.records import is_first_team_manager
from kitshot.core.settings_values import (
    ASPECTS,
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
from kitshot.persistence.db import transaction
from kitshot.persistence.image_store import ImageStore, master_dir, reference_problem
from kitshot.persistence.jobs import JobGone, queued_jobs
from kitshot.persistence.sheet_store import (
    load_man_sheet,
    load_sheet,
    next_sheet_version,
    select_sheet,
)
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.publish import PublishReport, publish_pack
from kitshot.pipeline.reclassification import (
    classify_and_plan,
    reconcile_facepacks,
    reconcile_human_managers,
)
from kitshot.platform import platform_info, procs
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.memory import release_free_memory
from kitshot.render import quality_checks as qc
from kitshot.render.gpu import is_cuda_oom, is_fatal
from kitshot.render.picture import crop_to_aspect, face_box
from kitshot.render.renderer import Reference, Renderer, Tagger
from kitshot.runtime.contracts import LogFn, print_line

MAX_ATTEMPTS = 3
PRE_ENCODE_JOBS = 32
"""How many jobs' prompts one trip of the text encoders encodes: the job about to run and
the next ones in the queue (`Renderer.prepare`, `prompt_cache`)."""

if TYPE_CHECKING:
    from PIL.Image import Image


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
def worker_lock(data_dir: Path) -> Iterator[None]:
    """One worker at a time: two would fight over the GPU and the same jobs."""
    try:
        with file_lock(data_dir / "worker.lock", blocking=False):
            yield
    except LockBusy as exc:
        raise WorkerBusy("another Kitshot worker is running") from exc


def _handle_cleanup_error(original: BaseException, cleanup: Exception) -> None:
    """Surface a newly discovered dead CUDA context so the worker stops drawing."""
    if not is_fatal(original) and is_fatal(cleanup):
        cleanup.add_note(f"Worker failed before cleanup: {type(original).__name__}: {original}")
        raise cleanup
    original.add_note(f"Worker cleanup also failed: {type(cleanup).__name__}: {cleanup}")


@contextmanager
def _on_run_exit(action: Callable[[], None]) -> Iterator[None]:
    """Run a finalizer, preserving the first failure unless cleanup discovers a GPU fault."""
    try:
        yield
    except BaseException as original:
        try:
            action()
        except Exception as secondary:  # noqa: BLE001 - retain both failures
            _handle_cleanup_error(original, secondary)
        raise
    else:
        action()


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


@dataclass(frozen=True, slots=True)
class JobOutcome:
    job: Job
    status: FinishedStatus
    image_id: int
    version: int
    seconds: float
    message: str
    mask_queued: bool = False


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
        return self._renderer is not None or self._tagger is not None or self.cutouts.loaded

    def unload(self) -> bool:
        """Free the GPU: drop the model and the tagger; they load again on the next job.

        Returns whether anything was loaded. Never raises: the models are let go of first,
        so a `close` that fails (after a CUDA fault every GPU call does) cannot leave a
        closed model behind for the next job.
        """
        had_cutout = self.cutouts.loaded
        self.cutouts.unload()
        models = (self._renderer, self._tagger)
        self._renderer = self._tagger = self._renderer_model = None
        for model in models:
            self._close(model)
        release_free_memory()
        return had_cutout or any(m is not None for m in models)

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
        masks.recover(self.conn)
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
    ) -> RunSummary:
        summary = RunSummary()

        def publish_completed() -> None:
            if publish:
                summary.publish = self.publish()

        with worker_lock(self.data_dir):
            stale = self.requeue_stale()
            if stale:
                self.log(f"Put {stale} interrupted job(s) back in the queue.")
            total = sum(jobs.queued_counts(self.conn, self.career.id, f).values())
            if limit is not None:
                total = min(total, limit)
            with (
                _on_run_exit(publish_completed),
                _on_run_exit(lambda: self.set_tagger_residency(False)),
            ):
                while limit is None or len(summary.done) + len(summary.failed) < limit:
                    n = len(summary.done) + len(summary.failed) + 1
                    batch = (
                        PRE_ENCODE_JOBS if limit is None else min(PRE_ENCODE_JOBS, limit - n + 1)
                    )
                    ready = self.runnable(f, limit=batch)
                    if not ready:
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
                    total = max(total, n)
                    self.log(f"[{n}/{total}] {job.name} ({job.unique_id}), {job.kind} {job.group}")
                    try:
                        outcome = self.run_job(job, ready[1:])
                    except JobGone:
                        continue
                    (summary.done if outcome.status == "done" else summary.failed).append(outcome)
                    self.log(
                        f"  {outcome.message} ({outcome.seconds:.1f} s)",
                        "info" if outcome.status == "done" else "warning",
                    )
        return summary

    def publish(self) -> PublishReport:
        """Publish this career's pictures; FM27 is shown them only if it is the active career."""
        return publish_pack(
            self.conn,
            self.settings,
            self.career.id,
            self.career.key,
            read_settings=self._read_settings,
        )

    def run_job(
        self, job: Job, upcoming: Sequence[Job] = (), *, offload_when_idle: bool = True
    ) -> JobOutcome:
        """Run one job. `upcoming` are the queued jobs expected next, in order: when this
        job's prompt is not encoded yet, theirs are encoded in the same trip. The service
        defers idle offload until it has recorded and published the outcome."""
        job = jobs.claim(self.conn, self.career.id, job)
        try:
            if not self.settings.render.tagger_keep_on_gpu:
                self.set_tagger_residency(False)
            result = self._run_job(job, upcoming)
        except BaseException as exc:
            # Interrupted, out of memory, model failure: the job is redone next time.
            jobs.release(self.conn, job.id, f"interrupted: {type(exc).__name__}: {exc}"[:500])
            tagger, self._tagger = self._tagger, None
            self._close(tagger, original=exc)
            raise
        try:
            if result.mask_queued or (offload_when_idle and not upcoming):
                self.offload_tagger()
            if result.mask_queued:
                task = masks.claim(self.conn, self.career.id, image_id=result.image_id)
                if task:
                    self.process_mask(task)
        except Exception as exc:
            raise PostCommitError(result, exc) from exc
        return result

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

    def process_mask(self, task: masks.Task) -> None:
        def publishing_cutouts() -> bool:
            current = self._read_settings() if self._read_settings else self.settings
            return current.picture.background == "cutout"

        self.cutouts.process(
            self.conn, self.career.id, self.data_dir, task, publishing_cutouts, self.log
        )

    def _group(self, group: str) -> GroupSpec:
        return getattr(self.settings.groups, group)

    def _run_job(self, job: Job, upcoming: Sequence[Job] = ()) -> JobOutcome:
        t0 = self.clock()
        group = self._group(job.group)
        sheet_version, sheet = jobs.allocate_sheet(
            self.conn, self.career, job, self.settings.body, self.settings.personality.weight
        )
        man = None
        gender = job.portrait_gender(self.settings.style)
        if gender == MAN:
            man = jobs.allocate_man_sheet(
                self.conn, self.career, job, sheet_version, self.settings.personality.weight
            )
        portrait = self._prepare_portrait(job, sheet, man, gender)
        version, wording, prompt = portrait.version, portrait.wording, portrait.prompt
        if wording is None or prompt is None:
            return self._finish_failed(job, version, None, [], t0, "age unknown", portrait.gender)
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
        self._pre_encode(prompt, upcoming)

        folder = master_dir(self.data_dir, self.career.key, job.unique_id)
        reference, reference_info = None, None
        scale = self.reference_scale(job)
        if scale is not None:
            reference, reference_info = self._retry_after_tagger_offload(
                "Reference preparation", self._reference, job, scale, folder, version, gender
            )
        cand_dir = folder / f"v{version:03d}-candidates"
        candidates: list[Candidate] = []
        winner: Candidate | None = None
        # The shape of pictures drawn from now on (Phase 16g); the picture keeps it.
        aspect = self.settings.picture.aspect
        ratio, size = ASPECTS[aspect], RENDER_SIZES[aspect]
        for attempt in range(MAX_ATTEMPTS):
            batch = []
            for k in range(group.candidates):
                jobs.require_running(self.conn, job.id)
                seed = picture_seed(sheet.base_seed, version, attempt, k)
                image = self._retry_after_tagger_offload(
                    "Candidate render", self.renderer.render, prompt, seed, reference, size=size
                )
                batch.append((k, seed, image))
            jobs.require_running(self.conn, job.id)
            tag_results = self.tagger([img for _, _, img in batch])
            for (k, seed, image), tags in zip(batch, tag_results, strict=True):
                result = qc.check(tags, expect, qc.head_top(image))
                cand = Candidate(attempt, k, seed, image, tags, result)
                cand.path = self.images.save_candidate(cand_dir, cand, ratio)
                candidates.append(cand)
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
            return self._finish_failed(
                job, version, context, candidates, t0, gender=portrait.gender
            )

        final, detail_info = winner.image, None
        detail_size = group.detail_size(aspect)
        if detail_size is not None:
            jobs.require_running(self.conn, job.id)
            final, detail_info = self._detail(winner, prompt, expect, reference, detail_size)
        jobs.require_running(self.conn, job.id)
        master = folder / f"v{version:03d}.png"
        record = self._save_master_record(
            master, final, winner.seed, {"detail": detail_info, **context}, t0
        )
        check_result = {
            "passed": True,
            "attempts": winner.attempt + 1,
            "chosen": {"attempt": winner.attempt, "index": winner.index, "seed": winner.seed},
            "result": winner.result.to_json(winner.tags),
            "candidates": [c.to_json() for c in candidates],
            "tagger": getattr(self.tagger, "name", "tagger"),
        }
        create_mask = self.settings.picture.background == "cutout" and self.cutouts.ready()
        with transaction(self.conn):
            self.conn.execute(
                "UPDATE images SET is_current = 0"
                " WHERE career_id = ? AND unique_id = ? AND is_current = 1",
                (self.career.id, job.unique_id),
            )
            image_id = self.images.insert_image(
                job,
                version,
                **record,
                check_result=check_result,
                current=True,
                gender=portrait.gender,
            )
            if create_mask:
                masks.enqueue_new(self.conn, image_id, self.images.rel(master))
            select_sheet(self.conn, self.career.id, job.unique_id, sheet_version)
            self._finish_job(job, "done", winner.attempt + 1)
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
        return JobOutcome(
            job, "done", image_id, version, self.clock() - t0, message, mask_queued=create_mask
        )

    def _finish_job(
        self, job: Job, status: FinishedStatus, attempts: int, error: str | None = None
    ) -> None:
        """Close the running job and plan for any new kit in the same image transaction."""
        jobs.finish(self.conn, job.id, status, attempts, error)
        # Sync cannot queue a second job while this one is running. Check the latest
        # club under the same write lock, once the player's queue slot is free.
        transferred = self.conn.execute(
            "SELECT 1 FROM players WHERE career_id = ? AND unique_id = ?"
            " AND tracked AND media_role IS NULL AND club_id IS NOT NULL AND club_id IS NOT ?",
            (self.career.id, job.unique_id, job.target_club_id),
        ).fetchone()
        if transferred:
            settings = self._read_settings() if self._read_settings else self.settings
            classify_and_plan(self.conn, self.career.id, settings, only=[job.unique_id])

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

    def _save_master_record(
        self, master: Path, image: Image, seed: int, context: dict[str, Any], t0: float
    ) -> dict[str, Any]:
        """Write the PNG and return its fields for insert_image in the caller's transaction."""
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
        self.images.save_master(
            master, crop_to_aspect(image, ASPECTS[aspect]), prompt, seed, model, drawn
        )
        render = {**drawn, **_model_extras(self.renderer, prompt)}
        render.update({k: v for k, v in context.items() if k != "prompt"})
        render["seconds"] = round(self.clock() - t0, 2)
        return {
            "sheet_version": context["sheet_version"],
            "wording": context["wording"],
            "prompt": prompt,
            "seed": seed,
            "master": master,
            "render": render,
            "model": model,
            "aspect": aspect,
        }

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
        job: Job,
        version: int,
        context: dict[str, Any] | None,
        candidates: list[Candidate],
        t0: float,
        why: str | None = None,
        gender: str = "woman",
    ) -> JobOutcome:
        """Nothing passed: keep the best try for the review list; publish nothing."""
        best = max(candidates, key=lambda c: c.result.score, default=None)
        reasons = why or "; ".join(sorted({r for c in candidates for r in c.result.failures}))
        error = f"failed the quality check {MAX_ATTEMPTS} times: {reasons}" if not why else why
        image_id = 0
        with transaction(self.conn):
            jobs.require_running(self.conn, job.id)
            if best is not None and context is not None:
                folder = master_dir(self.data_dir, self.career.key, job.unique_id)
                master = folder / f"v{version:03d}-rejected.png"
                record = self._save_master_record(master, best.image, best.seed, context, t0)
                image_id = self.images.insert_image(
                    job,
                    version,
                    **record,
                    check_result={
                        "passed": False,
                        "attempts": MAX_ATTEMPTS,
                        "failures": reasons,
                        "candidates": [c.to_json() for c in candidates],
                    },
                    current=False,
                    gender=gender,
                )
            self._finish_job(job, "failed", MAX_ATTEMPTS if candidates else 0, error[:500])
        return JobOutcome(
            job, "failed", image_id, version, self.clock() - t0, f"to review: {error}"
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
        self.images.save_webp(path, crop)
        info.update(
            used=True,
            image_id=row["id"],
            version=row["version"],
            master=row["master_path"],
            box=list(box),
            crop=self.images.rel(path),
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
