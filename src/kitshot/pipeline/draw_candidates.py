"""Candidate batch rendering, QC selection, writer cleanup, and detail-pass re-checking."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.core.job_records import Job
from kitshot.core.prompt import Prompt
from kitshot.core.settings_values import RENDER_SIZES, GroupSpec
from kitshot.core.traits import CharacterSheet, picture_seed
from kitshot.pipeline.draw_files import CandidateFiles, DrawFiles
from kitshot.pipeline.portrait_setup import _detail_settings
from kitshot.platform.pipes import wait_result
from kitshot.render import quality_checks as qc
from kitshot.render.framing import Framing
from kitshot.render.gpu import is_fatal
from kitshot.render.renderer import Reference, Renderer, Tagger

if TYPE_CHECKING:
    from PIL.Image import Image


def handle_cleanup_error(original: BaseException, cleanup: BaseException) -> None:
    """Surface a newly discovered dead CUDA context so the worker stops drawing."""
    if not is_fatal(original) and is_fatal(cleanup):
        cleanup.add_note(f"Worker failed before cleanup: {type(original).__name__}: {original}")
        raise cleanup
    original.add_note(f"Worker cleanup also failed: {type(cleanup).__name__}: {cleanup}")


@dataclass
class Candidate:
    attempt: int
    index: int
    seed: int
    tags: qc.TagResult
    result: qc.CheckResult
    path: str = ""
    encoding: dict[str, Any] | None = None
    framing: Framing | None = None

    def to_json(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "index": self.index,
            "seed": self.seed,
            "path": self.path,
            **({"encoding": self.encoding} if self.encoding is not None else {}),
            **(
                {
                    "head_width": self.framing.head_width,
                    "crop_box": self.framing.crop_box,
                    "raised_arm": self.framing.raised_arm,
                }
                if self.framing
                else {}
            ),
            **self.result.to_json(self.tags),
        }


@dataclass
class CandidateImage:
    candidate: Candidate
    image: Image


def draw_candidate_rounds(
    *,
    job: Job,
    sheet: CharacterSheet,
    version: int,
    group: GroupSpec,
    prompt: Prompt,
    expect: qc.Expectation,
    reference: Reference | None,
    first_seed: int | None,
    cand_dir: Path,
    aspect: str,
    files: DrawFiles,
    remote_writers: bool,
    max_attempts: int,
    require_running: Callable[[Job], None],
    render_candidate: Callable[[Prompt, int, Reference | None, tuple[int, int]], Image],
    output_name: Callable[[Path], str],
    get_tagger: Callable[[], Tagger],
    offload_tagger: Callable[[], None],
    log: Callable[..., None],
    analyze_framing: Callable[[Image], Framing] | None = None,
    match_photo: bool = True,
) -> tuple[list[Candidate], CandidateImage | None, str]:
    """Run up to `max_attempts` candidate batches, settling writers on failure."""
    candidates: list[Candidate] = []
    size = RENDER_SIZES[aspect]

    def draw_round(
        attempt: int, previous: CandidateImage | None
    ) -> tuple[CandidateImage | None, str]:
        # The batch owns the originals until every candidate writer has settled.
        # Leaving this frame also drops the last image and future from the loops.
        start = len(candidates)
        batch: list[tuple[int, int, Image, Future[CandidateFiles]]] = []
        try:
            count = job.drafts if attempt == 0 and job.drafts is not None else group.candidates
            for k in range(count):
                require_running(job)
                seed = picture_seed(sheet.base_seed, version, attempt, k)
                if attempt == 0 and k == 0 and first_seed is not None:
                    seed = first_seed
                image = render_candidate(prompt, seed, reference, size)
                path = output_name(cand_dir / f"a{attempt}c{k}-{seed}.webp")
                future = files.candidate(path, image, aspect)
                batch.append((k, seed, image, future))
            require_running(job)
            tagger = get_tagger()
            tagger_name = getattr(tagger, "name", "tagger")
            tag_results = tagger([image for _, _, image, _ in batch])
            for (k, seed, image, future), tags in zip(batch, tag_results, strict=True):
                if not future.done() and not wait((future,), timeout=0.05).done:
                    offload_tagger()
                saved = wait_result(future)
                framing = analyze_framing(image) if analyze_framing is not None else None
                top = framing.head_top if framing is not None else saved.head_top
                result = qc.check(tags, expect, top, match_framing=framing if match_photo else None)
                candidates.append(
                    Candidate(
                        attempt, k, seed, tags, result, saved.relative_path, saved.encoding, framing
                    )
                )
        except BaseException as original:
            if is_fatal(original) or (remote_writers and isinstance(original, KeyboardInterrupt)):
                raise
            # A retry can target the same paths. On interruption the companion
            # fences its writers; the inline thread pool always joins on exit.
            offload_error = None
            try:
                offload_tagger()
            except BaseException as error:  # noqa: BLE001 - retain the cleanup fault
                if remote_writers and is_fatal(error):
                    handle_cleanup_error(original, error)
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
                handle_cleanup_error(original, offload_error)
            raise
        this_round = candidates[start:]
        pick = qc.best([c.result for c in this_round])
        if pick is not None:
            return CandidateImage(this_round[pick], batch[pick][2]), tagger_name
        reasons = "; ".join(sorted({r for c in this_round for r in c.result.failures}))
        log(f"  attempt {attempt + 1} failed the check: {reasons}", "warning")
        if this_round:
            index = max(range(len(this_round)), key=lambda i: this_round[i].result.score)
            best = this_round[index]
            if previous is None or best.result.score > previous.candidate.result.score:
                previous = CandidateImage(best, batch[index][2])
        return previous, tagger_name

    selected = None
    tagger_name = "tagger"
    for attempt in range(max_attempts):
        selected, tagger_name = draw_round(attempt, selected)
        if selected is not None and selected.candidate.result.passed:
            break
    return candidates, selected, tagger_name


def run_detail_pass(
    *,
    winner: CandidateImage,
    prompt: Prompt,
    expect: qc.Expectation,
    reference: Reference | None,
    size: tuple[int, int],
    job: Job,
    renderer: Renderer,
    render_detail: Callable[[Image, Prompt, int, Reference | None, tuple[int, int]], Image],
    require_running: Callable[[Job], None],
    get_tagger: Callable[[], Tagger],
    clock: Callable[[], float],
    analyze_framing: Callable[[Image], Framing] | None = None,
    match_photo: bool = True,
) -> tuple[Image, dict[str, Any]]:
    """The detail pass at the group's `detail_size`. Its result is checked again; a failure
    keeps the original."""
    t0 = clock()
    detailed = render_detail(winner.image, prompt, winner.candidate.seed, reference, size)
    require_running(job)
    tags = get_tagger()([detailed])[0]
    framing = analyze_framing(detailed) if analyze_framing is not None else None
    top = framing.head_top if framing is not None else qc.head_top(detailed)
    result = qc.check(tags, expect, top, match_framing=framing if match_photo else None)
    info: dict[str, Any] = {
        **_detail_settings(renderer),
        "target": list(size),
        "used": result.passed,
        "seconds": round(clock() - t0, 2),
        "size": list(detailed.size),
        "check": result.to_json(tags),
        **(
            {
                "crop_box": framing.crop_box,
                "head_width": framing.head_width,
                "raised_arm": framing.raised_arm,
            }
            if framing
            else {}
        ),
    }
    return (detailed if result.passed else winner.image), info
