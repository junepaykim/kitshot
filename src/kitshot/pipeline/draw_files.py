"""Lossless handoff from a GPU draw to its file writers and SQLite finalizer."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import BoundedSemaphore, Event
from typing import TYPE_CHECKING, Any, Protocol, Self

from kitshot.core.domain import FinishedStatus
from kitshot.core.job_records import Career, Job
from kitshot.core.prompt import Prompt
from kitshot.core.records import Personality
from kitshot.core.settings_values import ASPECTS, MAN, Settings
from kitshot.persistence import encode_journal, jobs, masks, portrait_locks, publication
from kitshot.persistence.db import transaction
from kitshot.persistence.image_store import ImageStore, master_dir, save_webp
from kitshot.persistence.portrait_mutation import portrait_mutation
from kitshot.persistence.settings import build_settings
from kitshot.persistence.sheet_store import select_sheet
from kitshot.pipeline.reclassification import classify_and_plan
from kitshot.platform.pipes import wait_result
from kitshot.platform.retention_locks import private_root
from kitshot.render import quality_checks as qc
from kitshot.render.picture import crop_to_aspect

if TYPE_CHECKING:
    from PIL.Image import Image


@dataclass(frozen=True, slots=True)
class CandidateFiles:
    head_top: float | None
    relative_path: str
    encoding: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class JobOutcome:
    job: Job
    status: FinishedStatus
    image_id: int
    version: int
    seconds: float
    message: str
    mask_queued: bool = False
    held: str | None = None


@dataclass(frozen=True, slots=True)
class ImageRecord:
    """Model metadata captured on the drawing thread before it can load another model."""

    prompt: Prompt
    model: str
    aspect: str
    sheet_version: int
    wording: str
    seed: int
    # Capture nested renderer settings and evidence by value, including the original
    # candidate ranking when a detail pass was rejected.
    drawn: str
    render: str
    check_result: str


@dataclass(frozen=True, slots=True)
class MasterRecord:
    job: Job
    career_id: int
    career_key: str
    version: int
    status: FinishedStatus
    attempts: int
    seconds: float
    message: str
    error: str | None
    master_path: str | None
    image: ImageRecord | None
    gender: str
    cutout: bool
    publish: bool

    def to_wire(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_wire(cls, data: dict[str, Any]) -> Self:
        fields = dict(data)
        fields["job"] = job_from_wire(fields["job"])
        if fields["image"] is not None:
            image = dict(fields["image"])
            image["prompt"] = Prompt(**image["prompt"])
            fields["image"] = ImageRecord(**image)
        return cls(**fields)


def job_from_wire(data: dict[str, Any]) -> Job:
    fields = dict(data)
    if fields.get("personality") is not None:
        fields["personality"] = Personality(**fields["personality"])
    return Job(**fields)


class DrawFiles(Protocol):
    """Bound to the active claim. master returns once the consumer owns its pixels."""

    def candidate(self, path: str, image: Image, aspect: str) -> Future[CandidateFiles]: ...

    def master(self, record: MasterRecord, image: Image | None) -> None: ...


@dataclass(frozen=True, slots=True)
class SheetInputs:
    """Allocation policy from the same settings snapshot the GPU uses for this draw."""

    settings: Settings
    gender: str

    @classmethod
    def for_job(cls, job: Job, settings: Settings) -> Self:
        return cls(settings, job.portrait_gender(settings.style))

    def to_wire(self) -> dict[str, Any]:
        # The settings accessor already represents the effective configuration as JSON
        # values. Rebuild that snapshot on the companion, even if the file or DB changed.
        settings = self.settings
        values = dict(settings.values)
        # Inline workers can receive typed overrides on a Settings snapshot. Carry the
        # actual allocation inputs even when its original display values predate an edit.
        values.update({f"body.{key}": value for key, value in asdict(settings.body).items()})
        values["personality.weight"] = settings.personality.weight
        values.update({f"style.{key}": value for key, value in asdict(settings.style).items()})
        values["my_club.round_eyes"] = settings.my_club.round_eyes
        if set(values["my_club.banned_traits"]) != settings.my_club.banned_traits:
            values["my_club.banned_traits"] = sorted(settings.my_club.banned_traits)
        return {
            "gender": self.gender,
            "values": values,
            "overridden": sorted(settings.overridden),
            "origins": dict(settings.paths.origins),
            "defaults_path": str(settings.defaults_path) if settings.defaults_path else None,
        }

    @classmethod
    def from_wire(cls, data: dict[str, Any]) -> Self:
        path = data["defaults_path"]
        settings = build_settings(
            data["values"],
            frozenset(data["overridden"]),
            data["origins"],
            defaults_path=Path(path) if path is not None else None,
        )
        return cls(settings, data["gender"])


def claim_and_prepare(
    conn: sqlite3.Connection,
    career: Career,
    job: Job,
    inputs: SheetInputs,
    *,
    active_only: bool = False,
    cancelled: Event | None = None,
) -> Job:
    """Reserve the job and persist its sheets before permitting any GPU operations."""

    def prepare(claimed: Job) -> Job:
        weight = inputs.settings.personality.weight
        version, _ = jobs.allocate_sheet(
            conn, career, claimed, inputs.settings.body, weight, settings=inputs.settings
        )
        if inputs.gender == MAN:
            jobs.allocate_man_sheet(conn, career, claimed, version, weight)
        return replace(
            claimed,
            traits_version=version,
            admitted_model=claimed.portrait_model(inputs.settings.style),
            admitted_face_realism=claimed.portrait_face_realism(inputs.settings.style),
        )

    def output_occupied(version: int) -> bool:
        folder = master_dir(inputs.settings.paths.data_dir, career.key, job.unique_id)
        prefix = f"v{version:03d}"
        return any(
            os.path.lexists(folder / (prefix + suffix))
            for suffix in (".png", "-rejected.png", "-candidates", "-reference.webp")
        )

    return jobs.claim(
        conn,
        career.id,
        job,
        active_only=active_only,
        prepare=prepare,
        output_occupied=output_occupied,
        cancelled=cancelled,
    )


def master_output_path(data_dir: Path, name: str) -> Path:
    """A new version must never replace a previous one through a redirected output."""
    target = masks.data_file(data_dir, name, "masters")
    if Path(name).is_absolute() or target != data_dir.resolve() / name:
        raise ValueError(f"Invalid master output path: {name}")
    # The journal records outputs relative to the configured spelling of the data root.
    return private_root(data_dir) / name


def save_candidate(data_dir: Path, path: str, image: Image, aspect: str) -> CandidateFiles:
    master_output_path(data_dir, path)
    top = qc.head_top(image)
    target = encode_journal.candidate_staging_path(data_dir, path)
    encoding = save_webp(target, crop_to_aspect(image, ASPECTS[aspect]))
    return CandidateFiles(top, path, encoding)


def save_master(data_dir: Path, record: MasterRecord, image: Image | None) -> None:
    if record.image is None:
        if image is not None or record.master_path is not None or record.status != "failed":
            raise ValueError("Incomplete master metadata")
        return  # unknown age, no pixels or model
    meta = record.image
    if image is None or record.master_path is None:
        raise ValueError("Missing master pixels or path")
    suffix = "-rejected.png" if record.status == "failed" else ".png"
    expected = (
        master_dir(data_dir, record.career_key, record.job.unique_id)
        / f"v{record.version:03d}{suffix}"
    )
    if record.master_path != expected.relative_to(data_dir).as_posix():
        raise ValueError("Master path does not match its claim")
    with encode_journal.generated_output(data_dir):
        ImageStore.save_master(
            master_output_path(data_dir, record.master_path),
            crop_to_aspect(image, ASPECTS[meta.aspect]),
            meta.prompt,
            meta.seed,
            meta.model,
            json.loads(meta.drawn),
        )


def finalize_master(
    conn: sqlite3.Connection,
    data_dir: Path,
    record: MasterRecord,
    read_settings: Callable[[], Settings],
    *,
    mask_ready: Callable[[], bool],
) -> JobOutcome:
    """After the encoder's future succeeds, commit evidence, selection and queue together."""
    job = record.job
    mask_available = record.status == "done" and not job.drafts and record.cutout and mask_ready()
    store = ImageStore(conn, data_dir, Career(record.career_id, record.career_key, ""))
    image_id = 0
    batch = None
    if record.image is not None:
        assert record.master_path is not None
        check = json.loads(record.image.check_result)
        encode_journal.promote_candidates(data_dir, record.master_path, check)
    with (
        transaction(conn),
        portrait_mutation(
            conn, record.career_id, job.unique_id, creating_image=record.image is not None
        ) as mutation,
    ):
        jobs.require_running(conn, job.id, revision=job.revision)
        if job.reserved_portrait_version != record.version:
            raise jobs.JobGone(f"Portrait version changed for job {job.id}")
        held = None
        if record.status == "done":
            if job.drafts:
                held = "studio"
            elif portrait_locks.image_id(conn, record.career_id, job.unique_id) is not None:
                held = "locked"
        current = record.status == "done" and not held
        create_mask = current and mask_available
        if current:
            conn.execute(
                "UPDATE images SET is_current = 0"
                " WHERE career_id = ? AND unique_id = ? AND is_current = 1",
                (record.career_id, job.unique_id),
            )
        if record.image is not None:
            meta = record.image
            assert record.master_path is not None
            render = json.loads(meta.render)
            image_id = store.insert_image(
                job,
                record.version,
                meta.sheet_version,
                meta.wording,
                meta.prompt,
                meta.seed,
                data_dir / record.master_path,
                render,
                check,
                current=current,
                model=meta.model,
                gender=record.gender,
                aspect=meta.aspect,
            )
            batch = encode_journal.bind_draw(data_dir, record.master_path, image_id, check, render)
            if current:
                mutation.applied(image_id)
            else:
                mutation.include(image_id)
            if held:
                conn.execute("UPDATE images SET held = ? WHERE id = ?", (held, image_id))
            if create_mask:
                masks.enqueue_new(conn, image_id, record.master_path)
            if current:
                select_sheet(conn, record.career_id, job.unique_id, meta.sheet_version)
                if record.publish:
                    publication.mark_worker_due(conn, record.career_id)
        jobs.finish(conn, job.id, record.status, record.attempts, record.error)
        # Sync cannot queue a second job while this one is running. Check the latest
        # club under the same write lock, once the player's queue slot is free.
        transferred = conn.execute(
            "SELECT 1 FROM players WHERE career_id = ? AND unique_id = ?"
            " AND tracked AND media_role IS NULL AND club_id IS NOT NULL AND club_id IS NOT ?",
            (record.career_id, job.unique_id, job.target_club_id),
        ).fetchone()
        if transferred and not held:
            classify_and_plan(conn, record.career_id, read_settings(), only=[job.unique_id])
    if batch is not None:
        encode_journal.finish_draw(
            data_dir, conn, batch, image_id, lambda: read_settings().paths.fm_user_dir
        )
    notes = {"locked": ", kept in history (portrait locked)", "studio": ", saved as studio drafts"}
    return JobOutcome(
        job,
        record.status,
        image_id,
        record.version,
        record.seconds,
        record.message + notes.get(held, ""),
        mask_queued=create_mask,
        held=held,
    )


def _snapshot(image: Image) -> Image:
    return image.copy() if image.mode == "RGB" else image.convert("RGB")


class InlineDrawFiles:
    """Isolated Pillow snapshots for a synchronous caller, including :memory: databases."""

    def __init__(self, data_dir: Path, pool: ThreadPoolExecutor) -> None:
        self.data_dir = data_dir
        self.pool = pool
        self._slots = BoundedSemaphore(2)
        self._master: tuple[MasterRecord, Future[None]] | None = None

    def candidate(self, path: str, image: Image, aspect: str) -> Future[CandidateFiles]:
        self._slots.acquire()
        try:
            future = self.pool.submit(save_candidate, self.data_dir, path, _snapshot(image), aspect)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def master(self, record: MasterRecord, image: Image | None) -> None:
        assert self._master is None
        pixels = _snapshot(image) if image is not None else None
        self._master = record, self.pool.submit(save_master, self.data_dir, record, pixels)

    def saved_master(self) -> MasterRecord:
        assert self._master is not None
        record, future = self._master
        wait_result(future)
        return record
