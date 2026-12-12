"""Serial CPU post-processing lane: portrait cutout, FM pack publication, and idle masker unload."""

from __future__ import annotations

import sqlite3
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path
from typing import Any

from kitshot.core.settings_values import MASKED_BACKGROUNDS, Settings
from kitshot.persistence import masks, publication
from kitshot.pipeline.masking import MaskProcessor
from kitshot.pipeline.publish import FolderNotSetError, PublishConflictError, publish_pack
from kitshot.runtime.contracts import LogLevel
from kitshot.runtime.policy import IDLE_UNLOAD_SECONDS

type Operation = tuple[int, str] | tuple[int, str, int, str]


def settle_all(actions: Iterable[Callable[[], object]]) -> None:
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


@dataclass(frozen=True, slots=True)
class PostOutcome:
    """Single completion report handed back to the owning Companion."""

    ticket: str
    career_id: int
    completed: bool
    converted: bool = False
    cleared_cutout: Operation | None = None
    publish_report: dict[str, Any] | None = None
    publish_error: str | None = None
    publish_conflict: bool = False
    fatal_error: tuple[Operation, str] | None = None


class PostProcessor:
    """Owns the serial cutout/publish executor, its SQLite connection, and idle masker unload."""

    def __init__(
        self,
        connect: Callable[[], sqlite3.Connection],
        data_dir: Path,
        masker: MaskProcessor,
        *,
        read_settings: Callable[[sqlite3.Connection], Settings],
        can_publish: Callable[[int], bool],
        on_stage: Callable[[str | None], None],
        on_mask_log: Callable[[Operation, str, LogLevel], None],
        on_complete: Callable[[sqlite3.Connection, PostOutcome], None],
    ) -> None:
        self.data_dir = data_dir
        self.masker = masker
        self._read_settings = read_settings
        self._can_publish = can_publish
        self._on_stage = on_stage
        self._on_mask_log = on_mask_log
        self._on_complete = on_complete
        self._executor = ThreadPoolExecutor(1, thread_name_prefix="cutout-publish")
        self.conn = self._executor.submit(connect).result()
        self._lock = threading.Lock()
        self._posts: deque[Future[None]] = deque()
        self._mask_unload_at: float | None = None
        self._cutout_idle_at: float | None = None

    def submit(
        self,
        ticket: str,
        career_id: int,
        *,
        task: masks.Task | None = None,
        source: tuple[int, str] | None = None,
        publish: bool = True,
        defer_publish: bool = False,
        defer_if_published: Callable[[sqlite3.Connection], bool] | None = None,
    ) -> None:
        # Both the dispatcher and finalizer submit to the same serial lane. Collect
        # completed results continuously so the lane holds only its bounded tickets.
        finished = []
        with self._lock:
            while self._posts and self._posts[0].done():
                finished.append(self._posts.popleft())
            # A submission error leaves the new ticket with its caller.
            settle_all(future.result for future in finished)
            self._posts.append(
                self._executor.submit(
                    self._run,
                    ticket,
                    career_id,
                    task=task,
                    source=source,
                    publish=publish,
                    defer_publish=defer_publish,
                    defer_if_published=defer_if_published,
                )
            )

    def join(self) -> None:
        with self._lock:
            remaining, self._posts = self._posts, deque()
        settle_all(future.result for future in remaining)

    def cutout_idle(self) -> bool:
        """A studio-only process never acquires a retirement deadline."""
        with self._lock:
            return self._cutout_idle_at is not None and time.monotonic() >= self._cutout_idle_at

    def unload_idle_masker(self) -> None:
        """Called by the CPU status timer, including while the GPU is busy or restarting."""
        with self._lock:
            if self._mask_unload_at is None or time.monotonic() < self._mask_unload_at:
                return
            self._mask_unload_at = None
        self._executor.submit(self._unload_masker)

    def _unload_masker(self) -> None:
        # Another cutout ahead of this call on the serial lane can renew the deadline.
        with self._lock:
            if self._mask_unload_at is not None:
                return
        self.masker.unload()

    def _run(
        self,
        ticket: str,
        career_id: int,
        *,
        task: masks.Task | None = None,
        source: tuple[int, str] | None = None,
        publish: bool = True,
        defer_publish: bool = False,
        defer_if_published: Callable[[sqlite3.Connection], bool] | None = None,
    ) -> None:
        conn = self.conn
        operation: Operation = (career_id, "publish")
        completed = False
        converted = False
        cleared_cutout: Operation | None = None
        publish_report: dict[str, Any] | None = None
        publish_error: str | None = None
        publish_conflict = False
        fatal_error: tuple[Operation, str] | None = None
        try:
            mask_finished = source is None and task is None
            if source is not None:
                operation = (career_id, "cutout", *source)
                task = masks.claim(conn, career_id, image_id=source[0])
            if task is not None:
                operation = (career_id, "cutout", task.image_id, task.master)
                self._on_stage("cutout")
                try:
                    mask_finished = self.masker.process(
                        conn,
                        career_id,
                        self.data_dir,
                        task,
                        lambda: self._read_settings(conn).picture.background in MASKED_BACKGROUNDS,
                        partial(self._on_mask_log, operation),
                        publish=publish,
                        publisher="worker",
                    )
                except Exception as exc:  # noqa: BLE001 - leave the checked studio portrait publishable
                    masks.fail(conn, task, str(exc))
                    self._on_mask_log(
                        operation, f"Portrait mask failed for {task.master}: {exc}", "warning"
                    )
                else:
                    if mask_finished:
                        converted = source is None
                        cleared_cutout = operation
                finally:
                    with self._lock:
                        # A failed factory can also leave the CPU libraries imported.
                        self._cutout_idle_at = time.monotonic() + IDLE_UNLOAD_SECONDS
                        if self.masker.loaded:
                            self._mask_unload_at = self._cutout_idle_at
            if publish and not defer_publish:
                operation = (career_id, "publish")
                try:
                    published, publish_report = self._publish(career_id, defer_if_published)
                except PublishConflictError:
                    publish_conflict = True
                    return
                except Exception as exc:  # noqa: BLE001 - retry independently of drawing
                    publish_error = f"Publishing failed: {exc}"
                    return
                if not published:
                    return
            completed = mask_finished
        except Exception as exc:  # noqa: BLE001 - surface CPU errors without restarting CUDA
            fatal_error = (operation, f"Postprocessing failed: {type(exc).__name__}: {exc}")
        finally:
            self._on_complete(
                conn,
                PostOutcome(
                    ticket=ticket,
                    career_id=career_id,
                    completed=completed,
                    converted=converted,
                    cleared_cutout=cleared_cutout,
                    publish_report=publish_report,
                    publish_error=publish_error,
                    publish_conflict=publish_conflict,
                    fatal_error=fatal_error,
                ),
            )

    def _publish(
        self, career_id: int, defer_if_published: Callable[[sqlite3.Connection], bool] | None
    ) -> tuple[bool, dict[str, Any] | None]:
        """Return whether the ticket completed, with a report when it published the pack."""
        if not self._can_publish(career_id):
            return False, None
        conn = self.conn
        if publication.worker_generation(conn, career_id) is None:
            return True, None
        if defer_if_published is not None and defer_if_published(conn):
            return True, None

        def configured() -> Settings:
            current = self._read_settings(conn)
            folder = current.paths.fm_user_dir
            if folder is None or not folder.is_dir():
                raise FolderNotSetError()
            return current

        try:
            settings = configured()
        except FolderNotSetError:
            return False, None
        self._on_stage("publish")
        key = conn.execute("SELECT key FROM careers WHERE id=?", (career_id,)).fetchone()
        if not key:
            return False, None
        report = publish_pack(conn, settings, career_id, key[0], read_settings=configured)
        return True, {**asdict(report), "folder": str(report.folder)}

    def close(self) -> None:
        settle_all(
            (
                lambda: self._executor.submit(self.conn.close).result(),
                self._executor.shutdown,
            )
        )
