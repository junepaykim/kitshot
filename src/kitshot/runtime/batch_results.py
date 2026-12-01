"""Collect committed outcomes and publication totals for one command-line run."""

from __future__ import annotations

from typing import TYPE_CHECKING

from kitshot.persistence import publication
from kitshot.persistence.settings import load_settings
from kitshot.pipeline.publish import FolderNotSetError, PublishError
from kitshot.pipeline.worker import JobOutcome, RunSummary, Worker
from kitshot.platform.pipes import wait_result
from kitshot.render.gpu import is_fatal
from kitshot.runtime.companion import claim_key
from kitshot.runtime.worker_results import decode_outcome, decode_report

if TYPE_CHECKING:
    from kitshot.runtime.companion_process import RemoteCompanion


class BatchResults:
    def __init__(self, worker: Worker, cpu: RemoteCompanion | None, publish: bool) -> None:
        self.worker = worker
        self.cpu = cpu
        self.publish = publish
        self.summary = RunSummary()
        self.awaiting_outcome: set[str] = set()
        self.last_error: str | None = None

    def record(self, outcome: JobOutcome) -> None:
        (self.summary.done if outcome.status == "done" else self.summary.failed).append(outcome)
        self.worker.log(
            f"  {outcome.message} ({outcome.seconds:.1f} s)",
            "info" if outcome.status == "done" else "warning",
        )

    def collect(self) -> int:
        if self.cpu is None:
            return 0
        event = self.cpu.poll()
        self.last_error = event["error"]
        # A cancelled finalizer releases its ticket without an outcome. A committed
        # portrait can keep its ticket while the cutout is still running.
        self.awaiting_outcome.intersection_update(event["ticket_ids"])
        for item in event["outcomes"]:
            outcome = decode_outcome(item)
            self.awaiting_outcome.discard(claim_key(outcome.job))
            self.record(outcome)
        for item in event["published"]:
            self.summary.publish = decode_report(item)
        errors = event["errors"]
        if errors:
            first, *others = (OSError(f"Job {e['job_id']}: {e['error']}") for e in errors)
            for other in others:
                first.add_note(str(other))
            raise first
        return event["pending"]

    def finish(self, error: BaseException | None = None) -> None:
        conn, career_id = self.worker.conn, self.worker.career.id
        if self.cpu is None:
            if self.publish:
                self.summary.publish = self.worker.publish()
            return
        # The FIFO dispatcher finishes every admitted master and cutout before the
        # pack scan. Queue publication before any wait that Ctrl+C can interrupt.
        replies = [self.cpu.requests.request("drain")]
        if self.publish:
            replies.append(self.cpu.requests.request("retry_publish", career_id=career_id))
            replies.append(self.cpu.requests.request("drain"))
        if isinstance(error, KeyboardInterrupt) or (error is not None and is_fatal(error)):
            # companion_client owns the bounded wait for the queued work on this path.
            return
        for reply in replies:
            wait_result(reply)
        self.collect()
        if self.publish and publication.worker_generation(conn, career_id) is not None:
            folder = load_settings(conn, self.worker.settings.defaults_path).paths.fm_user_dir
            if folder is None or not folder.is_dir():
                self.summary.publish_pending = (
                    str(FolderNotSetError())
                    if folder is None
                    else f"FM27's folder is missing: {folder}"
                )
                return
            raise PublishError(self.last_error or "The graphics pack is waiting to be published.")
