"""Dashboard routes and their app-local helpers."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.estimate import QueueEstimate, estimate_queue, seconds_per_picture
from kitshot.core.job_records import Career
from kitshot.core.records import CLUB_CHANGE_NUMBERS
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.i18n import Translator
from kitshot.persistence import photo_index, publication
from kitshot.persistence.jobs import load_career
from kitshot.pipeline.manual import CareerChanged
from kitshot.runtime.contracts import ERROR_REASONS, SYNC_NUMBERS, SyncStatus, WorkerStatus
from kitshot.runtime.policy import SKIP_TIMEOUT
from kitshot.setup.models import CUTOUT_MODEL, download_token
from kitshot.web import guide, live, thumbnail_identity
from kitshot.web.context import SetupState
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import describe_key, value_text
from kitshot.web.messages import problem, seconds_since, worker_sentence, zimage_sentence
from kitshot.web.presentation import Presentation
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.queries import portraits as portraits_reads
from kitshot.web.queries import sync as sync_reads
from kitshot.web.responses import _redirect, back_to, wants_json

WAITING_FOR_FM = frozenset({"fm_running", "fm_unknown"})


def generate_now_offer(worker: WorkerStatus | None, estimate: QueueEstimate | None) -> str | None:
    """Why Generate now would change something, which its button's tip says (Phase 17e):
    "fm" while the worker waits for FM27 to close, "held" while pictures wait in groups not
    drawn automatically, "both"; None when it would do nothing, so the button is not shown."""
    if worker is None or worker.gpu_fault or worker.generate_now:
        return None
    fm = worker.reason in WAITING_FOR_FM
    held = bool(estimate and estimate.held)
    if fm and held:
        return "both"
    return "fm" if fm else "held" if held else None


def skip_offer(worker: WorkerStatus | None, estimate: QueueEstimate | None) -> bool:
    """Whether Skip is shown (Phase 17m, D8): while a picture is being drawn and the worker
    would draw another one after it; otherwise the skipped picture would come straight back."""
    if worker is None or worker.current is None or worker.state != "running" or not estimate:
        return False
    return (estimate.queued if worker.generate_now else estimate.will_draw) > 0


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    Conn = deps.connection
    page = presentation.page

    def now_context(
        conn: sqlite3.Connection,
        career: Career | None,
        settings: Settings,
        worker: WorkerStatus | None,
        t: Translator,
    ) -> dict[str, Any]:
        """What the worker is doing and when the queue will be done (Phase 12c)."""
        model = IMAGE_MODELS[
            settings.style.model
        ].repo  # approximate the queue by the Players model
        per_picture = seconds_per_picture(dashboard_reads.drawn_times(conn), model)
        estimate = None
        if career:
            queued = dashboard_reads.queued_by_group(conn, career.id)
            groups = (
                queued.keys() if worker and worker.generate_now else settings.schedule.auto_groups
            )
            estimate = estimate_queue(queued, per_picture, groups)
        drawing = None
        if worker is not None and worker.current is not None and career is not None:
            job = worker.current
            elapsed = seconds_since(worker.since)
            each = per_picture.get(job.group) or max(per_picture.values(), default=None)
            drawing = {
                "job": job,
                "picture": portraits_reads.current_picture_id(conn, career.id, job.unique_id),
                "each": each,
                "elapsed": elapsed or 0.0,  # ticks on in the page (app.js, data-since)
            }
        recent = dashboard_reads.recent_pictures(conn, career.id) if career else []
        current_url = thumbnail_identity.decorate(
            deps, conn, recent, settings, drawing["picture"] if drawing else None
        )
        if drawing is not None:
            drawing["thumbnail"] = current_url
        raw = None
        if worker is not None and worker.reason in ERROR_REASONS:
            raw = worker.values.get("error") or worker.last_error
        if raw is None and worker is not None:
            raw = worker.cpu_active_error
        return {
            "worker_problem": problem("worker", "", raw, t),
            "zimage_text": zimage_sentence(worker, t) if worker else "",
            "worker_text": worker_sentence(worker, t) if worker else "",
            "drawing": drawing,
            "estimate": estimate,
            "generate_now": generate_now_offer(worker, estimate),
            "skip": bool(drawing) and skip_offer(worker, estimate),
            "recent": recent,
        }

    def first_run(
        conn: sqlite3.Connection,
        career: Career | None,
        settings: Settings,
        setup: SetupState,
        worker: WorkerStatus | None,
        sync: SyncStatus | None,
        counts: dict[str, int] | None,
        t: Translator,
    ) -> guide.Guide | None:
        """The first run as one guided flow (Phase 12f); None once it is not shown."""
        facts = guide.Facts(
            folder_ok=not setup.needs_folder,
            folder=str(settings.paths.fm_user_dir) if settings.paths.fm_user_dir else None,
            folder_gone=setup.folder_gone,
            models=setup.models,
            download=setup.download,
            card_available=deps.card.available,
            card=deps.card.known(),
            current_values=dict(settings.values),
            career=career.display_name if career else None,
            game_date=career.game_date.isoformat() if career and career.game_date else None,
            syncing=bool(sync and sync.running),
            can_sync=sync is not None,
            watching=ctx.poller is not None,
            worker=worker,
            pictures=counts["pictures"] if counts else 0,
            first_picture_at=dashboard_reads.first_picture_at(conn, career.id) if career else None,
            closed=guide.closed(deps.data_dir),
            now=datetime.now(UTC),
        )
        shown = guide.build(facts)
        if (
            shown is not None
            and any(step.key == "gpu" for step in shown.steps)
            and deps.card.known() is None
        ):
            deps.card.start()  # a few seconds in the background; the page updates when done
        if shown is not None:
            for step in shown.steps:
                if "changes" in step.data:  # the card's suggested settings, for people to read
                    step.data["lines"] = [
                        (describe_key(c.key, t), value_text(c.before, t, c.key),
                         value_text(c.after, t, c.key))
                        for c in step.data["changes"]
                    ]  # fmt: skip
        return shown

    def dashboard_context(
        request: Request, conn: sqlite3.Connection, sync: SyncStatus | None
    ) -> dict[str, Any]:
        career = load_career(conn)
        settings = settings_now(conn)
        t = translator_for(request, settings)
        worker = ctx.worker_status_for(career)
        counts = (
            dashboard_reads.counts(conn, career.id, roster_cache=deps.dashboard_roster)
            if career
            else None
        )
        last_sync = sync_reads.last_sync(conn)
        live_numbers = sync.numbers if sync else {}
        club_change_numbers = (
            last_sync["counts"].get("club_changes", live_numbers) if last_sync else live_numbers
        )
        has_club_change_numbers = any(key in live_numbers for key in CLUB_CHANGE_NUMBERS)
        queue_numbers = tuple(
            key
            for key in SYNC_NUMBERS
            if key not in CLUB_CHANGE_NUMBERS
            and (key != "new_at_my_club" or not has_club_change_numbers)
        )
        sync_raw = None
        if not (sync and sync.running):
            sync_raw = (sync.error if sync else None) or (
                last_sync["error"] if last_sync and not last_sync.get("unsupported") else None
            )
        setup = ctx.setup(settings)
        download = setup.download
        download_error = (
            download.error if download is not None and download.model != CUTOUT_MODEL else None
        )
        now = now_context(conn, career, settings, worker, t)
        shown_guide = first_run(conn, career, settings, setup, worker, sync, counts, t)
        if setup.model_error is not None and worker and worker.reason == "model_cache_error":
            # The setup notice already includes the diagnosis and recovery link.
            now["worker_problem"] = None
            now["worker_text"] = ""
        sync_problem = problem("sync", t("problem.sync"), sync_raw, t)
        next_action = None
        setup_blocked = bool(
            shown_guide
            and any(
                (step.key in ("folder", "models", "sync") and step.state != guide.DONE)
                or (step.key == "gpu" and step.state == guide.PROBLEM)
                for step in shown_guide.steps
            )
        )
        guide_leading = setup_blocked or bool(
            shown_guide
            and any(
                step.key == "pictures"
                and step.state == guide.ASK
                and step.data.get("why") == "nobody"
                for step in shown_guide.steps
            )
        )
        if setup_blocked or setup.model_error or (worker and worker.gpu_fault):
            next_action = None
        elif worker and worker.paused:
            next_action = "resume"
        elif sync_problem and sync and not sync.running:
            next_action = "sync"
        elif now["worker_problem"]:
            next_action = None
        elif now["generate_now"] and worker and worker.reason in (*WAITING_FOR_FM, "held"):
            next_action = "generate-now"
        elif (
            counts
            and counts["review"]
            and (not worker or worker.reason == "queue_empty" or worker.state == "idle")
        ):
            next_action = "review"
        return {
            **now,
            "next_action": next_action,
            "pack_pending": publication.pending(conn)
            or bool(career and publication.worker_generation(conn, career.id) is not None)
            or bool(worker and worker.cpu_pack_due),
            "career": career,
            **guide.model_context(deps, conn, settings, setup=setup),
            "guide": shown_guide,
            "guide_leading": guide_leading,
            "counts": counts,
            "queue": dashboard_reads.queue(conn, career.id) if career else [],
            "last_sync": last_sync,
            "careers": sync_reads.careers(conn),
            "worker": worker,
            "sync": sync,
            "sync_numbers": queue_numbers,
            "club_changes": sync_reads.club_change_counts(club_change_numbers),
            "sync_problem": sync_problem,
            "download_problem": problem("download", t("problem.download"), download_error, t),
            "artifact_choices": guide.artifact_choices(setup.models),
            "requires_model_terms": bool(setup.models and guide.needs_model_terms(setup.models)),
            "download_token": download_token(settings.style, setup.models)
            if setup.models is not None and not setup.models.ready
            else None,
            "settings": settings,
            "photo_status": photo_index.status(conn),
            "setup": setup,
        }

    @router.get("/", response_class=HTMLResponse)
    def dashboard(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        # What app.js compares events with.
        sync = ctx.syncer.status() if ctx.syncer else None
        guide.preselect_model(deps)
        conn.execute("BEGIN")
        # The guide can start the card probe while building this first page. Its
        # answer must change the next event even if it arrives before rendering ends.
        guide_state = deps.live_extra()
        context = dashboard_context(request, conn, sync)
        career, worker = context["career"], context["worker"]
        last = context["last_sync"]
        side = live.sidebar(
            conn,
            career,
            worker,
            sync,
            stored_warning=bool(last and (last["error"] or last["unsupported"])),
        )
        rev = live.initial_dashboard_revision(
            ctx, conn, career, worker, sync, side, guide_state, last
        )
        setup_notice = None
        if context["setup"].model_error is not None:
            t = translator_for(request, context["settings"])
            setup_notice = presentation.cache_problem(
                context["setup"].model_error,
                t,
                part="_status",
                progress=presentation.cache_progress(context, t),
            )
        return page(
            request,
            "dashboard.html",
            conn,
            rev=rev,
            side=side,
            portrait_instance=deps.thumbnail_namespace,
            setup_notice=setup_notice,
            **context,
        )

    @router.get("/status", response_class=HTMLResponse)
    def status(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        guide.preselect_model(deps)
        conn.execute("BEGIN")
        sync = ctx.syncer.status() if ctx.syncer else None
        return presentation.fragment(
            request, "_status.html", conn, **dashboard_context(request, conn, sync)
        )

    @router.post("/worker/{action}")
    async def worker_action(
        action: str, request: Request, conn: sqlite3.Connection = Conn
    ) -> Response:
        """Pause, Resume and Generate now, from the dashboard or the sidebar's card (Phase
        17d), and Skip from the dashboard (Phase 17m): back to the page the button was on
        ("next"). app.js posts them by script and the page stays: JSON instead of a redirect,
        with the message the redirect would carry."""
        if action not in ("pause", "resume", "generate-now", "skip"):
            raise HTTPException(404)
        form = await request.form()
        back = back_to(form, "/")
        t = await run_in_threadpool(deps.translator, request, conn)

        def answer(
            msg: str | None = None, err: str | None = None, status_code: int = 200
        ) -> Response:
            if not wants_json(request):
                return _redirect(back, msg=msg, err=err)
            if err is not None:
                return JSONResponse({"ok": False, "error": err}, status_code=status_code)
            return JSONResponse({"ok": True, "message": msg})

        worker = ctx.worker
        if worker is None:
            return answer(err=t("msg.worker_absent"))
        if action == "skip":
            # The job the page showed: a picture finished meanwhile is not skipped instead.
            try:
                job_id = int(str(form.get("job") or ""))
                revision = int(str(form["revision"])) if "revision" in form else None
            except ValueError:
                return answer(err=t("msg.skip_gone"))
            name = f"#{job_id}"
            try:
                async with asyncio.timeout(SKIP_TIMEOUT):
                    current = await run_in_threadpool(lambda: worker.status().current)
                    if (
                        current is None
                        or current.id != job_id
                        or (revision is not None and current.revision != revision)
                    ):
                        return answer(err=t("msg.skip_gone"))
                    name = current.name
                    claim = {"revision": revision} if revision is not None else {}
                    skipped = await run_in_threadpool(worker.skip, job_id, **claim)
            except TimeoutError:
                skipped = None
            if skipped is None:
                return answer(err=t("msg.skip_unconfirmed", name=name))
            if not skipped:
                return answer(err=t("msg.skip_gone"))
            return answer(msg=t("msg.skipped", name=name))

        def act() -> bool:
            match action:
                case "pause":
                    worker.pause()
                    return True
                case "resume":
                    return worker.resume()
                case _:
                    career = form_career(conn, form.get("career_id"), t)
                    return worker.generate_now(career.id)

        try:
            accepted = await run_in_threadpool(act)
        except CareerChanged:
            return answer(err=t("manual.error.career_changed"), status_code=409)
        except HTTPException as exc:
            return answer(err=str(exc.detail), status_code=exc.status_code)
        if not accepted:
            return answer(err=t("msg.gpu_fault_advice"))
        return answer()

    @router.post("/sync")
    def sync_now(request: Request) -> Response:
        t = deps.translator(request)
        if ctx.syncer is None:
            return _redirect("/", err=t("msg.sync_absent"))
        if not ctx.syncer.start():
            return _redirect("/", err=t("msg.sync_running"))
        return _redirect("/", msg=t("msg.sync_started"))

    return router
