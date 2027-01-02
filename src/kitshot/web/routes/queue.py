"""The active career's queue and whole-save quick requests."""

from __future__ import annotations

import sqlite3
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.classify import GROUP_RANK, Group
from kitshot.core.estimate import estimate_queue, seconds_per_picture
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manual, queue_requests
from kitshot.pipeline.publish import PublishError
from kitshot.web import filters, live
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import form_of
from kitshot.web.messages import (
    generate_now_offer,
    manual_error_text,
    manual_summary,
    problem_line,
    refusal_text,
    seconds_since,
    skip_offer,
    worker_sentence,
)
from kitshot.web.presentation import Presentation
from kitshot.web.queries import dashboard as dashboard_reads
from kitshot.web.queries import queue as reads
from kitshot.web.responses import _redirect, back_to, wants_json


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    Conn = deps.connection

    def context(request: Request, conn: sqlite3.Connection) -> dict[str, Any]:
        career = load_career(conn)
        settings = deps.settings_now(conn)
        worker = deps.ctx.worker_status_for(career)
        t = translator_for(request, settings)
        asked = filters.QueueFilter.from_query(request.query_params)
        f, rows, total, pages = filters.one_page(
            lambda selected: (
                reads.queue_page(
                    conn,
                    career.id,
                    selected,
                    hide_abilities=settings.display.hide_abilities,
                    role_models=settings.style.role_models(),
                    resident_model=worker.resident_model if worker else None,
                )
                if career
                else ([], 0)
            ),
            asked,
            reads.PER_PAGE,
        )
        queued = dashboard_reads.queued_by_group(conn, career.id) if career else {}
        times = seconds_per_picture(
            dashboard_reads.drawn_times(conn), IMAGE_MODELS[settings.style.model].repo
        )
        estimate = estimate_queue(
            queued,
            times,
            queued.keys() if worker and worker.generate_now else settings.schedule.auto_groups,
        )
        query = f.query()
        return {
            "career": career,
            "settings": settings,
            "worker": worker,
            "worker_text": worker_sentence(worker, t) if worker else "",
            "estimate": estimate,
            "elapsed": seconds_since(worker.since) or 0.0 if worker else 0.0,
            "skip": skip_offer(worker, estimate),
            "generate_now": generate_now_offer(worker, estimate),
            "f": f,
            "rows": rows,
            "total": total,
            "pages": pages,
            "counts": reads.queue_counts(conn, career.id) if career else {},
            "rev": live.queue_revision(conn, career.id if career else None, worker),
            "queue_url": "/queue" + ("?" + query if query else ""),
        }

    def search_context(
        request: Request, conn: sqlite3.Connection, data: dict[str, Any]
    ) -> dict[str, Any]:
        career, settings = data["career"], data["settings"]
        q = request.query_params.get("quick", "").strip()[:100]
        group = request.query_params.get("quick_group", "b")
        if group not in ("a", "b", "c"):
            group = "b"
        return {
            "quick": q,
            "quick_group": group,
            "quick_rows": reads.quick_search(conn, career.id, q, settings, group) if career else [],
        }

    @router.get("/queue", response_class=HTMLResponse)
    def queue(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        data = context(request, conn)
        return presentation.page(
            request, "queue.html", conn, **data, **search_context(request, conn, data)
        )

    @router.get("/queue/part", response_class=HTMLResponse)
    def part(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        return presentation.fragment(request, "_queue_body.html", conn, **context(request, conn))

    @router.get("/queue/search", response_class=HTMLResponse)
    def search(request: Request, conn: sqlite3.Connection = Conn) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        settings = deps.settings_now(conn)
        f = filters.QueueFilter.from_query(request.query_params)
        search = search_context(request, conn, {"career": career, "settings": settings})
        return presentation.fragment(
            request,
            "_queue_body.html",
            conn,
            career=career,
            settings=settings,
            f=f,
            search_only=True,
            **search,
        )

    @router.post("/queue/action")
    async def action(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/queue")
        t = await run_in_threadpool(deps.translator, request)
        operation = form.get("action")
        group = str(form.get("group") or "b")

        def answer(message: str = "", error: str = "", status: int = 200) -> Response:
            if wants_json(request):
                return JSONResponse(
                    {"ok": not error, "error": error}
                    if error
                    else {"ok": True, "message": message},
                    status_code=status,
                )
            return _redirect(back, msg=message or None, err=error or None)

        try:
            uids = list(dict.fromkeys(int(uid) for uid in form.getlist("uid")))
        except (TypeError, ValueError):
            return answer(error=t("msg.player.bad_id"), status=400)
        if any(not 1 <= uid <= 4294967295 for uid in uids):
            return answer(error=t("msg.player.bad_id"), status=400)
        if not uids:
            return answer(error=t("msg.player.tick_first"), status=400)
        if operation not in (
            "cancel",
            "group",
            "front",
            "prioritize",
            "never",
            "generate",
            "redraw",
        ):
            return answer(error=t("queue.changed"), status=400)
        if operation not in ("cancel", "group") and len(uids) != 1:
            return answer(error=t("queue.changed"), status=400)
        if operation in ("generate", "group", "redraw") and group not in ("a", "b", "c"):
            return answer(error=t("queue.changed"), status=400)

        def run() -> str:
            conn = deps.connect()
            try:
                career = form_career(conn, form.get("career_id"), t)
                settings = deps.settings_now(conn)

                checked = False

                def fresh() -> Settings:
                    nonlocal checked
                    # Publication can read settings again after the request has committed.
                    if checked:
                        return deps.settings_now(conn)
                    checked = True
                    # Called by the pipeline after acquiring BEGIN IMMEDIATE.
                    current = deps.settings_now(conn)
                    for uid in uids:
                        job = conn.execute(
                            "SELECT id, status, manual, revision FROM jobs WHERE career_id=?"
                            " AND unique_id=? AND status IN ('queued','running')",
                            (career.id, uid),
                        ).fetchone()
                        if operation in ("front", "group", "prioritize", "never"):
                            expected = operation in ("front", "group")
                            if (
                                not job
                                or job["status"] != "queued"
                                or bool(job["manual"]) != expected
                            ):
                                raise manual.ManualError(t("queue.changed"))
                        elif operation in ("generate", "redraw") and job:
                            raise manual.ManualError(t("queue.changed"))
                        if form.get("job") and (
                            not job
                            or str(job["id"]) != form.get("job")
                            or (
                                form.get("revision") is not None
                                and str(job["revision"]) != form.get("revision")
                            )
                        ):
                            raise manual.ManualError(t("queue.changed"))
                        expected_job = form.get(f"expected.{uid}")
                        if expected_job is not None and (
                            not job
                            or expected_job != f"{job['id']}:{job['revision']}"
                            or not job["manual"]
                            or job["status"] != "queued"
                        ):
                            raise manual.ManualError(t("queue.changed"))
                        if operation in ("generate", "redraw", "group"):
                            lock = conn.execute(
                                "SELECT 1 FROM portrait_locks WHERE career_id=? AND unique_id=?",
                                (career.id, uid),
                            ).fetchone()
                            if lock:
                                raise manual.ManualError(manual.REFUSALS["portrait_locked"])
                        if operation in ("generate", "redraw"):
                            portrait = conn.execute(
                                "SELECT group_name FROM images WHERE career_id=? AND unique_id=?"
                                " AND is_current=1 AND storage_state!='purged'",
                                (career.id, uid),
                            ).fetchone()
                            good_enough = bool(
                                portrait
                                and GROUP_RANK[Group(portrait["group_name"])]
                                <= GROUP_RANK[Group(group)]
                            )
                            if good_enough != (operation == "redraw"):
                                raise manual.ManualError(t("queue.changed"))
                    return current

                options = {"active_only": True, "read_settings": fresh}
                if operation == "cancel":
                    cancelled = manual.cancel_many(conn, career.id, uids, settings, **options)
                    return t("queue.cancelled", count=len(cancelled))
                if operation in ("front", "prioritize"):
                    if not manual.prioritize(conn, career.id, uids[0], settings, **options):
                        raise manual.ManualError(t("queue.changed"))
                    return t("queue.prioritized")
                if operation == "never":
                    manual.set_pin(conn, career.id, uids, "never", settings, **options)
                    return t("msg.player.pinned_never")
                if operation == "group":
                    queue_requests.change_group(conn, career.id, uids, settings, group, **options)
                    return t("queue.group_changed")
                if operation == "redraw":
                    queue_requests.redraw(conn, career.id, uids[0], settings, group, **options)
                    return t("queue.added")
                result = manual.generate(conn, career.id, uids, settings, group, **options)
                if len(uids) == 1 and result.skipped:
                    raise manual.ManualError(refusal_text(result.skipped[0][1], t))
                return t(
                    "msg.bulk.generate",
                    group=t(f"group.{group}"),
                    summary=manual_summary(result, t),
                )
            finally:
                conn.close()

        try:
            message = await run_in_threadpool(run)
        except manual.ManualError as exc:
            return answer(error=manual_error_text(exc, t), status=409)
        except HTTPException as exc:
            return answer(error=str(exc.detail), status=exc.status_code)
        except (PublishError, OSError) as exc:
            return answer(error=t("msg.player.publish_failed", error=problem_line(str(exc), t)))
        deps.wake()
        return answer(message)

    return router
