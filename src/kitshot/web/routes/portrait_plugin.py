"""Read-only plugin previews and the separate confirmed action."""

from __future__ import annotations

from concurrent.futures import Future
from contextlib import closing
from threading import Lock
from time import strftime

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.i18n import Translator
from kitshot.persistence.jobs import load_career
from kitshot.setup.portrait_plugin import PluginError, PluginStatus
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.portrait_plugin import (
    CONTROL_URL,
    ROUTE_PATH,
    configured_root,
    manager_plugin_view,
)
from kitshot.web.presentation import Presentation
from kitshot.web.queries import manager as manager_reads
from kitshot.web.responses import _redirect


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter(prefix=ROUTE_PATH)
    service = deps.ctx.portrait_plugin

    # Only simultaneous equivalent display reads share work. Finished probes are never
    # cached. Selection and confirmation advance the generation even for the same path.
    lock = Lock()
    generation = 0
    pending: dict[tuple, Future[PluginStatus]] = {}

    def select_root(selected: str | None) -> None:
        nonlocal generation
        with lock:
            deps.portrait_plugin_root = selected
            generation += 1

    @router.get("/status", response_class=HTMLResponse)
    def display_status(
        request: Request,
        uid: int | None = None,
        career_id: int | None = None,
        selection: str | None = None,
    ) -> Response:
        nonlocal generation
        manager = uid is not None or career_id is not None or selection is not None
        headers = {"Cache-Control": "no-store"}

        def context():
            # Release the snapshot before the installation detector touches the filesystem.
            with closing(deps.connect()) as conn:
                conn.execute("BEGIN")
                settings = deps.settings_now(conn)
                card = None
                if manager:
                    career = load_career(conn)
                    if career and uid is not None and 0 < uid < 2**32 and career.id == career_id:
                        cards = manager_reads.manager_cards(conn, career, settings, uid=uid)
                        if cards:
                            pub = cards[0]["publication"]
                            if pub.state == "published" and str(pub.selection) == selection:
                                card = cards[0]
                return settings, card

        settings, card = context()
        texts = presentation.texts(request, settings)

        def message(key, code):
            return HTMLResponse(texts["t"](key), status_code=code, headers=headers)

        if manager and card is None:
            return message("portrait_plugin.stale", 409)
        if service is None:
            return message("portrait_plugin.reason.unavailable", 503)
        configured = configured_root(settings)
        with lock:
            if request.headers.get("X-Kitshot-Recheck") == "1":
                generation += 1
            manual = deps.portrait_plugin_root
            key = (generation, manual, configured)
            job = pending.get(key)
            leader = job is None
            if job is None:
                job = Future()
                pending[key] = job
        if leader:
            try:
                job.set_result(service.status(manual_root=manual, configured_root=configured))
            except Exception as error:  # noqa: BLE001 - report a failed display check to all its waiters.
                job.set_exception(error)
            finally:
                with lock:
                    pending.pop(key)
        error = job.exception()  # Wait without holding a lock or a database connection.
        settings, card = context()
        with lock:
            stale = key != (generation, deps.portrait_plugin_root, configured_root(settings))
        texts = presentation.texts(request, settings)
        if stale or (manager and card is None):
            return message("portrait_plugin.stale", 409)
        if error is not None:
            return message("portrait_plugin.failed", 503)
        status = job.result()
        if status is None:
            return message("portrait_plugin.reason.unavailable", 503)
        display = (
            {"plugin_fragment": "manager", "m": card, **manager_plugin_view(status)}
            if manager
            else {
                "plugin_fragment": "system",
                "plugin_status": status,
                "plugin_checked_at": strftime("%H:%M:%S"),
                "plugin_selection": manual or "",
            }
        )
        return HTMLResponse(
            presentation.templates.get_template("_portrait_plugin.html").render(
                **texts,
                **display,
                plugin_standalone=request.headers.get("X-Kitshot-Fragment") != "1",
                plugin_return=f"/manager?uid={uid}" if manager else CONTROL_URL,
            ),
            headers=headers,
        )

    @router.post("/select")
    async def select(request: Request) -> Response:
        form = await form_of(request)
        if service is not None:
            select_root(str(form.get("fm_install") or "").strip() or None)
        return _redirect(CONTROL_URL)

    @router.post("/browse")
    async def browse(request: Request) -> Response:
        def choose() -> Response:
            with closing(deps.connect()) as conn:
                t = deps.translator(request, conn)
                if service is None or deps.ctx.browse is None:
                    return _redirect(CONTROL_URL, err=t("msg.folder.no_browse"))
                status = service.status(
                    manual_root=deps.portrait_plugin_root,
                    configured_root=configured_root(deps.settings_now(conn)),
                )
            # Don't pass free-form text to the OS picker. Start at a checked local folder.
            start = str(status.root) if status.root and status.build else None
            chosen = deps.ctx.browse(start, title=t("portrait_plugin.folder"))
            if chosen:
                select_root(chosen)
            return _redirect(CONTROL_URL)

        return await run_in_threadpool(choose)

    @router.post("/preview", response_class=HTMLResponse)
    async def preview(request: Request) -> Response:
        form = await form_of(request)
        action = str(form.get("action") or "")
        selected = str(form.get("fm_install") or "").strip() or None
        inline = request.headers.get("X-Kitshot-Fragment") == "1"

        def review() -> Response:
            with lock:
                revision = generation
                if inline and (action != "install" or selected != deps.portrait_plugin_root):
                    return Response(status_code=409)
            if service is None:
                if inline:
                    return Response(status_code=503)
                return _redirect(
                    CONTROL_URL, err=deps.translator(request)("portrait_plugin.error.ineligible")
                )
            with closing(deps.connect()) as conn:
                configured = configured_root(deps.settings_now(conn))
            try:
                plan = service.preview(action, manual_root=selected, configured_root=configured)
            except PluginError as exc:
                if inline:
                    return Response(status_code=409)
                return _redirect(CONTROL_URL, err=_action_error(deps.translator(request), exc.code))
            with closing(deps.connect()) as conn:
                template = "portrait_plugin_preview.html"
                if not inline:
                    return presentation.page(request, template, conn, plan=plan)
                # The inline review belongs only to the fresh install shown in System.
                # A recovery plan or a changed selection requires a new status check.
                settings = deps.settings_now(conn)
                with lock:
                    stale = revision != generation
                if (
                    stale
                    or configured != configured_root(settings)
                    or plan.mode != "normal"
                    or plan.current_sha256 is not None
                    or str(plan.root) != form.get("expected_root")
                    or plan.offered_version != form.get("expected_version")
                ):
                    return Response(status_code=409)
                return presentation.fragment(
                    request, template, conn, settings=settings, plan=plan, inline=True
                )

        return await run_in_threadpool(review)

    @router.post("/confirm")
    async def confirm(request: Request) -> Response:
        form = await form_of(request)
        preview_id = str(form.get("preview_id") or "")
        opt_in = form.get("auto_update") == "1"

        def apply() -> Response:
            nonlocal generation
            t = deps.translator(request)
            if service is None:
                return _redirect(CONTROL_URL, err=t("portrait_plugin.error.ineligible"))
            if not preview_id:
                return _redirect(CONTROL_URL, err=t("portrait_plugin.error.stale_preview"))
            try:
                service.confirm(preview_id, auto_update=opt_in)
                with lock:
                    generation += 1
            except PluginError as exc:
                return _redirect(CONTROL_URL, err=_action_error(t, exc.code))
            return _redirect(CONTROL_URL, msg=t("portrait_plugin.confirmed"))

        return await run_in_threadpool(apply)

    @router.post("/local")
    async def local(request: Request) -> Response:
        form = await form_of(request)
        action = str(form.get("local_action") or "")
        scope = str(form.get("scope") or "")

        def change() -> Response:
            nonlocal generation
            with closing(deps.connect()) as conn:
                t = deps.translator(request, conn)
                configured = configured_root(deps.settings_now(conn))
            if service is None or action not in ("enable", "disable", "recheck"):
                return _redirect(CONTROL_URL, err=t("portrait_plugin.error.ineligible"))
            with lock:
                manual = deps.portrait_plugin_root
            try:
                service.local_action(action, scope, manual_root=manual, configured_root=configured)
                with lock:
                    generation += 1
            except PluginError as exc:
                return _redirect(CONTROL_URL, err=_action_error(t, exc.code))
            return _redirect(CONTROL_URL, msg=t("portrait_plugin.done." + action))

        return await run_in_threadpool(change)

    return router


def _action_error(t: Translator, code: str) -> str:
    key = f"portrait_plugin.error.{code}"
    return t(key) if t.has(key) else t("portrait_plugin.error.io_error")
