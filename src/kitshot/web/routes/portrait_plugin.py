"""Read-only plugin previews and the separate confirmed action."""

from __future__ import annotations

from contextlib import closing

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.i18n import Translator
from kitshot.setup.portrait_plugin import PluginError
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.portrait_plugin import CONTROL_URL, ROUTE_PATH, configured_root
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter(prefix=ROUTE_PATH)
    service = deps.ctx.portrait_plugin

    @router.post("/select")
    async def select(request: Request) -> Response:
        form = await form_of(request)
        if service is not None:
            deps.portrait_plugin_root = str(form.get("fm_install") or "").strip() or None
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
                deps.portrait_plugin_root = chosen
            return _redirect(CONTROL_URL)

        return await run_in_threadpool(choose)

    @router.post("/preview", response_class=HTMLResponse)
    async def preview(request: Request) -> Response:
        form = await form_of(request)
        action = str(form.get("action") or "")
        selected = str(form.get("fm_install") or "").strip() or None

        def review() -> Response:
            with closing(deps.connect()) as conn:
                t = deps.translator(request, conn)
                if service is None:
                    return _redirect(CONTROL_URL, err=t("portrait_plugin.error.ineligible"))
                try:
                    plan = service.preview(
                        action,
                        manual_root=selected,
                        configured_root=configured_root(deps.settings_now(conn)),
                    )
                except PluginError as exc:
                    return _redirect(CONTROL_URL, err=_action_error(t, exc.code))
                return presentation.page(request, "portrait_plugin_preview.html", conn, plan=plan)

        return await run_in_threadpool(review)

    @router.post("/confirm")
    async def confirm(request: Request) -> Response:
        form = await form_of(request)
        preview_id = str(form.get("preview_id") or "")

        def apply() -> Response:
            t = deps.translator(request)
            if service is None:
                return _redirect(CONTROL_URL, err=t("portrait_plugin.error.ineligible"))
            if not preview_id:
                return _redirect(CONTROL_URL, err=t("portrait_plugin.error.stale_preview"))
            try:
                service.confirm(preview_id)
            except PluginError as exc:
                return _redirect(CONTROL_URL, err=_action_error(t, exc.code))
            return _redirect(CONTROL_URL, msg=t("portrait_plugin.confirmed"))

        return await run_in_threadpool(apply)

    return router


def _action_error(t: Translator, code: str) -> str:
    key = f"portrait_plugin.error.{code}"
    return t(key) if t.has(key) else t("portrait_plugin.error.io_error")
