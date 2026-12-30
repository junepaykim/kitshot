"""Hardware detection, recommendations and explicit settings auto-configuration."""

from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core import presets
from kitshot.persistence.settings import SettingsError, load_defaults
from kitshot.pipeline import settings_history
from kitshot.setup import hardware
from kitshot.setup.gpu_backend import COMPATIBILITY_URL
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import describe_key, form_of, value_text
from kitshot.web.messages import settings_error_text
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, back_to
from kitshot.web.settings_view import outcome_message


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    settings_now = deps.settings_now
    page = presentation.page
    wake = deps.wake

    graphics_card = deps.card.get  # asked once per app, shared with the dashboard's guide

    @router.get("/hardware", response_class=HTMLResponse)
    async def hardware_page(request: Request) -> Response:
        found = await run_in_threadpool(graphics_card, request.query_params.get("again") == "1")

        def render() -> Response:
            guide.preselect_model(deps)
            conn = deps.connect()
            try:
                current = settings_now(conn)
                t = deps.translator(request, conn)
                defaults = load_defaults(ctx.defaults_path)
                preset = hardware.recommend(
                    found.vram_gib if found and found.has_gpu else None,
                    experimental=bool(found and found.experimental),
                    models=current.style.active_models(),
                )
                lines = [
                    {
                        "label": describe_key(c.key, t),
                        "before": value_text(c.before, t, c.key),
                        "after": value_text(c.after, t, c.key),
                        "default": value_text(defaults[c.key], t, c.key),
                    }
                    for c in hardware.changes(preset, current.values)
                ]
                setup = ctx.setup(current)
                return page(
                    request,
                    "hardware.html",
                    conn,
                    settings=current,
                    card=found,
                    setup=setup,
                    **guide.model_context(deps, conn, current, setup=setup),
                    preset=preset,
                    lines=lines,
                    vc_runtime_url=hardware.VC_RUNTIME_URL,
                    amd_url=COMPATIBILITY_URL,
                )
            finally:
                conn.close()

        return await run_in_threadpool(render)

    @router.post("/settings/auto-configure")
    async def auto_configure(request: Request) -> Response:
        """The preset for this PC's card, as one settings change that one Undo reverts. Only
        picture settings: never the group thresholds (user, 2026-11-13). From the dashboard's
        first-run guide it goes back there (`next`)."""
        form = await form_of(request)
        done = back_to(form, "/settings")
        found = await run_in_threadpool(graphics_card)
        t = await run_in_threadpool(deps.translator, request)

        def run() -> Response:
            if found is not None and found.problem == hardware.VC_RUNTIME:
                return _redirect(
                    "/hardware", err=t("msg.hardware.vc_runtime", url=hardware.VC_RUNTIME_URL)
                )
            if found is not None and found.blocked:
                why = t(f"hardware.{found.problem_key}", **found.problem_values)
                return _redirect("/hardware", err=t("msg.hardware.card_blocked", why=why))
            if found is None or not found.has_gpu:
                why = found.reason if found else t("hardware.cannot_ask")
                return _redirect("/hardware", err=t("msg.hardware.no_card", why=why))
            preset = hardware.recommend(found.vram_gib)
            conn = deps.connect()
            try:
                outcome = settings_history.save(
                    conn,
                    preset.changes,
                    label="auto-configure",
                    preset_keys=preset.changes.keys(),
                    quality_preset=preset.name if preset.name in presets.QUALITY else None,
                    defaults_path=ctx.defaults_path,
                )
            except SettingsError as exc:
                said = settings_error_text(str(exc), t)
                return _redirect("/hardware", err=t("msg.settings.not_done", error=said))
            finally:
                conn.close()
            if not outcome.changed:
                return _redirect(done, msg=t("msg.hardware.suits", card=found.name))
            wake()
            return _redirect(
                done,
                msg=t(
                    "msg.hardware.configured",
                    card=found.name,
                    preset=t(f"hardware.preset.{preset.name}.title"),
                    outcome=outcome_message("saved", outcome, t, ctx.defaults_path),
                ),
            )

        def locked_run() -> Response:
            with guide.model_lock(deps):
                return run()

        return await run_in_threadpool(locked_run)

    return router
