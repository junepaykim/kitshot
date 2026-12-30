"""Compose the local web UI with isolated services, templates, security and routers."""

from __future__ import annotations

import mimetypes

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from kitshot.web.context import AppContext, SetupState
from kitshot.web.dependencies import AppDependencies
from kitshot.web.errors import install_error_pages
from kitshot.web.presentation import HERE, Presentation, create_templates, static_version
from kitshot.web.routes import (
    assets,
    club,
    custom_portraits,
    cutout,
    dashboard,
    gallery,
    hardware,
    live,
    log,
    manager,
    players,
    portrait_plugin,
    review,
    settings,
    setup,
    storage,
    update,
)
from kitshot.web.security import install_security

__all__ = ["HERE", "AppContext", "SetupState", "close_streams", "create_app", "static_version"]


def create_app(ctx: AppContext) -> FastAPI:
    # FastAPI's own telemetry is off; nothing leaves this PC (AGENTS.md hard rule 6).
    app = FastAPI(
        title="Kitshot",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        telemetry={"tracing": False, "metrics": False, "logs": False, "auto_configure": False},
    )
    # Windows's registry can map .svg to another type, which "nosniff" then refuses.
    mimetypes.add_type("image/svg+xml", ".svg")
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    templates = create_templates()
    deps = AppDependencies(ctx)
    app.state.closing = deps.closing
    install_security(app, templates)
    presentation = Presentation(deps, templates)
    install_error_pages(app, deps, presentation)

    app.include_router(dashboard.create_router(deps, presentation))
    app.include_router(club.create_router(deps, presentation))
    app.include_router(manager.create_router(deps, presentation))
    app.include_router(log.create_router(deps, presentation))
    app.include_router(setup.create_router(deps))
    app.include_router(gallery.create_router(deps, presentation))
    app.include_router(players.create_router(deps, presentation))
    app.include_router(custom_portraits.create_router(deps))
    app.include_router(review.create_router(deps, presentation))
    app.include_router(settings.create_router(deps, presentation))
    app.include_router(cutout.create_router(deps, presentation))
    app.include_router(hardware.create_router(deps, presentation))
    app.include_router(portrait_plugin.create_router(deps, presentation))
    app.include_router(update.create_router(deps, presentation))
    app.include_router(storage.create_router(deps, presentation))
    app.include_router(assets.create_router(deps))
    app.include_router(live.create_router(deps))

    return app


def close_streams(app: FastAPI) -> None:
    """End the live event streams (Phase 12d) so the server can stop at once: an open page
    would otherwise hold it until its stream ends."""
    closing = getattr(app.state, "closing", None)
    if closing is not None:
        closing.set()
