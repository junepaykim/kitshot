"""Human manager card fragments, portrait actions and the published PNG download."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from functools import partial
from typing import Literal
from urllib.parse import quote

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData

from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import publish
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.runtime.logging import logger
from kitshot.web import queries
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import form_of
from kitshot.web.messages import manual_error_text, problem_line
from kitshot.web.presentation import Presentation
from kitshot.web.responses import _redirect, _safe_next, back_to, wants_json

type Action = Literal["generate", "enable", "keep", "unlock", "choose", "publish"]


def _image_id(form: FormData, name: str) -> int:
    raw = str(form.get(name) or "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19 or int(raw) >= 2**63:
        raise ManualError("Missing or invalid image selection", "picture_changed")
    return int(raw)


def _act(
    action: Action,
    form: FormData,
    uid: int,
    career_id: int,
    conn: sqlite3.Connection,
    settings: Settings,
    deps: AppDependencies,
) -> None:
    fresh = partial(deps.settings_now, conn)
    args = (conn, career_id, uid)
    if action == "choose":
        expected = (
            None if form.get("expected_image_id") == "" else _image_id(form, "expected_image_id")
        )
        manager.choose(
            *args,
            _image_id(form, "image_id"),
            settings,
            expected_current=expected,
            active_only=True,
            read_settings=fresh,
        )
    elif action == "keep":
        manager.keep(
            *args, _image_id(form, "image_id"), settings, active_only=True, read_settings=fresh
        )
    elif action == "publish":
        selection = (
            str(form["custom_digest"])
            if form.get("custom_digest")
            else _image_id(form, "expected_image_id")
        )
        manager.publish(*args, selection, settings, active_only=True, read_settings=fresh)
    else:
        operation = {
            "enable": manager.enable,
            "generate": manager.generate,
            "unlock": manager.unlock,
        }[action]
        operation(*args, settings, active_only=True, read_settings=fresh)


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()

    @router.get("/club/manager/part", response_class=HTMLResponse)
    def manager_part(request: Request, conn: sqlite3.Connection = deps.connection) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        settings = deps.settings_now(conn)
        return presentation.fragment(
            request,
            "_club_manager.html",
            conn,
            career=career,
            settings=settings,
            managers=queries.manager_cards(conn, career, settings) if career else [],
            values=settings.values,
            here=_safe_next(request.query_params.get("next"), "/club"),
        )

    @router.post("/club/manager/{uid}/{action}")
    async def manager_action(request: Request, uid: int, action: Action) -> Response:
        form = await form_of(request)
        back = back_to(form, "/club")
        is_json = wants_json(request)

        def run() -> Response:
            with closing(deps.connect()) as conn:
                settings = deps.settings_now(conn)
                t = translator_for(request, settings)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    if not 0 <= uid < 2**63:
                        raise ManualError("Invalid manager ID", "not_manager")
                    _act(action, form, uid, career.id, conn, settings, deps)
                    if action != "publish":
                        deps.wake()
                    status, message, code = 200, t(f"manager.done.{action}"), None
                    if action in {"choose", "publish"}:
                        message += " " + t("msg.reload_hint")
                except ManualError as exc:
                    status = 409 if isinstance(exc, CareerChanged) else 400
                    message, code = manual_error_text(exc, t), exc.code
                except HTTPException as exc:
                    status, message, code = exc.status_code, exc.detail, "career_changed"
                except (publish.PublishError, OSError) as exc:
                    logger.exception("publication failed for manager %s during %s", uid, action)
                    deps.wake_publication()
                    if action != "publish":
                        deps.wake()
                    status, code = 500, "publish_failed"
                    message = t("msg.player.publish_failed", error=problem_line(str(exc), t))

                if not is_json:
                    return (
                        _redirect(back, msg=message)
                        if status == 200
                        else _redirect(back, err=message)
                    )

                # A stale selection or a failed publication can leave a different portrait
                # on the card. Show the committed state, including a choice awaiting repair.
                html = None
                if code not in {"career_changed", "not_manager"}:
                    conn.execute("BEGIN")
                    active = load_career(conn)
                    if active is None or str(active.id) != form.get("career_id"):
                        status, code, message = (
                            409,
                            "career_changed",
                            manual_error_text(CareerChanged(), t),
                        )
                    else:
                        settings = deps.settings_now(conn)
                        try:
                            cards = queries.manager_cards(conn, active, settings, uid=uid)
                            if cards:
                                html = presentation.templates.get_template(
                                    "_club_manager.html"
                                ).render(
                                    **presentation.texts(request, settings),
                                    request=request,
                                    here=back,
                                    career=active,
                                    values=settings.values,
                                    managers=cards,
                                )
                            else:
                                status, code, message = (
                                    400,
                                    "not_manager",
                                    t("manual.error.not_manager"),
                                )
                        except (publish.PublishError, OSError) as exc:
                            logger.exception("could not read the manager portrait after %s", action)
                            status, code = 500, "publish_failed"
                            message = t(
                                "msg.player.publish_failed", error=problem_line(str(exc), t)
                            )
                payload = {"ok": status == 200, "message": message, "card_html": html}
                if code:
                    payload.update(error=message, code=code)
                return JSONResponse(payload, status_code=status)

        return await run_in_threadpool(run)

    def published_png(conn: sqlite3.Connection, uid: int, career_id: str) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        if career is None or str(career.id) != career_id:
            return Response(status_code=404)
        settings = deps.settings_now(conn)
        fm = settings.paths.fm_user_dir
        if fm is None:
            return Response(status_code=404)
        person = next(
            (
                m
                for m in club_queries.human_managers(conn, career.id, settings.paths.data_dir)
                if m["unique_id"] == uid
            ),
            None,
        )
        if person is None:
            return Response(status_code=404)
        state = manager.publication_state(conn, settings, career, uid)
        if state.state != "published" or state.relative_path is None:
            return Response(status_code=404)
        root = publish.packs_root(fm.resolve())
        folder = (
            publish.custom_pack_dir(fm)
            if person["custom_portrait"]
            else publish.pack_dir(fm, career.key)
        )
        path = (fm / state.relative_path).resolve(strict=True)
        if (
            not path.is_relative_to(root)
            or path.parent != folder.resolve()
            or path != fm.resolve() / state.relative_path
            or not path.is_file()
        ):
            return Response(status_code=404)
        stream = path.open("rb")

        def chunks() -> Iterator[bytes]:
            with stream:
                yield from iter(partial(stream.read, 65536), b"")

        name = "".join(ch for ch in person["name"] if ch.isalnum() or ch in "-_ ").strip()[:100]
        filename = quote(f"{name or 'manager'}-{uid}.png", safe="")
        return StreamingResponse(
            chunks(),
            media_type="image/png",
            headers={
                "Content-Disposition": f"""attachment; filename="manager-{uid}.png"; filename*=UTF-8''{filename}""",
                "Cache-Control": "no-store",
            },
        )

    @router.get("/club/manager/{uid}/portrait.png")
    def download(
        uid: int, career_id: str = "", conn: sqlite3.Connection = deps.connection
    ) -> Response:
        try:
            return published_png(conn, uid, career_id)
        except (sqlite3.OperationalError, OSError, RuntimeError, ValueError):
            return Response(status_code=404)

    return router
