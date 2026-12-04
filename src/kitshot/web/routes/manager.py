"""Human manager card fragments, portrait actions and the published PNG download."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from functools import partial
from typing import Literal
from urllib.parse import quote, urlencode

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import FormData

from kitshot.core import manager_studio
from kitshot.core.job_records import Career
from kitshot.core.nations import NATIONS
from kitshot.core.settings_values import Settings
from kitshot.persistence import club_queries
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline import publish
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.runtime.logging import logger
from kitshot.web import live, queries
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import form_of
from kitshot.web.messages import manual_error_text, problem_line
from kitshot.web.presentation import Presentation, portrait_gender
from kitshot.web.responses import _redirect, _safe_next, back_to, wants_json

type Action = Literal["generate", "enable", "keep", "unlock", "choose", "publish"]

type StudioAction = Literal["draw", "look", "choose"]


def _image_id(form: FormData, name: str) -> int:
    raw = str(form.get(name) or "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19 or int(raw) >= 2**63:
        raise ManualError("Missing or invalid image selection", "picture_changed")
    return int(raw)


def _expected(form: FormData) -> int | None:
    return None if form.get("expected_image_id") == "" else _image_id(form, "expected_image_id")


def _studio_action(
    action: StudioAction,
    form: FormData,
    uid: int,
    career: Career,
    conn: sqlite3.Connection,
    settings: Settings,
    deps: AppDependencies,
) -> None:
    fresh = partial(deps.settings_now, conn)
    if action == "choose":
        manager.choose_draft(
            conn,
            career.id,
            career.key,
            uid,
            _image_id(form, "image_id"),
            _image_id(form, "attempt"),
            _image_id(form, "index"),
            settings,
            expected_current=_expected(form),
            read_settings=fresh,
        )
        return
    look = manager_studio.StudioLook.parse(form)
    if action == "look":
        manager.save_look(conn, career.id, uid, look, settings, read_settings=fresh)
    else:
        count = str(form.get("drafts", "4"))
        manager.draw_drafts(
            conn,
            career.id,
            uid,
            look,
            int(count) if count in ("2", "3", "4") else 0,
            settings,
            new_face=form.get("new_face") == "on",
            read_settings=fresh,
        )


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
        manager.choose(
            *args,
            _image_id(form, "image_id"),
            settings,
            expected_current=_expected(form),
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

    @router.get("/club/manager/{uid}/studio", response_class=HTMLResponse)
    @router.get("/club/manager/{uid}/studio/part", response_class=HTMLResponse)
    def studio(
        request: Request,
        uid: int,
        career_id: str | None = None,
        back: str = "/club",
        conn: sqlite3.Connection = deps.connection,
    ) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        fragment = request.url.path.endswith("/part")
        # An empty live part drops the career marker and reloads a stale page.
        missing = HTMLResponse("") if fragment else Response(status_code=404)
        if (
            career is None
            or not 0 < uid < 2**63
            or (career_id is not None and career_id != str(career.id))
        ):
            return missing
        settings = deps.settings_now(conn)
        cards = queries.manager_cards(conn, career, settings, uid=uid, studio=True)
        if not cards:
            return missing
        m = cards[0]
        gender = portrait_gender(m, settings)
        club_back = (
            _safe_next(back, "/club") if back == "/club" or back.startswith("/club?") else "/club"
        )
        base = f"/club/manager/{uid}/studio"
        params = urlencode({"career_id": career.id, "back": club_back})
        context = {
            "career": career,
            "settings": settings,
            "m": m,
            "club_back": club_back,
            "base": base,
            "here": f"{base}?{params}",
            "fragment_url": f"{base}/part?{params}",
            "look": club_queries.manager_look(conn, career.id, uid),
            "gender": gender,
            "nation": NATIONS.get(m["nation"]),
            "outfits": manager_studio.OUTFITS,
            "facial_hair": manager_studio.FACIAL_HAIR,
            "hairstyles": manager_studio.MAN_HAIR_STYLES
            if gender == "man"
            else manager_studio.WOMAN_HAIR_STYLES,
            "expressions": manager_studio.EXPRESSIONS,
        }
        if fragment:
            return presentation.fragment(request, "_manager_studio.html", conn, **context)
        return presentation.page(
            request,
            "manager_studio.html",
            conn,
            manager_rev=live.manager_revision(conn, career.id),
            **context,
        )

    @router.post("/club/manager/{uid}/studio/{action}")
    async def studio_action(request: Request, uid: int, action: StudioAction) -> Response:
        return await handle_action(request, uid, action, studio=True)

    @router.post("/club/manager/{uid}/{action}")
    async def manager_action(request: Request, uid: int, action: Action) -> Response:
        return await handle_action(request, uid, action, studio=False)

    async def handle_action(
        request: Request, uid: int, action: Action | StudioAction, *, studio: bool
    ) -> Response:
        form = await form_of(request)
        back = back_to(form, f"/club/manager/{uid}/studio" if studio else "/club")
        is_json = wants_json(request)

        def run() -> Response:
            with closing(deps.connect()) as conn:
                settings = deps.settings_now(conn)
                t = translator_for(request, settings)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    if not 0 <= uid < 2**63:
                        raise ManualError("Invalid manager ID", "not_manager")
                    if studio:
                        _studio_action(action, form, uid, career, conn, settings, deps)
                    else:
                        _act(action, form, uid, career.id, conn, settings, deps)
                    if action not in {"publish", "look"}:
                        deps.wake()
                    status, message, code = (
                        200,
                        t(f"studio.done.{action}" if studio else f"manager.done.{action}"),
                        None,
                    )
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
                if not studio and code not in {"career_changed", "not_manager"}:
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
