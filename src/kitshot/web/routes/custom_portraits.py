"""Upload, inspect and release a career's hand-picked FM portraits."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from functools import partial
from io import BytesIO
from typing import Annotated

from fastapi import APIRouter, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, Response
from PIL import Image
from starlette.concurrency import run_in_threadpool

from kitshot.i18n import Translator
from kitshot.persistence.db import active_career_id
from kitshot.persistence.player_queries import portrait_search
from kitshot.persistence.settings import load_model_cache_dir
from kitshot.pipeline import custom_portraits as portraits
from kitshot.pipeline.publish import FolderNotSetError, PublishError
from kitshot.runtime.logging import logger
from kitshot.web.dependencies import AppDependencies

PlayerID = Annotated[int, Path(ge=1, le=0xFFFFFFFF)]
CareerID = Annotated[int, Query(ge=1, le=2**63 - 1)]


def _check_career(conn: sqlite3.Connection, career_id: int, t: Translator) -> None:
    if active_career_id(conn) != career_id:
        raise HTTPException(409, t("manual.error.career_changed"))


async def _image_body(request: Request) -> bytes:
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > portraits.MAX_UPLOAD_BYTES:
            raise portraits.CustomPortraitError("too_large")
        body.extend(chunk)
    return bytes(body)


def _problem(exc: portraits.CustomPortraitError, t: Translator) -> JSONResponse:
    if exc.code == "career_changed":
        return _error(t("manual.error.career_changed"), 409)
    return _error(t(f"custom_api.{exc.code}"), 413 if exc.code == "too_large" else 400)


def _error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"ok": False, "error": message}, status_code=status)


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter(prefix="/custom-portraits")
    Conn = deps.connection

    @router.get("/search")
    def search(
        request: Request,
        career_id: CareerID,
        q: Annotated[str, Query(max_length=160)],
        conn: sqlite3.Connection = Conn,
    ) -> dict:
        _check_career(conn, career_id, deps.translator(request, conn))
        return {"players": portrait_search(conn, career_id, q)}

    @router.get("/{uid}/image", response_class=Response)
    def image(
        uid: PlayerID,
        career_id: CareerID,
        request: Request,
        size: Annotated[int, Query(ge=1, le=512)] | None = None,
        conn: sqlite3.Connection = Conn,
    ) -> Response:
        _check_career(conn, career_id, deps.translator(request, conn))
        row = conn.execute(
            "SELECT digest, png FROM custom_portraits WHERE career_id = ? AND unique_id = ?",
            (career_id, uid),
        ).fetchone()
        if row is None:
            raise HTTPException(404)
        headers = {
            "Cache-Control": "private, no-cache",
            "ETag": f'"{row["digest"]}-{size or "full"}"',
        }
        if request.headers.get("if-none-match") == headers["ETag"]:
            return Response(status_code=304, headers=headers)
        if size is not None:
            with Image.open(BytesIO(row["png"])) as source:
                source.thumbnail((size, size), Image.Resampling.LANCZOS)
                out = BytesIO()
                source.save(out, format="WEBP", quality=85)
            return Response(out.getvalue(), media_type="image/webp", headers=headers)
        return Response(row["png"], media_type="image/png", headers=headers)

    def texts(request: Request, career_id: int) -> Translator:
        with closing(deps.connect()) as conn:
            t = deps.translator(request, conn)
            _check_career(conn, career_id, t)
            return t

    @router.post("/preview", response_class=Response)
    async def preview(request: Request, career_id: CareerID) -> Response:
        try:
            t = await run_in_threadpool(texts, request, career_id)
        except HTTPException as exc:
            return _error(str(exc.detail), exc.status_code)
        try:
            data = await _image_body(request)
            folder = await run_in_threadpool(load_model_cache_dir, deps.ctx.defaults_path)
            png = await run_in_threadpool(
                partial(
                    portraits.normalize_picture,
                    data,
                    remove_background=True,
                    model_cache_dir=folder,
                )
            )
        except portraits.CustomPortraitError as exc:
            return _problem(exc, t)
        return Response(png, media_type="image/png", headers={"Cache-Control": "no-store"})

    def apply(career_id: int, uid: int, png: bytes | None, t: Translator) -> JSONResponse:
        with closing(deps.connect()) as conn:
            settings_now = partial(deps.settings_now, conn)
            args = (conn, settings_now(), career_id, uid)
            try:
                if png is None:
                    portraits.clear_portrait(*args, read_settings=settings_now)
                else:
                    portraits.set_portrait(*args, png, read_settings=settings_now)
            except portraits.CustomPortraitError as exc:
                return _problem(exc, t)
            except FolderNotSetError:
                return _error(t("custom_api.no_folder"), 409)
            except portraits.PublicationPendingError as exc:
                logger.warning("Custom portrait publication pending for %s: %s", uid, exc)
                deps.wake_publication()
                deps.wake()
                return JSONResponse(
                    {"ok": True, "message": t("custom_api.pending")}, status_code=202
                )
            except (OSError, PublishError) as exc:
                logger.error("Custom portrait publication failed for %s", uid, exc_info=exc)
                return _error(t("custom_api.publish_failed"), 503)
        deps.wake()
        key = "custom_api.removed" if png is None else "custom_api.saved"
        return JSONResponse({"ok": True, "message": t(key)})

    @router.post("/{uid}")
    async def save(
        request: Request, uid: PlayerID, career_id: CareerID, remove_background: bool = False
    ) -> Response:
        try:
            t = await run_in_threadpool(texts, request, career_id)
        except HTTPException as exc:
            return _error(str(exc.detail), exc.status_code)
        try:
            data = await _image_body(request)
            folder = (
                await run_in_threadpool(load_model_cache_dir, deps.ctx.defaults_path)
                if remove_background
                else None
            )
            png = await run_in_threadpool(
                partial(
                    portraits.normalize_picture,
                    data,
                    remove_background=remove_background,
                    model_cache_dir=folder,
                )
            )
        except portraits.CustomPortraitError as exc:
            return _problem(exc, t)
        return await run_in_threadpool(apply, career_id, uid, png, t)

    @router.post("/{uid}/remove")
    def remove(request: Request, uid: PlayerID, career_id: CareerID) -> Response:
        return apply(career_id, uid, None, deps.translator(request))

    return router
