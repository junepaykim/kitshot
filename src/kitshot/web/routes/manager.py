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
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from kitshot.core import manager_prompt, manager_studio
from kitshot.core.job_records import Career
from kitshot.core.kit_values import Kit, KitSource
from kitshot.core.nations import NATIONS
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.i18n import Translator
from kitshot.persistence import club_queries
from kitshot.persistence.jobs import load_career
from kitshot.pipeline import custom_portraits, publish
from kitshot.pipeline import manager_portrait as manager
from kitshot.pipeline.manual import CareerChanged, ManualError
from kitshot.pipeline.portrait_setup import studio_preview
from kitshot.runtime.logging import logger
from kitshot.web import live
from kitshot.web.dependencies import AppDependencies, form_career, translator_for
from kitshot.web.forms import form_of
from kitshot.web.messages import manual_error_text, problem_line
from kitshot.web.portrait_plugin import CONTROL_URL
from kitshot.web.presentation import Presentation
from kitshot.web.queries import kits as kits_reads
from kitshot.web.queries import manager as manager_reads
from kitshot.web.queries import portraits as portraits_reads
from kitshot.web.responses import _redirect, back_to, wants_json

type Action = Literal[
    "generate",
    "enable",
    "keep",
    "unlock",
    "choose",
    "publish",
    "draw",
    "choose_draft",
    "revert",
    "import-portrait",
]

_DRAFT_COUNTS_BY_FORM_VALUE = {str(count): count for count in manager.DRAFT_COUNTS}


def _image_id(form: FormData, name: str) -> int:
    raw = str(form.get(name) or "")
    if not raw.isascii() or not raw.isdecimal() or len(raw) > 19 or int(raw) >= 2**63:
        raise ManualError("Missing or invalid image selection", "picture_changed")
    return int(raw)


def _expected(form: FormData) -> int | str | None:
    if digest := form.get("custom_digest"):
        return str(digest)
    return None if form.get("expected_image_id") == "" else _image_id(form, "expected_image_id")


async def _import_form(request: Request) -> FormData:
    """Bound multipart spooling for both fixed-length and streamed requests."""

    async def bounded_body():
        size = 0
        async for chunk in request.stream():
            size += len(chunk)
            if size > custom_portraits.MAX_MULTIPART_BYTES:
                raise custom_portraits.CustomPortraitError("too_large")
            yield chunk

    if not request.headers.get("content-type", "").lower().startswith("multipart/form-data"):
        raise custom_portraits.CustomPortraitError("invalid_image")
    try:
        return await MultiPartParser(
            request.headers, bounded_body(), max_files=1, max_fields=8, max_part_size=8192
        ).parse()
    except MultiPartException as exc:
        raise custom_portraits.CustomPortraitError("invalid_image") from exc


def _studio_form(form: FormData) -> manager_studio.StudioSettings:
    return manager_studio.StudioSettings(
        gender=form.get("gender"),
        outfit_prompt=form.get("outfit_prompt", form.get("prompt", "")),
        appearance_prompt=form.get("appearance_prompt"),
    )


def _act(
    action: Action,
    form: FormData,
    uid: int,
    career: Career,
    conn: sqlite3.Connection,
    settings: Settings,
    deps: AppDependencies,
) -> None:
    fresh = partial(deps.settings_now, conn)
    args = (conn, career.id, uid)
    if action == "draw":
        count = str(form.get("drafts", manager.DEFAULT_DRAFT_COUNT))
        studio = _studio_form(form)
        manager.draw_drafts(
            *args,
            studio,
            _DRAFT_COUNTS_BY_FORM_VALUE.get(count, 0),
            settings,
            new_face=form.get("face") == "new",
            read_settings=fresh,
        )
    elif action == "choose_draft":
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
    elif action == "import-portrait":
        upload = form.get("image")
        if not isinstance(upload, UploadFile):
            raise custom_portraits.CustomPortraitError("invalid_image")
        manager.import_portrait(
            *args,
            upload.file.read(custom_portraits.MAX_UPLOAD_BYTES + 1),
            settings,
            expected_current=_expected(form),
            read_settings=fresh,
        )
    elif action == "revert":
        manager.revert(*args, settings, expected_current=_expected(form), read_settings=fresh)
    elif action == "choose":
        manager.choose(
            *args,
            str(form["image_digest"]) if form.get("image_digest") else _image_id(form, "image_id"),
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


def _kit_with_source(club_id: int | None, settings: Settings) -> tuple[Kit, KitSource]:
    """Use the same current home kit, including installed packs, as the portrait worker."""
    shirts, source = kits_reads.club_kits_with_source(club_id, settings)
    return shirts.home, source


def _preset_home(kit: tuple[Kit, KitSource]) -> Kit:
    home, source = kit
    return manager_prompt.NEUTRAL_KIT if source == "fallback" else home


def _presets(
    conn: sqlite3.Connection,
    t: Translator,
    model_key: str,
    home: Kit = manager_prompt.NEUTRAL_KIT,
    auto: str = "",
) -> list[dict]:
    resolve = partial(manager_prompt.resolve_outfit, home=home, model_key=model_key)
    return [
        {
            "id": p.id,
            "name": t(f"manager.preset.{p.id}"),
            "prompt": resolve(p.prompt) if p.prompt else auto,
            "builtin": True,
        }
        for p in manager_studio.BUILTIN_PRESETS
    ] + [dict(p, prompt=resolve(p["prompt"]), builtin=False) for p in manager.list_presets(conn)]


def _card_context(
    conn: sqlite3.Connection,
    career: Career,
    settings: Settings,
    m: dict,
    t: Translator,
    *,
    show_studio: bool = False,
    plugin_available: bool = False,
) -> dict:
    uid = m["unique_id"]
    kit = _kit_with_source(m["club_id"], settings)
    studio = manager_studio.StudioSettings(
        portraits_reads.portrait_gender(m, settings), m["outfit_prompt"], m["appearance_prompt"]
    )
    preview = studio_preview(conn, career, uid, studio, settings, kit=kit)
    home = _preset_home(kit)
    active_appearance = None
    new_face = False
    if m["current"] and not m["custom_portrait"]:
        active_appearance = m["current"]["appearance_prompt"]
        active_gender = m["current"]["gender"]
        if active_appearance is None:
            # Portraits drawn before separate fields used their selected character sheet.
            active_appearance = preview.appearance_defaults.get(
                active_gender, preview.appearance_defaults[preview.gender]
            )
        new_face = (active_gender and active_gender != preview.gender) or (
            active_appearance != preview.appearance_prompt
        )
    prompt = preview.prompt
    if show_studio:
        # The submitted outfit is editable, while an automatic appearance stays implicit.
        submitted = manager_studio.StudioSettings(
            preview.gender, preview.outfit_prompt, studio.appearance_prompt
        )
        if new_face or submitted != studio:
            prompt = studio_preview(
                conn, career, uid, submitted, settings, kit=kit, new_face=new_face
            ).prompt
    auto, _ = manager_prompt.automatic_outfit(
        home,
        career.key,
        uid,
        m["age"],
        model_key=preview.model_key,
        female=preview.gender == "woman",
    )
    presets = _presets(conn, t, preview.model_key, home, auto)
    staff_model_name = IMAGE_MODELS[preview.model_key].name
    return {
        "plugin_available": plugin_available,
        "plugin_system_url": CONTROL_URL,
        "career": career,
        "settings": settings,
        "m": m,
        "here": f"/manager?uid={uid}",
        "values": settings.values,
        "nation": NATIONS.get(m["nation"]),
        "base": f"/manager/{uid}",
        "gender": preview.gender,
        "appearance_defaults": preview.appearance_defaults,
        "outfit_prompt": preview.outfit_prompt,
        "appearance_prompt": preview.appearance_prompt,
        "assembled_prompt_preview": prompt.positive,
        "staff_model_name": staff_model_name,
        "staff_model_text": t("manager.staff_model", model=staff_model_name),
        "draft_counts": manager.DRAFT_COUNTS,
        "default_draft_count": manager.DEFAULT_DRAFT_COUNT,
        "preview_context": (
            preview.version,
            preview.model_key,
            settings.style.framing,
            settings.style.palette_mode,
            settings.style.face_realism,
        ),
        "new_face": new_face,
        "active_appearance": active_appearance,
        "presets": presets,
        "preset_prompts": {str(p["id"]): p["prompt"] for p in presets},
    }


def create_router(deps: AppDependencies, presentation: Presentation) -> APIRouter:
    router = APIRouter()

    @router.get("/manager", response_class=HTMLResponse)
    def my_manager(
        request: Request, uid: int | None = None, conn: sqlite3.Connection = deps.connection
    ) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        settings = deps.settings_now(conn)
        cards = manager_reads.manager_cards(conn, career, settings) if career else []
        if not cards:
            return presentation.page(
                request, "my_manager.html", conn, career=career, settings=settings, m=None
            )
        m = next((card for card in cards if card["unique_id"] == uid), cards[0])
        return presentation.page(
            request,
            "my_manager.html",
            conn,
            **_card_context(
                conn,
                career,
                settings,
                m,
                translator_for(request, settings),
                show_studio=True,
                plugin_available=deps.ctx.portrait_plugin is not None,
            ),
            managers=cards,
            manager_rev=live.manager_revision(conn, career.id),
        )

    @router.get("/manager/part", response_class=HTMLResponse)
    def manager_part(
        request: Request, uid: int, career_id: str, conn: sqlite3.Connection = deps.connection
    ) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        if not career or str(career.id) != career_id or not 0 < uid < 2**32:
            return HTMLResponse("")
        settings = deps.settings_now(conn)
        cards = manager_reads.manager_cards(conn, career, settings, uid=uid)
        if not cards:
            return HTMLResponse("")
        response = presentation.fragment(
            request,
            "_my_manager_cards.html",
            conn,
            **_card_context(
                conn,
                career,
                settings,
                cards[0],
                translator_for(request, settings),
                plugin_available=deps.ctx.portrait_plugin is not None,
            ),
        )

        response.headers["X-Manager-Revision"] = live.manager_revision(conn, career.id)
        return response

    @router.get("/manager/presets")
    def presets(request: Request, conn: sqlite3.Connection = deps.connection) -> dict:
        settings = deps.settings_now(conn)
        model_key = settings.style.model_for(staff=True, media_role=None)
        return {"presets": _presets(conn, translator_for(request, settings), model_key)}

    @router.post("/manager/presets")
    async def create_preset(request: Request) -> Response:
        return await preset_action(request, None)

    @router.delete("/manager/presets/{preset_id:int}")
    @router.post("/manager/presets/{preset_id:int}/delete")
    async def delete_preset(request: Request, preset_id: int) -> Response:
        return await preset_action(request, preset_id)

    async def preset_action(request: Request, preset_id: int | None) -> Response:
        form = await form_of(request)
        back = back_to(form, "/manager")

        def run() -> Response:
            with closing(deps.connect()) as conn:
                settings = deps.settings_now(conn)
                t = translator_for(request, settings)
                try:
                    if preset_id is None:
                        home = manager_prompt.NEUTRAL_KIT
                        if form.get("manager_uid"):
                            career = form_career(conn, form.get("career_id"), t)
                            uid = _image_id(form, "manager_uid")
                            person = manager.studio_person(conn, career.id, uid)
                            home = _preset_home(_kit_with_source(person["club_id"], settings))
                        preset = manager.create_preset(
                            conn, form.get("name", ""), _studio_form(form).outfit_prompt
                        )
                        preset["prompt"] = manager_prompt.resolve_outfit(
                            preset["prompt"],
                            home,
                            model_key=settings.style.model_for(staff=True, media_role=None),
                        )
                        payload = {"ok": True, "preset": dict(preset, builtin=False)}
                        message = t("manager.done.preset_saved")
                    else:
                        manager.delete_preset(conn, preset_id)
                        payload = {"ok": True}
                        message = t("manager.done.preset_deleted")
                except ManualError as exc:
                    message = manual_error_text(exc, t)
                    if wants_json(request):
                        return JSONResponse(
                            {"ok": False, "message": message, "code": exc.code}, status_code=400
                        )
                    return _redirect(back, err=message)
                return (
                    JSONResponse(payload) if wants_json(request) else _redirect(back, msg=message)
                )

        return await run_in_threadpool(run)

    @router.post("/manager/{uid:int}/preview")
    async def prompt_preview(request: Request, uid: int) -> Response:
        form = await form_of(request)

        def run() -> Response:
            with closing(deps.connect()) as conn:
                conn.execute("BEGIN")
                settings = deps.settings_now(conn)
                t = translator_for(request, settings)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    if not 0 < uid < 2**32:
                        raise ManualError("Invalid manager ID", "not_manager")
                    person = manager.studio_person(conn, career.id, uid)
                    studio = _studio_form(form)
                    if studio.gender is None:
                        raise ManualError(t("manual.error.studio_gender"), "studio_gender")
                    preview = studio_preview(
                        conn,
                        career,
                        uid,
                        studio,
                        settings,
                        kit=_kit_with_source(person["club_id"], settings),
                        new_face=form.get("face") == "new",
                    )
                    return JSONResponse(
                        {
                            "ok": True,
                            "model_key": preview.model_key,
                            "face_realism": settings.style.face_realism,
                            "assembled_prompt_preview": preview.prompt.positive,
                            "default_appearance_prompt": preview.appearance_defaults[
                                preview.gender
                            ],
                        }
                    )
                except ManualError as exc:
                    return JSONResponse(
                        {"ok": False, "code": exc.code, "message": manual_error_text(exc, t)},
                        status_code=409 if isinstance(exc, CareerChanged) else 400,
                    )

        return await run_in_threadpool(run)

    @router.post("/manager/{uid:int}/{action}")
    async def manager_action(request: Request, uid: int, action: Action) -> Response:
        try:
            form = (
                await _import_form(request)
                if action == "import-portrait"
                else await form_of(request)
            )
        except custom_portraits.CustomPortraitError as exc:
            t = await run_in_threadpool(deps.translator, request)
            return JSONResponse(
                {"ok": False, "code": exc.code, "message": t(f"custom_api.{exc.code}")},
                status_code=413 if exc.code == "too_large" else 400,
            )
        back = f"/manager?uid={uid}"
        is_json = wants_json(request)

        def run() -> Response:
            with closing(deps.connect()) as conn:
                settings = deps.settings_now(conn)
                t = translator_for(request, settings)
                try:
                    career = form_career(conn, form.get("career_id"), t)
                    if not 0 <= uid < 2**63:
                        raise ManualError("Invalid manager ID", "not_manager")
                    _act(action, form, uid, career, conn, settings, deps)
                    if action != "publish":
                        deps.wake()
                    status, message, code = (
                        200,
                        t(f"manager.done.{action}"),
                        None,
                    )
                    if action in {"choose", "choose_draft", "revert", "publish", "import-portrait"}:
                        message += " " + t("msg.reload_hint")
                except custom_portraits.CustomPortraitError as exc:
                    status = 413 if exc.code == "too_large" else 400
                    message, code = t(f"custom_api.{exc.code}"), exc.code
                except publish.FolderNotSetError:
                    status, code, message = 409, "no_folder", t("custom_api.no_folder")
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
                card_identity = {}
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
                            cards = manager_reads.manager_cards(conn, active, settings, uid=uid)
                            if cards:
                                html = presentation.templates.get_template(
                                    "_my_manager_cards.html"
                                ).render(
                                    **presentation.texts(request, settings),
                                    request=request,
                                    **_card_context(
                                        conn,
                                        active,
                                        settings,
                                        cards[0],
                                        t,
                                        plugin_available=deps.ctx.portrait_plugin is not None,
                                    ),
                                )
                                card_identity = {
                                    "career_id": active.id,
                                    "manager_uid": uid,
                                    "manager_rev": live.manager_revision(conn, active.id),
                                }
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
                payload = {
                    "ok": status == 200,
                    "message": message,
                    "card_html": html,
                    **card_identity,
                }
                if code:
                    payload.update(error=message, code=code)
                return JSONResponse(payload, status_code=status)

        try:
            return await run_in_threadpool(run)
        finally:
            await form.close()

    @router.get("/manager/{uid:int}/imports/{digest}.png")
    def archived_upload(
        uid: int, digest: str, career_id: str = "", conn: sqlite3.Connection = deps.connection
    ) -> Response:
        conn.execute("BEGIN")
        career = load_career(conn)
        if not career or str(career.id) != career_id or not 0 < uid < 2**32:
            return Response(status_code=404)
        png = club_queries.fetch_manager_import(conn, career.id, uid, digest)
        return (
            Response(png, media_type="image/png", headers={"Cache-Control": "private, no-cache"})
            if png is not None
            else Response(status_code=404)
        )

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

    @router.get("/manager/{uid}/portrait.png")
    def download(
        uid: int, career_id: str = "", conn: sqlite3.Connection = deps.connection
    ) -> Response:
        try:
            return published_png(conn, uid, career_id)
        except (sqlite3.OperationalError, OSError, RuntimeError, ValueError):
            return Response(status_code=404)

    return router
