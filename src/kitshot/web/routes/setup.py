"""Setup routes and their app-local helpers."""

from __future__ import annotations

import os
from contextlib import closing, nullcontext
from functools import partial
from hmac import compare_digest
from pathlib import Path
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import RedirectResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.i18n import Translator
from kitshot.persistence.settings import (
    SettingsError,
    load_model_cache_dir,
    load_paths,
    load_settings,
    local_label,
    local_path,
)
from kitshot.platform import platform_info
from kitshot.setup import cleanup, folder_setup
from kitshot.setup.model_download import DownloadPlanChanged
from kitshot.setup.models import HubCache, ModelDownload, download_token, gigabytes, hub_cache_root
from kitshot.web import guide
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.messages import problem_line
from kitshot.web.responses import _redirect, back_to


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    wake = deps.wake

    def folder_back(target: str, text: str, err: str, field: str = "folder") -> RedirectResponse:
        """Back to the page with the error, and the folder as typed in `field`, so it can be
        corrected. A tab named after `#` stays (Settings' System tab, Phase 17k)."""
        parts = urlsplit(target)
        params = [
            p
            for p in parts.query.split("&")
            if p and not p.startswith(("msg=", "err=", f"{field}="))
        ]
        params += [f"err={quote(err)}", f"{field}={quote(text)}"]
        return RedirectResponse(parts._replace(query="&".join(params)).geturl(), status_code=303)

    def use_folder(text: str, back: str, t: Translator) -> Response:
        """Check the folder, write it to the local file, and use it at once."""
        kind = ctx.platform or platform_info.current()
        check = folder_setup.check_folder(text, kind, folder_setup.RealDisk())
        if check.folder is None:
            return folder_back(back, text, t("msg.folder.not_fm", why=check.message))
        try:  # a model folder chosen first must not end up inside FM27's (FEAT-015)
            models_in = load_model_cache_dir(ctx.defaults_path, check=False)
        except SettingsError:
            models_in = None  # the write below reports an unreadable file
        if models_in is not None and folder_setup.inside_fm(models_in, check.folder, kind):
            why = t("msg.model_folder.holds_models", folder=models_in)
            return folder_back(back, text, why)
        target = local_path(ctx.defaults_path)
        try:
            folder_setup.write_local_path(
                target, "fm_user_dir", folder_setup.value_to_write(check.folder, kind)
            )
            now = load_settings(defaults_path=ctx.defaults_path)
        except (folder_setup.LocalFileError, OSError, SettingsError) as exc:
            return folder_back(
                back,
                text,
                t(
                    "msg.folder.not_saved",
                    file=local_label(ctx.defaults_path),
                    error=problem_line(str(exc), t),
                ).strip(),
            )
        if now.paths.fm_user_dir is None:  # cannot happen unless the file was changed meanwhile
            return folder_back(back, text, t("msg.folder.no_effect"))
        if ctx.poller is not None:
            ctx.poller.wake()
        syncing = ctx.syncer is not None and ctx.syncer.start()
        wake()
        note = f"{check.message} " if check.message else ""
        then = t(
            "msg.folder.reading"
            if syncing
            else "msg.folder.press_sync"
            if ctx.syncer is not None
            else "msg.folder.next_sync"
        )
        return _redirect(
            back,
            msg=note
            + t(
                "msg.folder.saved",
                folder=now.paths.fm_user_dir,
                file=local_label(ctx.defaults_path),
                then=then,
            ),
        )

    @router.post("/setup/folder")
    async def setup_folder(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        text = str(form.get("folder") or "")
        t = await run_in_threadpool(deps.translator, request)
        return await run_in_threadpool(use_folder, text, back, t)

    @router.post("/setup/browse")
    async def setup_browse(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        t = await run_in_threadpool(deps.translator, request)
        if ctx.browse is None:
            return _redirect(back, err=t("msg.folder.no_browse"))
        start = str(form.get("folder") or "").strip() or None
        chosen = await run_in_threadpool(ctx.browse, start)
        if not chosen:
            return _redirect(back, msg=t("msg.folder.none_chosen"))
        return await run_in_threadpool(use_folder, chosen, back, t)

    def model_folder_busy(t: Translator) -> str | None:
        """Why the model folder cannot change now (FEAT-015): a download writes into it, or a
        portrait is being drawn with its files."""
        if ctx.download is not None and ctx.download.status().running:
            return t("msg.model_folder.downloading")
        status = ctx.worker.status() if ctx.worker is not None else None
        if status is not None and (status.current is not None or status.state == "running"):
            return t("msg.model_folder.drawing")
        return None

    def old_files_note(old: Path, new: Path, t: Translator) -> str:
        """Kitshot's model files left in the Hub folder used before (Decision 1-A): named, never
        moved or deleted. Nothing when it is the same folder spelled otherwise."""
        try:
            if old == new or (old.exists() and new.exists() and os.path.samefile(old, new)):
                return ""
        except OSError:
            pass
        cache = HubCache(old)
        folders = cleanup.model_folders(cache)
        if not folders:
            return ""
        size = sum(cleanup.folder_size(f) for f in folders)
        return " " + t("msg.model_folder.old_files", folder=old, size=gigabytes(size))

    def use_model_folder(text: str | None, back: str, t: Translator) -> Response:
        guard = ctx.download.idle_guard() if ctx.download is not None else nullcontext(True)
        with guard as idle:
            if not idle:
                return folder_back(
                    back, text or "", t("msg.model_folder.downloading"), "model_folder"
                )
            return apply_model_folder(text, back, t)

    def apply_model_folder(text: str | None, back: str, t: Translator) -> Response:
        """Check the model folder, make it, write it to the local file, and start the worker's
        processes again so they use it (FEAT-015). `text` None: back to the default."""
        field = "model_folder"
        if (busy := model_folder_busy(t)) is not None:
            return folder_back(back, text or "", busy, field)
        kind = ctx.platform or platform_info.current()
        try:
            paths = load_paths(ctx.defaults_path)
            old = paths.model_cache_dir
        except SettingsError as exc:
            if text is not None:
                return folder_back(back, text, problem_line(str(exc), t), field)
            # Reset always works, even with a model folder the settings now refuse.
            paths = None
            old = load_model_cache_dir(ctx.defaults_path, check=False)
        old_hub = hub_cache_root(model_cache_dir=old)
        note = ""
        value = ""
        if text is not None:
            assert paths is not None
            check = folder_setup.check_model_folder(
                text, kind, folder_setup.RealDisk(), fm_user_dir=paths.fm_user_dir
            )
            if check.folder is None:
                why = t(f"msg.model_folder.{check.problem}", **check.values)
                return folder_back(back, text, why, field)
            try:
                Path(check.folder).mkdir(parents=True, exist_ok=True)
            except OSError:
                why = t("msg.model_folder.not_writable", folder=str(check.folder))
                return folder_back(back, text, why, field)
            if check.problem == "hub":
                note = t("msg.model_folder.hub", **check.values) + " "
            value = folder_setup.value_to_write(check.folder, kind)
        try:
            folder_setup.write_local_path(local_path(ctx.defaults_path), "model_cache_dir", value)
            now = load_model_cache_dir(ctx.defaults_path)
        except (folder_setup.LocalFileError, OSError, SettingsError) as exc:
            error = t(
                "msg.folder.not_saved",
                file=local_label(ctx.defaults_path),
                error=problem_line(str(exc), t),
            ).strip()
            return folder_back(back, text or "", error, field)
        new_hub = hub_cache_root(model_cache_dir=now)
        if now != old:  # the HF_* folders the processes get changed, even if the hub did not
            reload = getattr(ctx.worker, "reload_environment", None)
            if reload is not None:
                reload()
            wake()
        said = (
            t("msg.model_folder.saved", folder=now)
            if now is not None
            else t("msg.model_folder.reset", folder=new_hub)
        )
        return _redirect(back, msg=note + said + old_files_note(old_hub, new_hub, t))

    @router.post("/setup/model-folder")
    async def setup_model_folder(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        text = str(form.get("model_folder") or "")
        t = await run_in_threadpool(deps.translator, request)
        return await run_in_threadpool(use_model_folder, text, back, t)

    @router.post("/setup/model-folder/browse")
    async def setup_model_folder_browse(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        t = await run_in_threadpool(deps.translator, request)
        if ctx.browse is None:
            return _redirect(back, err=t("msg.folder.no_browse"))
        if (busy := model_folder_busy(t)) is not None:
            return _redirect(back, err=busy)
        start = str(form.get("model_folder") or "").strip() or None
        title = t("setup.model_folder.dialog_title")
        chosen = await run_in_threadpool(partial(ctx.browse, start, title=title))
        if not chosen:
            return _redirect(back, msg=t("msg.folder.none_chosen"))
        return await run_in_threadpool(use_model_folder, chosen, back, t)

    @router.post("/setup/model-folder/reset")
    async def setup_model_folder_reset(request: Request) -> Response:
        form = await form_of(request)
        back = back_to(form, "/")
        t = await run_in_threadpool(deps.translator, request)
        return await run_in_threadpool(use_model_folder, None, back, t)

    @router.post("/setup/guide")
    async def setup_guide_closed() -> Response:
        """The user closed the finished first-run guide (Phase 12f)."""
        await run_in_threadpool(guide.close, deps.data_dir)
        return _redirect("/")

    def approve_models(token: str, download: ModelDownload, t: Translator) -> Response:
        try:
            with closing(deps.connect()) as conn:
                current = deps.settings_now(conn)
            now = ctx.models_for(current)
        except (OSError, ValueError):
            return _redirect("/", err=t("msg.models.stale"))
        if now is None:
            return _redirect("/", err=t("msg.models.absent"))
        if not compare_digest(token, download_token(current.style, now)):
            return _redirect("/", err=t("msg.models.stale"))
        if now.ready:
            return _redirect("/", msg=t("msg.models.here"))
        if not now.enough_space:
            return _redirect(
                "/",
                err=t("msg.models.space", size=gigabytes(now.missing_bytes), folder=now.cache),
            )
        try:
            if not download.start_approved(now):
                return _redirect("/", err=t("msg.models.running"))
        except DownloadPlanChanged:
            return _redirect("/", err=t("msg.models.stale"))
        return _redirect("/", msg=t("msg.models.started", size=gigabytes(now.missing_bytes)))

    @router.post("/setup/models")
    async def setup_models(request: Request) -> Response:
        """One explicit confirmation covering the shown missing role-model files."""
        form = await form_of(request)
        t = await run_in_threadpool(deps.translator, request)
        download = ctx.download
        if download is None or ctx.models is None:
            return _redirect("/", err=t("msg.models.absent"))
        if form.get("confirm") != "download":
            return _redirect("/", err=t("msg.models.confirm"))
        token = form.get("download_token")
        if not isinstance(token, str) or len(token) != 64 or not token.isascii():
            return _redirect("/", err=t("msg.models.stale"))
        return await run_in_threadpool(approve_models, token, download, t)

    return router
