"""Setup routes and their app-local helpers."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from contextlib import closing, nullcontext
from dataclasses import asdict, replace
from functools import partial
from hmac import compare_digest
from pathlib import Path
from threading import Thread
from urllib.parse import quote, urlsplit

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from starlette.concurrency import run_in_threadpool

from kitshot.core.settings_values import MODEL_CHOICES, Settings
from kitshot.i18n import Translator
from kitshot.persistence.settings import (
    SettingsError,
    load_model_cache_dir,
    load_paths,
    load_settings,
    local_label,
    local_path,
    read_model_onboarding,
)
from kitshot.pipeline import settings_history
from kitshot.platform import platform_info
from kitshot.setup import cleanup, folder_setup
from kitshot.setup.model_download import DownloadPlanChanged
from kitshot.setup.models import (
    DownloadPlan,
    HubCache,
    ModelDownload,
    gigabytes,
    hub_cache_root,
    validate_download_plan,
    validate_worker_cache_dir,
)
from kitshot.web import guide
from kitshot.web.context import ModelStatusProvider
from kitshot.web.dependencies import AppDependencies
from kitshot.web.forms import form_of
from kitshot.web.messages import problem_line
from kitshot.web.presentation import Presentation, create_templates
from kitshot.web.responses import _redirect, back_to


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    ctx = deps.ctx
    wake = deps.wake
    lock = guide.model_lock(deps)
    pending_switch = None
    active_token = None
    proposal_generation = 0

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
        try:
            folders = cleanup.model_folders(cache)
            if not folders:
                return ""
            size = sum(cleanup.folder_size(f) for f in folders)
        except OSError:
            return ""
        return " " + t("msg.model_folder.old_files", folder=old, size=gigabytes(size))

    def use_model_folder(text: str | None, back: str, t: Translator) -> Response:
        guard = ctx.download.idle_guard() if ctx.download is not None else nullcontext(True)
        with lock, guard as idle:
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

    def validated(current: Settings, model: str, token: str) -> DownloadPlan:
        provider = ctx.models
        validate_worker_cache_dir(current.paths.model_cache_dir)
        return validate_download_plan(
            replace(current.style, model=model),
            token,
            model_cache_dir=current.paths.model_cache_dir,
            status_provider=None if isinstance(provider, ModelStatusProvider) else provider,
        )

    def decision_stamp(conn: sqlite3.Connection, current: Settings) -> tuple:
        state = read_model_onboarding(conn)
        history = conn.execute(
            """SELECT id, undone FROM settings_history
            WHERE EXISTS (
                SELECT 1 FROM json_each(settings_history.after)
                WHERE key IN ('style.model', 'style.staff_model', 'style.journalist_model')
            ) ORDER BY id"""
        ).fetchall()
        return (
            state,
            current.style.model,
            current.style.staff_model,
            current.style.journalist_model,
            current.paths.model_cache_dir,
            tuple(tuple(row) for row in history),
        )

    def proposal_token(stamp: tuple, plan: DownloadPlan) -> str:
        return hashlib.sha256(
            repr((deps.thumbnail_namespace, proposal_generation, stamp, plan.token)).encode()
        ).hexdigest()

    def can_propose(conn: sqlite3.Connection, current: Settings, model: str) -> bool:
        state = read_model_onboarding(conn)
        if state.origin == "new":
            return model in MODEL_CHOICES
        return (
            model == "zimage_turbo"
            and guide.model_context(deps, conn, current)["model_upgrade_offer"]
        )

    def apply_switch(conn: sqlite3.Connection, model: str) -> None:
        state = read_model_onboarding(conn)
        if state.pending:
            outcome = settings_history.decide_model_onboarding(
                conn, model, defaults_path=ctx.defaults_path
            )
        else:
            outcome = settings_history.save(
                conn, {"style.model": model}, defaults_path=ctx.defaults_path
            )
        if outcome.changed:
            wake()

    def finish_switch(
        download: ModelDownload, approval: object, stamp: tuple, model: str, plan: DownloadPlan
    ) -> None:
        nonlocal pending_switch
        download.join()
        with lock:
            if pending_switch is not approval:
                return
            pending_switch = None
            status = download.status()
            if (
                deps.closing.is_set()
                or not status.finished
                or status.running
                or status.model_keys != plan.snapshot.active_models
            ):
                return
            with closing(deps.connect()) as conn:
                current = deps.settings_now(conn)
                if decision_stamp(conn, current) != stamp or not can_propose(conn, current, model):
                    return
                try:
                    now = guide.model_plan(deps, current, model).snapshot
                except (OSError, ValueError):
                    return
                if (
                    now.ready
                    and now.cache == plan.snapshot.cache
                    and now.files == plan.snapshot.files
                ):
                    apply_switch(conn, model)

    def model_action(
        action: str,
        model: str | None,
        token: str | None,
        download: ModelDownload,
        back: str,
        t: Translator,
        accepted_terms: bool = False,
        review_request: Request | None = None,
        csrf_token: str = "",
    ) -> Response:
        nonlocal pending_switch, active_token, proposal_generation
        with lock, closing(deps.connect()) as conn:
            if action == "select":
                guide.preselect_model(deps)
            current = deps.settings_now(conn)
            state = read_model_onboarding(conn)
            if action == "cancel":
                if not token or token != active_token:
                    return _redirect(back, err=t("msg.models.stale"))
                pending_switch = None
                active_token = None
                deps.model_cancel_token = None
                proposal_generation += 1
                if download.status().running and download.status().model != guide.CUTOUT_MODEL:
                    download.stop()
                return _redirect(back)
            if action == "dismiss":
                if state.origin == "upgrade" and state.pending:
                    pending_switch = None
                    proposal_generation += 1
                    settings_history.decide_model_onboarding(
                        conn, None, defaults_path=ctx.defaults_path
                    )
                return _redirect(back)
            if action == "choose":
                if state.origin != "new" or model not in MODEL_CHOICES:
                    return _redirect(back, err=t("msg.models.stale"))
                pending_switch = None
                proposal_generation += 1
                apply_switch(conn, model)
                return _redirect(back)
            if action not in ("preview", "review", "select"):
                return _redirect(back, err=t("msg.models.stale"))
            if model not in MODEL_CHOICES or not can_propose(conn, current, model):
                return _redirect(back, err=t("msg.models.stale"))
            try:
                plan = guide.model_plan(deps, current, model)
                stamp = decision_stamp(conn, current)
                expected = proposal_token(stamp, plan)
                if action == "review" and review_request is not None:
                    return Presentation(deps, create_templates()).page(
                        review_request,
                        "model_download_preview.html",
                        conn,
                        settings=current,
                        csrf_token=csrf_token,
                        proposed_model=model,
                        snapshot=plan.snapshot,
                        artifact_choices=guide.artifact_choices(plan.snapshot),
                        requires_model_terms=guide.needs_model_terms(plan.snapshot),
                        download_token=expected,
                        download_running=download.status().running,
                        back=back,
                    )
                if action == "preview":
                    snapshot = plan.snapshot
                    status = download.status()
                    return JSONResponse(
                        {
                            "model_choice": model,
                            "download_token": expected,
                            "active_models": snapshot.active_models,
                            "missing_models": snapshot.missing_models,
                            "missing_files": [asdict(file) for file in snapshot.missing],
                            "total_bytes": snapshot.total_bytes,
                            "artifact_choices": guide.artifact_choices(snapshot),
                            "requires_terms": guide.needs_model_terms(snapshot),
                            "terms": [
                                t(
                                    "model_choice.terms_animagine"
                                    if choice["model"] == "animagine"
                                    else "model_choice.terms_zimage_turbo"
                                )
                                for choice in guide.artifact_choices(snapshot)
                                if choice["compact"]
                            ],
                            "missing_bytes": snapshot.missing_bytes,
                            "download_size": gigabytes(snapshot.missing_bytes),
                            "cache": str(snapshot.cache),
                            "free_bytes": snapshot.free_bytes,
                            "enough_space": snapshot.enough_space,
                            "ready": snapshot.ready,
                            "running": status.running,
                            "cancel_token": active_token
                            if status.running and status.model != guide.CUTOUT_MODEL
                            else None,
                        }
                    )
                if state.origin == "new" and (
                    model != current.style.model
                    or (state.pending and deps.card.available and deps.card.known() is None)
                ):
                    return _redirect(back, err=t("msg.models.stale"))
                if not compare_digest(token, expected):
                    raise DownloadPlanChanged("stale proposal")
                if not plan.snapshot.ready and not plan.snapshot.enough_space:
                    return _redirect(
                        back,
                        err=t(
                            "msg.models.space",
                            size=gigabytes(plan.snapshot.missing_bytes),
                            folder=plan.snapshot.cache,
                        ),
                    )
                if guide.needs_model_terms(plan.snapshot) and not accepted_terms:
                    return _redirect(back, err=t("model_choice.terms_required"))
                plan = validated(current, model, plan.token)
                if download.status().running:
                    return _redirect(back, err=t("msg.models.running"))
                if plan.snapshot.ready:
                    proposal_generation += 1
                    apply_switch(conn, model)
                    return _redirect(back, msg=t("msg.models.here"))
                if not download.start_approved(plan):
                    return _redirect(back, err=t("msg.models.running"))
                if state.origin == "new" and state.pending:
                    apply_switch(conn, model)
                    stamp = decision_stamp(conn, deps.settings_now(conn))
                proposal_generation += 1
                approval = object()
                pending_switch = approval
                active_token = token
                deps.model_cancel_token = token
                Thread(
                    target=finish_switch,
                    args=(download, approval, stamp, model, plan),
                    name="kitshot-model-choice",
                    daemon=True,
                ).start()
                return _redirect(
                    back, msg=t("msg.models.started", size=gigabytes(plan.snapshot.missing_bytes))
                )
            except (OSError, SettingsError):
                return _redirect(back, err=t("worker.reason.model_cache_error"))
            except ValueError:
                return _redirect(back, err=t("msg.models.stale"))

    def approve_models(
        token: str, download: ModelDownload, t: Translator, accepted_terms: bool
    ) -> Response:
        nonlocal active_token, pending_switch, proposal_generation
        with lock:
            guide.preselect_model(deps)
            try:
                with closing(deps.connect()) as conn:
                    current = deps.settings_now(conn)
                    state = read_model_onboarding(conn)
                if (
                    state.origin == "new"
                    and state.pending
                    and deps.card.available
                    and deps.card.known() is None
                ):
                    return _redirect("/", err=t("msg.models.stale"))
                plan = guide.model_plan(deps, current, current.style.model)
                now = plan.snapshot
            except (OSError, SettingsError):
                return _redirect("/", err=t("worker.reason.model_cache_error"))
            except ValueError:
                return _redirect("/", err=t("msg.models.stale"))
            if not compare_digest(token, plan.token):
                return _redirect("/", err=t("msg.models.stale"))
            if now.ready:
                if state.origin == "new" and state.pending:
                    with closing(deps.connect()) as conn:
                        apply_switch(conn, current.style.model)
                return _redirect("/", msg=t("msg.models.here"))
            if guide.needs_model_terms(now) and not accepted_terms:
                return _redirect("/", err=t("model_choice.terms_required"))
            if not now.enough_space:
                return _redirect(
                    "/",
                    err=t("msg.models.space", size=gigabytes(now.missing_bytes), folder=now.cache),
                )
            try:
                plan = validated(current, current.style.model, token)
                # The historical snapshot interface remains available to injected providers.
                if not download.start_approved(
                    plan if isinstance(download, ModelDownload) else now
                ):
                    return _redirect("/", err=t("msg.models.running"))
            except (OSError, SettingsError):
                return _redirect("/", err=t("worker.reason.model_cache_error"))
            except DownloadPlanChanged:
                return _redirect("/", err=t("msg.models.stale"))
            proposal_generation += 1
            active_token = hashlib.sha256(
                repr((deps.thumbnail_namespace, proposal_generation, token)).encode()
            ).hexdigest()
            deps.model_cancel_token = active_token
            pending_switch = None
            if state.origin == "new" and state.pending:
                with closing(deps.connect()) as conn:
                    apply_switch(conn, current.style.model)
            return _redirect("/", msg=t("msg.models.started", size=gigabytes(now.missing_bytes)))

    @router.post("/setup/models")
    async def setup_models(request: Request) -> Response:
        """Confirm a legacy configured plan or preview/confirm a proposed player model."""
        form = await form_of(request)
        t = await run_in_threadpool(deps.translator, request)
        download = ctx.download
        if download is None or ctx.models is None:
            return _redirect("/", err=t("msg.models.absent"))
        action = form.get("action")
        model = form.get("model_choice")
        token = form.get("download_token")
        back = back_to(form, "/")
        if action == "review":
            return await run_in_threadpool(
                model_action,
                action,
                model,
                token,
                download,
                back,
                t,
                False,
                request,
                str(request.headers.get("x-csrf-token") or form.get("csrf_token") or ""),
            )
        if action in ("preview", "cancel", "dismiss", "choose"):
            return await run_in_threadpool(model_action, action, model, token, download, back, t)
        if form.get("confirm") != "download":
            return _redirect("/", err=t("msg.models.confirm"))
        if not isinstance(token, str) or len(token) != 64 or not token.isascii():
            return _redirect("/", err=t("msg.models.stale"))
        accepted_terms = form.get("model_terms") == "accept"
        if action == "select":
            return await run_in_threadpool(
                model_action, action, model, token, download, back, t, accepted_terms
            )
        if action or model:
            return _redirect("/", err=t("msg.models.stale"))
        return await run_in_threadpool(approve_models, token, download, t, accepted_terms)

    return router
