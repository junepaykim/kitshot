"""Templates, shared page context, display helpers and package resource paths."""

from __future__ import annotations

import hashlib
import os
import sqlite3
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import Response
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape

from kitshot.core.classify import Group, agent_default_group
from kitshot.core.planner import reference_scale
from kitshot.core.records import AGENT, AGENT_ROLES, CLUB_SUPPORT_ROLES
from kitshot.core.settings_values import Settings
from kitshot.i18n import GROUPS, Translator
from kitshot.locations import PROJECT_ROOT
from kitshot.persistence.image_store import reference_problem
from kitshot.persistence.jobs import load_career
from kitshot.setup.models import CUTOUT_MODEL, REPOS, gigabytes
from kitshot.setup.update import is_checkout
from kitshot.web import live, whats_new
from kitshot.web.dependencies import AppDependencies, translator_for
from kitshot.web.messages import (
    Problem,
    band_name,
    clock,
    drawing_key,
    duration,
    job_reason_text,
    side_line,
    why_chips,
    why_lines,
    why_tracking,
)
from kitshot.web.queries.portraits import portrait_gender

HERE = Path(__file__).resolve().parent

JS_TEXTS = (
    "js.hold_failed",
    "js.saving",
    "js.no_answer",
    "js.unsaved_confirm",
    "js.ticked",
    "js.done_at",
    "js.queued",
    "js.quick_no_answer",
    "js.quick_reload",
    "js.copied",
    "js.copy_failed",
    "js.copying",
    "bug.loading",
    "bug.preview_error",
    "bug.unavailable",
    "bug.failed",
    "bug.limited",
    "bug.large",
    "bug.invalid",
    "bug.sent",
    "bug.sending",
    "bug.send",
    "settings.history",
    "gallery.made",
    "gallery.selected",
    "gallery.selected_elsewhere",
    "gallery.remove_confirm",
    "dur.seconds",
    "dur.minutes_seconds",
    "dur.hours_minutes",
)
"""Catalog texts the page's script uses, handed to it in the page."""


def static_version(folder: Path) -> str:
    """A short hash of the static files. Pages link them with it, so a browser fetches the
    script and styles again after an update instead of using the ones it cached."""
    digest = hashlib.sha1()
    for path in sorted(folder.iterdir()):
        if path.is_file():
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()[:10]


def uses_reference(
    kind: str, person: Mapping[str, Any], settings: Settings, current: Mapping[str, Any] | None
) -> bool:
    """Whether the job can use the current master as a reference."""
    if person.get("drafts") is not None:
        return False
    if reference_scale(kind, bool(person["at_my_club"]), settings.reference) is None:
        return False
    model_key = settings.style.model_for(
        staff=bool(person["is_staff"]), media_role=person["media_role"]
    )
    return (
        reference_problem(
            settings, current, gender=portrait_gender(person, settings), model_key=model_key
        )
        is None
    )


def media_label_key(person: Mapping[str, Any]) -> str:
    """Distinguish top agents using saved facts, including people pinned to another group."""
    role = person["media_role"]
    if (
        role in AGENT_ROLES
        and agent_default_group(
            role, person.get("agent_status"), person.get("agent_elite_client_count") or 0
        )
        is Group.A
    ):
        return "super_agent" if role == AGENT else "top_intermediary"
    return role


def group_chip(group: str, tr: Translator) -> Markup:
    """A picture group as a coloured chip with its name: 정밀, 표준, 간편 (Detailed, Standard,
    Light), so the name reads as Kitshot's group, not the word. Hovering it says what the group
    is (data-tip, shown by app.js)."""
    group = (group or "").lower()
    if group not in GROUPS:
        return Markup('<span class="grp">-</span>')
    return Markup('<span class="grp grp-{0}" data-tip="{1}">{2}</span>').format(
        group, tr(f"term.{group}"), tr(f"group.{group}")
    )


class HtmlText:
    """Catalog texts for templates. The catalog is ours, so its own markup (a link, a code
    span) stands; every value filled in is escaped. {a}, {b} and {c} become group chips."""

    __slots__ = ("chips", "tr")

    def __init__(self, tr: Translator) -> None:
        self.tr = tr
        self.chips = {g: group_chip(g, tr) for g in GROUPS}

    def __call__(self, key: str, /, **values: Any) -> Markup:
        template = Markup(self.tr.template(key, values.get("count")))
        if "{" not in template and "}" not in template:
            return template
        return template.format(**{**self.tr.values, **self.chips, **values})

    @property
    def lang(self) -> str:
        return self.tr.lang


def text_context(tr: Translator, settings: Settings) -> dict[str, Any]:
    """What every template needs to speak the request's language and wear its theme."""
    hide = settings.display.hide_abilities
    return {
        "t": HtmlText(tr),
        "tr": tr,
        "lang": tr.lang,
        "display": settings.display,
        "js_texts": {key: tr.template(key) for key in JS_TEXTS},
        "dur": lambda seconds: duration(seconds, tr),
        "clock": lambda seconds: clock(seconds, tr),
        # The sentence for the picture being drawn, by its job kind (Phase 17e).
        "drawing_key": lambda kind: drawing_key(kind, tr, "dash.worker.drawing"),
        "grp": lambda group: group_chip(group, tr),
        "band": lambda wording: band_name(wording, tr),
        "job_reason": lambda raw: job_reason_text(raw, tr),
        # A player's reasons in the request's language (Phase 17h), without CA or PA while
        # they are hidden (display.hide_abilities).
        "why_chips": lambda row: why_chips(row, tr, hide),
        "why_lines": lambda row: why_lines(row, tr, hide),
        "why_tracking": lambda row: why_tracking(row, tr),
    }


def _local_datetime(value: str) -> str:
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%Y-%m-%d %H:%M")
    except ValueError:
        return value


def create_templates() -> Jinja2Templates:
    templates = Jinja2Templates(directory=HERE / "templates")
    env = templates.env
    # Set KITSHOT_TEMPLATE_RELOAD=1 before startup in a source tree without Git metadata.
    env.auto_reload = os.environ.get("KITSHOT_TEMPLATE_RELOAD") == "1" or is_checkout(PROJECT_ROOT)
    env.globals.update(
        club_support_roles=CLUB_SUPPORT_ROLES,
        agent_roles=AGENT_ROLES,
        media_label_key=media_label_key,
        gigabytes=gigabytes,
        model_repos=REPOS,
        uses_reference=uses_reference,
        static_version=static_version(HERE / "static"),
    )
    env.filters["local_datetime"] = _local_datetime
    env.filters["upper_group"] = lambda g: (g or "-").upper()
    env.filters["picture_filename"] = lambda path: Path(path).name
    env.filters["num"] = lambda n: f"{n:,}" if isinstance(n, int) else n
    env.filters["epoch_date"] = lambda ts: datetime.fromtimestamp(ts).date().isoformat()
    return templates


class Presentation:
    """Templates and context bound to the same app as the request dependencies."""

    def __init__(self, dependencies: AppDependencies, templates: Jinja2Templates) -> None:
        self.dependencies = dependencies
        self.templates = templates

    def texts(self, request: Request, settings: Settings) -> dict[str, Any]:
        return text_context(translator_for(request, settings), settings)

    def cache_problem(self, error: str, t: Translator, *, part: str, progress: str = "") -> str:
        """Render an inspection failure with the regular folded details and recovery link."""
        problem = Problem(
            id=f"model-cache-{part}",
            title=t("worker.reason.model_cache_error"),
            cause=progress,
            todo="",
            detail=error,
            more=t("problem.details"),
            links=(("/settings/advanced#storage", t("settings.storage.folder")),),
        )
        return self.templates.get_template("_problem.html").module.problem(problem)

    @staticmethod
    def cache_error(context: dict[str, Any]) -> str | None:
        setup = context.get("setup")
        storage = context.get("storage")
        return next(
            (
                error
                for error in (
                    getattr(setup, "model_error", None),
                    context.get("mask_model_error"),
                    context.get("role_model_error"),
                    getattr(storage, "error", None),
                )
                if error is not None
            ),
            None,
        )

    @staticmethod
    def cache_progress(context: dict[str, Any], t: Translator) -> str:
        """Report an existing transfer independently of a new inspection failure."""
        mask = context.get("mask_download")
        if (
            context.get("mask_model_error") is not None
            and mask
            and mask.running
            and mask.model == CUTOUT_MODEL
        ):
            return t("settings.cutout.downloading", percent=mask.percent)
        setup = context.get("setup")
        download = setup.download if setup is not None else None
        if (
            setup is not None
            and setup.model_error is not None
            and download
            and download.running
            and download.model != CUTOUT_MODEL
        ):
            return t(
                "setup.models.progress",
                percent=download.percent,
                done=gigabytes(download.done_bytes),
                total=gigabytes(download.total_bytes),
            )
        return ""

    def fragment(
        self, request: Request, name: str, conn: sqlite3.Connection, **context: Any
    ) -> Response:
        """A part of a page (the dashboard's status), in the request's language."""
        settings = context.get("settings") or self.dependencies.settings_now(conn)
        texts = self.texts(request, settings)
        error = self.cache_error(context)
        if error is not None:
            guide = context.get("guide")
            if guide is not None and guide.complete:
                context["guide"] = None
            response = self.templates.TemplateResponse(request, name, {**texts, **context})
            notice = str(
                self.cache_problem(
                    error,
                    texts["tr"],
                    part=Path(name).stem,
                    progress=self.cache_progress(context, texts["tr"]),
                )
            )
            html = response.body.decode()
            if name == "_settings_panels.html":
                # A lazy Settings tab is required to have exactly one section root.
                opening, separator, content = html.partition(">")
                html = opening + separator + notice + content
            else:
                html = notice + html
            response = Response(html, media_type="text/html")
        else:
            response = self.templates.TemplateResponse(request, name, {**texts, **context})
        if name == "_gallery.html":
            career = context["career"]
            response.headers["X-View-Career"] = str(career.id) if career else ""
        return response

    def update_parts(
        self, request: Request, conn: sqlite3.Connection, *, here: str
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """Render all three fragments from one offer, including the sidebar's version opener."""
        settings = self.dependencies.settings_now(conn)
        offer = self.dependencies.update_offer(enabled=settings.updates.check)
        assert offer is not None
        texts = self.texts(request, settings)
        setup = self.dependencies.ctx.setup(settings)
        context = {
            **texts,
            "here": here,
            "settings": settings,
            "update": offer,
            "whats_new": self._whats_new("", settings, setup, offer, texts["lang"]),
        }
        templates = {
            "side-update": "_side_update.html",
            "update-card": "_update.html",
            "update-state": "_update_state.html",
        }
        return offer, {
            part: self.templates.env.get_template(name).render(context)
            for part, name in templates.items()
        }

    def page(
        self, request: Request, name: str, conn: sqlite3.Connection, **context: Any
    ) -> Response:
        ctx = self.dependencies.ctx
        career = context["career"] if "career" in context else load_career(conn)
        settings = context.get("settings") or self.dependencies.settings_now(conn)
        texts = self.texts(request, settings)
        # The sidebar (Phase 17d). The dashboard hands in the sync state it shows, so a page
        # reads it once.
        side = context.get("side")
        if side is None:
            worker = context["worker"] if "worker" in context else ctx.worker_status_for(career)
            sync = (
                context["sync"]
                if "sync" in context
                else (ctx.syncer.status() if ctx.syncer else None)
            )
            side = live.sidebar(conn, career, worker, sync)
        setup = context["setup"] if "setup" in context else ctx.setup(settings)
        update_offer = (
            context["update"]
            if "update" in context
            else self.dependencies.update_offer(enabled=settings.updates.check)
        )
        error = self.cache_error({**context, "setup": setup})
        # The legacy setup banner only handles missing files and missing FM folders.
        # For an inspection error the regular error flash carries the diagnosis.
        if setup is not None and setup.model_error is not None:
            if request.url.path != "/" and not setup.needs_folder:
                context["setup"] = None
            if context.get("guide") is not None and context["guide"].complete:
                context["guide"] = None
        if error is not None:
            existing = context.get("err") or request.query_params.get("err")
            message = self.cache_problem(
                error,
                texts["tr"],
                part="page",
                progress=self.cache_progress({**context, "setup": setup}, texts["tr"]),
            )
            context["err"] = escape(existing) + Markup(" ") + message if existing else message
        return self.templates.TemplateResponse(
            request,
            name,
            {
                **texts,
                "career": career,
                "game_date": career.game_date if career else None,
                "side": side,
                "side_text": side_line(side, texts["tr"]),
                "update": update_offer,
                "whats_new": self._whats_new(name, settings, setup, update_offer, texts["lang"]),
                "msg": request.query_params.get("msg"),
                "err": request.query_params.get("err"),
                "path": request.url.path,
                "page_template": name,
                "here": _here(request),
                "setup": setup,
                "folder_text": request.query_params.get("folder"),
                "model_folder_text": request.query_params.get("model_folder"),
                "folder_now": settings.paths.fm_user_dir,
                **context,
            },
        )

    def _whats_new(
        self,
        name: str,
        settings: Settings,
        setup: Any,
        update_offer: dict[str, Any] | None,
        lang: str,
    ) -> dict[str, Any] | None:
        """The What's new window, where the version is known (beside the update check). It opens
        by itself only once Kitshot is set up, and never on the updating page."""
        if update_offer is None:
            return None
        ready = setup is None or setup.state == "ready"
        return whats_new.view(
            self.dependencies.data_dir,
            update_offer["status"].current,
            lang,
            enabled=settings.updates.show_whats_new,
            can_open=ready and name != "updating.html",
        )


def _here(request: Request) -> str:
    """This page's local address, to come back to after a form."""
    return str(request.url.path) + ("?" + request.url.query if request.url.query else "")
