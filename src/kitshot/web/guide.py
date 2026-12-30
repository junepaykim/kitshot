"""The first run as one guided flow on the dashboard (Phase 12f).

Five steps, each with its state: FM27's folder, the graphics card, the picture models, the first
save read, and the first pictures. A step asks only when it cannot work it out: the folder is
looked for, the card is asked in the background, a sync starts by itself. The models need the
user's one confirmation (AGENTS.md hard rule 4), and the card's suggested settings are applied
only on request; neither the card's suggestion nor a step this process does not run holds up the
rest.

The guide shows while setup is unfinished, and for a day after the first picture until it is
closed, so a new user sees how it ended; an install whose first pictures are older never sees it.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any

from kitshot.core.presets import effective_models
from kitshot.core.settings_values import MODEL_CHOICES, Settings
from kitshot.persistence.settings import read_model_onboarding
from kitshot.pipeline.settings_history import decide_model_onboarding
from kitshot.runtime.contracts import ERROR_REASONS, WorkerStatus
from kitshot.setup import hardware, model_catalog
from kitshot.setup.gpu_backend import COMPATIBILITY_URL
from kitshot.setup.hardware import Hardware
from kitshot.setup.models import (
    CUTOUT_MODEL,
    ConfiguredModelsStatus,
    DownloadPlan,
    DownloadStatus,
    resolve_download_plan,
    validate_worker_cache_dir,
)
from kitshot.web.context import ModelStatusProvider
from kitshot.web.dependencies import AppDependencies


def model_lock(deps: AppDependencies) -> RLock:
    """Serialize web model decisions and settings writes within this app."""
    return vars(deps).setdefault("_model_decision_lock", RLock())


def model_plan(deps: AppDependencies, current: Settings, model: str) -> DownloadPlan:
    style = replace(current.style, model=model)
    provider = deps.ctx.models
    if provider is None:
        raise ValueError("model setup unavailable")
    validate_worker_cache_dir(current.paths.model_cache_dir)
    return resolve_download_plan(
        style,
        model_cache_dir=current.paths.model_cache_dir,
        status_provider=None if isinstance(provider, ModelStatusProvider) else provider,
    )


def artifact_choices(snapshot: ConfiguredModelsStatus | None) -> list[dict[str, Any]]:
    """Describe the exact selected catalog for each role model."""
    if snapshot is None:
        return []
    result = []
    for status in snapshot.by_model:
        if not status.files:
            continue
        pins = model_catalog.COMPACT_PINS.get(status.model, ())
        compact = bool(pins and all(f in status.files for f in pins))
        result.append(
            {
                "model": status.model,
                "compact": compact,
                "available": bool(pins),
                "ready": status.ready,
                "total_bytes": status.total_bytes,
                "missing_bytes": status.missing_bytes,
                "repo": pins[0].repo if compact else status.files[0].repo,
                "revision": pins[0].revision if compact else status.files[0].revision,
            }
        )
    return result


def needs_model_terms(snapshot: ConfiguredModelsStatus) -> bool:
    return not snapshot.ready and any(choice["compact"] for choice in artifact_choices(snapshot))


def _onboarding_recommendation(card: Hardware) -> hardware.ZImageRecommendation:
    recommendation = hardware.recommend_zimage(card)
    # The 8–11 GB tiers remain manual choices pending physical validation.
    if recommendation.eligible and (card.memory_gb or 0) < 12:
        return hardware.ZImageRecommendation(False, None, "zimage_opt_in_required")
    return recommendation


def preselect_model(deps: AppDependencies) -> None:
    """Persist the fresh recommendation before presenting download consent."""
    if deps.ctx.models is None or not deps.card.available:
        return
    deps.card.start()
    card = deps.card.known()
    if card is None or card.blocked:
        return
    with model_lock(deps), closing(deps.connect()) as conn:
        state = read_model_onboarding(conn)
        if state.origin != "new" or not state.pending:
            return
        recommended = _onboarding_recommendation(card)
        current = deps.settings_now(conn)
        if "style.model" in current.overridden:
            decide_model_onboarding(conn, None, defaults_path=deps.ctx.defaults_path)
        elif card.has_gpu:
            model = (
                "zimage_turbo"
                if recommended.eligible and current.style.model == "realvis"
                else current.style.model
            )
            outcome = decide_model_onboarding(conn, model, defaults_path=deps.ctx.defaults_path)
            if outcome.changed:
                deps.wake()


def model_context(
    deps: AppDependencies, conn: sqlite3.Connection, current: Settings
) -> dict[str, Any]:
    state = read_model_onboarding(conn)
    card = deps.card.known()
    recommendation = _onboarding_recommendation(card) if card is not None else None
    offer = bool(
        deps.ctx.models is not None
        and state.origin == "upgrade"
        and state.pending
        and current.style.model == "realvis"
        and recommendation
        and recommendation.eligible
    )
    if offer and deps.ctx.inspect_models(current)[1] is not None:
        offer = False
    download = deps.ctx.download.status() if deps.ctx.download is not None else None
    return {
        "model_cancel_token": getattr(deps, "model_cancel_token", None)
        if download and download.running and download.model != CUTOUT_MODEL
        else None,
        "model_onboarding": state,
        "model_recommendation": recommendation,
        "model_upgrade_offer": offer,
        "model_choice": current.style.model,
        "model_choices": MODEL_CHOICES,
        "model_probe_pending": deps.card.available and card is None,
    }


FRESH_HOURS = 24.0
"""How long the finished guide stays after the first picture, unless closed."""
CLOSED = "guide-closed"
"""A file in the data folder: the user closed the finished guide."""

DONE, WORKING, ASK, WAIT, PROBLEM = "done", "working", "ask", "wait", "problem"


@dataclass(frozen=True, slots=True)
class Step:
    key: str
    """folder, gpu, models, sync or pictures."""
    state: str
    """done, working, ask (the user can or must act), wait (on an earlier step) or problem."""
    data: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Guide:
    steps: tuple[Step, ...]
    complete: bool

    @property
    def current(self) -> str | None:
        """The first step that is not done: the one the page draws attention to."""
        return next((s.key for s in self.steps if s.state != DONE), None)


@dataclass(frozen=True, slots=True)
class Facts:
    """What the guide is built from, gathered by the dashboard."""

    folder_ok: bool
    folder: str | None
    folder_gone: bool
    models: ConfiguredModelsStatus | None
    """None where this process does not draw (no models to set up)."""
    download: DownloadStatus | None
    card_available: bool
    card: Hardware | None
    """None until the card has answered."""
    current_values: dict[str, Any]
    career: str | None
    game_date: str | None
    syncing: bool
    can_sync: bool
    watching: bool
    worker: WorkerStatus | None
    pictures: int
    first_picture_at: str | None
    closed: bool
    now: datetime


def _card_step(f: Facts) -> Step | None:
    if not f.card_available:
        return None
    if f.card is None:
        return Step("gpu", WORKING)
    if not f.card.has_gpu:
        return Step(
            "gpu",
            PROBLEM,
            {
                "why": f.card.reason,
                "problem": f.card.problem,
                "url": COMPATIBILITY_URL if f.card.experimental else hardware.VC_RUNTIME_URL,
                "experimental": f.card.experimental,
                **f.card.problem_values,
            },
        )
    preset = hardware.recommend(f.card.vram_gib, models=effective_models(f.current_values))
    data = {
        "card": f.card.name,
        "gib": round(f.card.vram_gib or 0),
        "preset": preset.name,
        "experimental": f.card.experimental,
    }
    changes = hardware.changes(preset, f.current_values)
    if not changes:
        return Step("gpu", DONE, data)
    return Step("gpu", ASK, {**data, "changes": changes})


def _models_step(f: Facts) -> Step | None:
    if f.models is None:
        return None
    download = f.download if f.download is not None and f.download.model != CUTOUT_MODEL else None
    if download is not None and download.running:
        return Step("models", WORKING, {"download": download})
    if f.models.ready:
        return Step("models", DONE)
    return Step("models", ASK, {"models": f.models})


def _sync_step(f: Facts) -> Step:
    if f.career is not None:
        return Step("sync", DONE, {"career": f.career, "date": f.game_date})
    if not f.folder_ok:
        return Step("sync", WAIT)
    if f.syncing:
        return Step("sync", WORKING)
    return Step("sync", ASK, {"watching": f.watching, "can_sync": f.can_sync})


def _pictures_step(f: Facts, models_done: bool) -> Step | None:
    w = f.worker
    if w is None:
        return None
    if f.pictures:
        return Step("pictures", DONE, {"count": f.pictures})
    if f.career is None or not models_done:
        return Step("pictures", WAIT)
    reason = w.reason
    if reason == "card_blocked":
        return Step("pictures", WAIT, {"why": reason})
    if reason == "drawing":
        return Step("pictures", WORKING, {"name": w.values.get("name")})
    if reason in ("fm_running", "fm_unknown", "held"):
        if w.generate_now:
            return Step("pictures", WORKING, {"name": None})
        return Step("pictures", ASK, {"why": reason})
    if reason == "paused":
        return Step("pictures", ASK, {"why": reason})
    if reason in ERROR_REASONS:
        return Step("pictures", PROBLEM)
    if reason == "queue_empty":
        return Step("pictures", ASK, {"why": "nobody"})
    return Step("pictures", WORKING, {"name": None})


def build(f: Facts) -> Guide | None:
    """The guide, or None when it is not shown."""
    folder = (
        Step("folder", DONE, {"folder": f.folder})
        if f.folder_ok
        else Step("folder", ASK, {"gone": f.folder_gone, "folder": f.folder})
    )
    models = _models_step(f)
    models_done = models is None or models.state == DONE
    steps = [
        s
        for s in (folder, _card_step(f), models, _sync_step(f), _pictures_step(f, models_done))
        if s is not None
    ]
    # The card's suggestion never holds the rest up.
    complete = all(s.state == DONE for s in steps if s.key != "gpu")
    if complete and (f.closed or not _fresh(f.first_picture_at, f.now)):
        return None
    return Guide(tuple(steps), complete)


def _fresh(first: str | None, now: datetime) -> bool:
    if not first:
        return False
    try:
        then = datetime.fromisoformat(first)
    except ValueError:
        return False
    if then.tzinfo is None:
        then = then.replace(tzinfo=UTC)
    return (now - then).total_seconds() < FRESH_HOURS * 3600


def closed(data_dir: Path) -> bool:
    return (data_dir / CLOSED).exists()


def close(data_dir: Path) -> None:
    """Remember that the user closed the finished guide."""
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / CLOSED).write_text("closed\n", encoding="utf-8")
