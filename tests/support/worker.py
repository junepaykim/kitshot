"""Synthetic hardware and worker construction for offline runtime tests."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from fakes import FakeTagger

from kitshot.runtime.worker_service import WorkerService
from kitshot.setup.hardware import Hardware


def zimage_card(tier: int, *, device: int, free_bytes: int | None) -> Hardware:
    return Hardware(
        "Synthetic GPU",
        tier * 2**30,
        capability="8.9",
        device=device,
        native_bf16=True,
        free_bytes=free_bytes,
    )


def build_service(
    db_path: Path,
    config: Path,
    *,
    renderer_factory: Callable,
    tagger_factory: Callable = FakeTagger,
    fm_check: Callable[[], bool | None] = lambda: False,
    **kwargs: Any,
) -> WorkerService:
    return WorkerService(
        db_path,
        defaults_path=config,
        renderer_factory=renderer_factory,
        tagger_factory=tagger_factory,
        fm_check=fm_check,
        **kwargs,
    )
