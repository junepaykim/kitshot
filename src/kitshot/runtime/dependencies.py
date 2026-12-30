"""Default runtime dependencies; save-reader and GPU imports happen only on use."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from kitshot.datasource.base import DataSource
    from kitshot.render.renderer import Renderer, Tagger
    from kitshot.setup.hardware import Hardware


def default_source() -> DataSource:
    from kitshot.datasource.fmsave_source import FmsaveDataSource

    return FmsaveDataSource()


def default_renderer(model: str = "realvis") -> Renderer:
    """The renderer for a resolved model key, loaded now (seconds, and the GPU)."""
    if model not in ("animagine", "realvis", "zimage_turbo"):
        raise ValueError(f"no image model called {model!r}")
    from kitshot.render.gpu import use_amd_device

    use_amd_device()  # the Radeon, not a Ryzen iGPU listed first (experimental AMD setup)
    if model == "animagine":
        from kitshot.render.renderer import AnimagineRenderer

        return AnimagineRenderer()
    if model == "realvis":
        from kitshot.render.renderer import REALVIS, SdxlRenderer

        return SdxlRenderer(REALVIS)
    from kitshot.render.zimage import ZImageRenderer

    return ZImageRenderer()


def default_tagger() -> Tagger:
    from kitshot.render.gpu import use_amd_device

    use_amd_device()
    from kitshot.render.tagger import Eva02Tagger

    return Eva02Tagger()


def default_fm_check() -> bool | None:
    from kitshot.runtime.locks import fm_running

    return fm_running()


@dataclass(frozen=True, slots=True)
class Gpu:
    """What `run` and `worker` use for the GPU and the FM27 check; the tests pass fakes."""

    renderer: Callable[[str], Renderer] = default_renderer
    """Builds the renderer for the model selected for a draw."""
    tagger: Callable[[], Tagger] = default_tagger
    fm_check: Callable[[], bool | None] = default_fm_check
    program: tuple[str, ...] | None = None
    """How `serve` starts Kitshot for its worker process, before `[--config X] worker`;
    None: this Python with `-m kitshot.cli`. The tests give a script that passes fakes."""
    models_ready: Callable[[str], bool] | None = None
    """Whether the files for a model key are on this PC; None: asked of the
    Hugging Face cache when the real renderer is used (models.ready_now). Inspection errors
    raise instead of reporting missing files. The check is skipped with
    the tests' fakes."""
    detect_card: Callable[[], Hardware] | None = None

    def card_check(self) -> Callable[[], Hardware] | None:
        if self.detect_card is not None:
            return self.detect_card
        from kitshot.setup import hardware

        return hardware.detect if self.renderer is default_renderer else None

    def models_check(self, model_cache_dir: Path | None = None) -> Callable[[str], bool] | None:
        """`model_cache_dir`: the model folder the real renderer's files are looked for in
        (FEAT-015); None: the Hugging Face cache the environment names."""
        if self.models_ready is not None:
            return self.models_ready
        from kitshot.setup import models

        if self.renderer is not default_renderer:
            return None
        return partial(models.ready_now, model_cache_dir=model_cache_dir)
