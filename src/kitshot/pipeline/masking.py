"""Create standalone alpha masks from checked RGB masters, without a renderer or tagger."""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from kitshot.persistence import masks
from kitshot.render.gpu import is_fatal
from kitshot.runtime.contracts import LogFn

if TYPE_CHECKING:
    from PIL.Image import Image

type Masker = Callable[["Image"], "Image"]


def _load(model: str) -> Masker:
    from kitshot.render.cutout import create_masker

    return create_masker(model)


def _ready(model: str) -> bool:
    from kitshot.setup.models import status

    try:
        return status(model).ready
    except OSError:
        return False


class FatalMaskError(RuntimeError):
    """A mask computation left the worker's CUDA context unusable."""


class MaskProcessor:
    def __init__(
        self,
        factory: Callable[[str], Masker] = _load,
        available: Callable[[str], bool] = _ready,
    ) -> None:
        self._factory = factory
        self._available = available
        self._masker: Masker | None = None

    def ready(self) -> bool:
        return self._available(masks.MODEL)

    @property
    def loaded(self) -> bool:
        return self._masker is not None

    def unload(self) -> None:
        self._masker = None

    def process(
        self,
        conn: sqlite3.Connection,
        career_id: int,
        data_dir: Path,
        task: masks.Task,
        publish_cutout: Callable[[], bool],
        log: LogFn,
    ) -> None:
        from PIL import Image as PILImage

        if not masks.is_running(conn, task):
            return
        try:
            master = masks.data_file(data_dir, task.master, "masters")
            source_sha = masks.digest(master)
            with PILImage.open(master) as source:
                rgb = source.convert("RGB")
            if self._masker is None:
                self._masker = self._factory(task.model)
            alpha = self._masker(rgb)
            if not masks.is_running(conn, task):
                return
            if alpha.mode != "L" or alpha.size != rgb.size:
                raise ValueError("The cutout model returned a mask with the wrong mode or size")
            low, high = alpha.getextrema()
            if low == high:
                raise ValueError("The cutout mask contains no subject boundary")
            stat = master.stat()
            # A picked candidate can become current during inference. The source's content
            # must still match, and finish() compares the selected image and master in SQLite.
            if masks.digest(master) != source_sha:
                raise ValueError("The source portrait changed while its mask was being prepared")
            relative = f"masks/{task.model}/{source_sha}.png"
            dest = masks.data_file(data_dir, relative, "masks")
            dest.parent.mkdir(parents=True, exist_ok=True)
            temp = dest.with_name(f".{uuid4().hex}.part")
            try:
                alpha.save(temp, format="PNG")
                os.replace(temp, dest)
            finally:
                temp.unlink(missing_ok=True)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            masks.fail(conn, task, message)
            log(f"Portrait mask failed for {task.master}: {message}", "warning")
            if is_fatal(exc):
                raise FatalMaskError(message) from exc
            return
        masks.finish(
            conn, career_id, task, source_sha, stat, relative, publish_cutout=publish_cutout()
        )
