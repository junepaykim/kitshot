"""Create standalone alpha masks from checked RGB masters, without a renderer or tagger."""

from __future__ import annotations

import sqlite3
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.persistence import masks
from kitshot.persistence.image_store import atomic_image, mask_output_session
from kitshot.platform.retention_locks import private_path, private_root
from kitshot.render.gpu import is_fatal
from kitshot.runtime.contracts import LogFn

if TYPE_CHECKING:
    from PIL.Image import Image

type Masker = Callable[["Image"], "Image"]


def _load(model: str) -> Masker:
    from kitshot.render.cutout import create_masker

    return create_masker(model, cpu_only=True)


def model_ready(model: str) -> bool:
    """Check the local model cache without loading the masker."""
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
        available: Callable[[str], bool] = model_ready,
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
        *,
        publish: bool = True,
        publisher: masks.Publisher = "sync",
    ) -> bool:
        """Return whether this request committed a mask for its current master."""
        from PIL import Image as PILImage

        if not masks.is_running(conn, task):
            return False
        with ExitStack() as writers:
            try:
                master = masks.data_file(data_dir, task.master, "masters")
                source_sha = masks.digest(master)
                with PILImage.open(master) as source:
                    rgb = source.convert("RGB")
                if self._masker is None:
                    self._masker = self._factory(task.model)
                alpha = self._masker(rgb)
                if not masks.is_running(conn, task):
                    return False
                if alpha.mode != "L" or alpha.size != rgb.size:
                    raise ValueError("The cutout model returned a mask with the wrong mode or size")
                low, high = alpha.getextrema()
                if low == high:
                    raise ValueError("The cutout mask contains no subject boundary")
                stat = master.stat()
                # A picked candidate can become current during inference. The source's content
                # must still match, and finish() compares the selected image and master in SQLite.
                if masks.digest(master) != source_sha:
                    raise ValueError(
                        "The source portrait changed while its mask was being prepared"
                    )
                relative = f"masks/{task.model}/{source_sha}.png"
                writers.enter_context(masks.output_lock(data_dir))
                if not masks.is_running(conn, task):
                    return False
                root = private_root(data_dir)
                dest = private_path(root, root / relative)
                committed = writers.enter_context(mask_output_session(data_dir))
                if dest.is_file() and masks.is_referenced(conn, relative):
                    # Two selections with identical sources share this filename. A fresh
                    # inference must not replace the matte captured by a published recipe.
                    with PILImage.open(dest) as existing:
                        existing.load()
                        if (
                            existing.format != "PNG"
                            or existing.mode != "L"
                            or existing.size != rgb.size
                        ):
                            raise ValueError("The retained portrait matte is invalid")
                else:
                    with atomic_image(dest) as temp:
                        alpha.save(temp, format="PNG")
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                masks.fail(conn, task, message)
                log(f"Portrait mask failed for {task.master}: {message}", "warning")
                if is_fatal(exc):
                    raise FatalMaskError(message) from exc
                return False
            attached = masks.finish(
                conn,
                career_id,
                task,
                source_sha,
                stat,
                relative,
                publish_cutout=publish_cutout,
                publish=publish,
                publisher=publisher,
            )
            if attached:
                committed()
            return attached
