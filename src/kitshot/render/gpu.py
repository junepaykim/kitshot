"""Offline GPU setup, fatal-error detection and temporary model placement.

Call `prepare_environment` before importing huggingface_hub, diffusers, timm or torch.
Rendering and tagging use only the local Hugging Face cache. Expandable CUDA segments
limit reserved memory and spilling into system RAM when Windows holds part of the card's memory.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

from kitshot.platform.memory import release_free_memory

_OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")


def prepare_environment() -> None:
    for key in _OFFLINE_FLAGS:
        os.environ[key] = "1"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if "torch" in sys.modules and "expandable_segments" not in os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    ):
        print("warning: torch was imported before the GPU environment was set", file=sys.stderr)


def is_cuda_oom(exc: RuntimeError) -> bool:
    """PyTorch's allocator exception or a CUDA driver out-of-memory message."""
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    message = str(exc).lower()
    return isinstance(exc, getattr(cuda, "OutOfMemoryError", ())) or (
        "cuda" in message and "out of memory" in message
    )


_FATAL_TYPES = frozenset({"AcceleratorError"})
_FATAL_TEXT = (
    "cuda error",
    "cudaerror",
    "device-side assert",
    "unspecified launch failure",
    "illegal memory access",
)


def is_fatal(exc: BaseException) -> bool:
    """Whether the error left the process's CUDA context dead.

    After such an error every later CUDA call fails too, freeing memory included: only a
    new process draws again. Running out of memory is not one: the context lives and the
    job can be tried again. Told from the type's name and the message, so no torch is
    needed; an error raised from another (`raise ... from`) counts if its cause does.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).lower()
        if "out of memory" not in text and (
            type(current).__name__ in _FATAL_TYPES or any(mark in text for mark in _FATAL_TEXT)
        ):
            return True
        current = current.__cause__ or current.__context__
    return False


def describe() -> str:
    """torch's version and the card, for the log; never raises and never imports torch."""
    torch = sys.modules.get("torch")
    if torch is None:
        return "torch not loaded"
    try:
        return (
            f"torch {torch.__version__}, CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}"
        )
    except Exception as exc:  # noqa: BLE001 - a dead context fails here too
        return (
            f"torch {getattr(torch, '__version__', '?')} (card not readable: {type(exc).__name__})"
        )


class DenoiserOffload:
    """Park the denoiser for encoding and remember an interrupted CUDA transfer."""

    def __init__(self) -> None:
        self._parked: Any | None = None

    @contextmanager
    def on_cpu(self, module: Any, *, enabled: bool) -> Iterator[None]:
        if not enabled:
            yield
            return
        self._parked = module
        try:
            module.to("cpu")
            yield
        finally:
            self.restore()

    def restore(self) -> None:
        if self._parked is not None:
            # A failed transfer can leave only some parameters on CUDA.
            self._parked.to("cuda")
            self._parked = None
            release_free_memory()


@contextmanager
def on_gpu(*modules: Any, device: str = "cuda", enabled: bool = True) -> Iterator[None]:
    """Move models that wait in system memory onto the GPU for the block, then back.

    Briefly used encoders and taggers release their VRAM while the UNet runs. Afterwards,
    return PyTorch's unused cache to the driver to lower memory held between steps.
    With `enabled` off, leave the models where they are.
    """
    if not enabled:
        yield
        return
    import torch  # loaded already: the models are torch modules

    with ExitStack() as cleanup:
        cleanup.callback(torch.cuda.empty_cache)
        try:
            for module in modules:
                # A single module may move some parameters before it runs out of VRAM.
                cleanup.callback(module.to, "cpu")
                module.to(device)
            yield
        except BaseException as original:
            try:
                cleanup.close()
            except Exception as secondary:
                if not is_fatal(original) and is_fatal(secondary):
                    secondary.add_note(f"Original GPU error: {type(original).__name__}: {original}")
                    raise
                original.add_note(f"GPU cleanup also failed: {secondary}")
            raise
