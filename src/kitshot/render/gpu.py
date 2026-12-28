"""Offline GPU setup, fatal-error detection and temporary model placement.

Call `prepare_environment` before importing huggingface_hub, diffusers, timm or torch.
Rendering and tagging use only the local Hugging Face cache. Expandable CUDA segments
limit reserved memory and spilling into system RAM when Windows holds part of the card's memory.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from functools import cache
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kitshot.locations import PROJECT_ROOT
from kitshot.platform.memory import release_free_memory

if TYPE_CHECKING:
    from kitshot.setup.hardware import Hardware

_OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY")
ROCM_SDPA_EXPERIMENTAL = "TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"
_aotriton_defaulted = False
MIOPEN_FOLDERS = ("MIOPEN_CUSTOM_CACHE_DIR", "MIOPEN_USER_DB_PATH")
"""Where MIOpen keeps its compiled kernels and its tuning database (both SQLite files)."""


def prepare_environment() -> None:
    global _aotriton_defaulted
    for key in _OFFLINE_FLAGS:
        os.environ[key] = "1"
    if windows_rocm():
        # HIP's expandable segments are unverified on Windows (BUG-016): keep the default.
        # Called both at process startup and before each model import.
        if ROCM_SDPA_EXPERIMENTAL not in os.environ:
            os.environ[ROCM_SDPA_EXPERIMENTAL] = "1"
            _aotriton_defaulted = True
        use_ascii_miopen_folder()
        return
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    if "torch" in sys.modules and "expandable_segments" not in os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    ):
        print("warning: torch was imported before the GPU environment was set", file=sys.stderr)


@cache
def windows_rocm(
    platform: str = sys.platform, version: Callable[[str], str] = metadata.version
) -> bool:
    """Whether this is the experimental AMD setup: AMD's ROCm torch on Windows (FEAT-004).

    Read from the installed torch's version (`2.15.0+rocm10.2.0`) without importing it: the
    allocator and MIOpen take their settings from the environment before torch runs.
    """
    if platform != "win32":
        return False
    try:
        installed = version("torch")
    except (metadata.PackageNotFoundError, KeyError):  # KeyError: no METADATA (broken install)
        return False
    return "+rocm" in (installed or "")


def miopen_folder_choices(data_dir: Path, environ: Mapping[str, str]) -> list[Path]:
    """Folders for MIOpen's files, best first, keeping only paths written in ASCII.

    MIOpen in ROCm 10.2 opens its SQLite files with the path in the Windows ANSI code page
    where SQLite expects UTF-8 (ROCm/rocm-libraries#11903). Under a non-ASCII user name its
    default folder in the user profile then fails to open and every convolution raises
    `miopenStatusInternalError` (BUG-016). Kitshot's data folder comes first; the default
    install sits in the user profile, so the shared ProgramData folder is the fallback.
    """
    program_data = Path(environ.get("ProgramData") or r"C:\ProgramData")
    choices = (data_dir / "miopen", program_data / "Kitshot" / "miopen")
    return [folder for folder in choices if str(folder).isascii()]


def use_ascii_miopen_folder(data_dir: Path | None = None) -> Path | None:
    """Point MIOpen at the first ASCII folder that can be created, unless the user already
    chose its folders. `data_dir` defaults to the install's `data` folder, which also holds
    `gpu-backend.txt`. Returns the folder set, or None when none was."""
    if all(name in os.environ for name in MIOPEN_FOLDERS):
        return None
    if data_dir is None:
        data_dir = PROJECT_ROOT / "data"
    for folder in miopen_folder_choices(data_dir, os.environ):
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            continue
        for name in MIOPEN_FOLDERS:
            os.environ.setdefault(name, str(folder))
        return folder
    print("warning: no ASCII folder for MIOpen's kernel cache could be made", file=sys.stderr)
    return None


def select_amd_device(torch: Any, cards: Sequence[Hardware]) -> Hardware | None:
    """On a ROCm build, the supported Radeon with the most memory, made this thread's current
    device when there are several (`"cuda"` then means that card). None on a CUDA build."""
    if not getattr(torch.version, "hip", None):
        return None
    from kitshot.setup.hardware import best_amd_device

    card = best_amd_device(cards)
    if card is not None and len(cards) > 1:
        torch.cuda.set_device(card.device)
    return card


def use_amd_device() -> None:
    """Draw on the chosen Radeon, not on a Ryzen iGPU listed first (experimental AMD setup).

    The current device belongs to a thread, so the worker calls this where it builds the
    renderer and the tagger: in its drawing thread, before a model reaches the GPU. Nothing
    changes on a CUDA build. The first Windows ROCm drawing factory also establishes
    the attention policy, after selection and before building either GPU model.
    """
    prepare_environment()
    import torch

    if not getattr(torch.version, "hip", None):
        return
    from kitshot.setup.hardware import hip_devices

    card = select_amd_device(torch, hip_devices(torch))
    if windows_rocm():
        from kitshot.render.rocm_attention import initialize

        defaulted = _aotriton_defaulted and os.environ[ROCM_SDPA_EXPERIMENTAL] == "1"
        initialize(
            torch,
            card.device if card else None,
            name=card.name if card else None,
            arch=card.arch if card else None,
            origin="default" if defaulted else "override",
        )


def is_cuda_oom(exc: RuntimeError) -> bool:
    """PyTorch's allocator exception or a CUDA or HIP out-of-memory message."""
    cuda = getattr(sys.modules.get("torch"), "cuda", None)
    message = str(exc).lower()
    return isinstance(exc, getattr(cuda, "OutOfMemoryError", ())) or (
        "out of memory" in message
        and ("cuda" in message or re.search(r"\bhip\b", message) is not None)
    )


_FATAL_TYPES = frozenset({"AcceleratorError"})
_FATAL_TEXT = (
    "cuda error",
    "cudaerror",
    "device-side assert",
    "unspecified launch failure",
    "illegal memory access",
)
_FATAL_HIP = re.compile(r"\bhip ?error")
"""ROCm's "HIP error: ..." and hipError... names, but not "ownership error"."""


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
            type(current).__name__ in _FATAL_TYPES
            or any(mark in text for mark in _FATAL_TEXT)
            or _FATAL_HIP.search(text) is not None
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
        hip = getattr(torch.version, "hip", None)
        runtime = f"ROCm {hip}" if hip else f"CUDA {torch.version.cuda}"
        return f"torch {torch.__version__}, {runtime}, {torch.cuda.get_device_name()}"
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
        except BaseException as original:
            if is_fatal(original):
                raise
            try:
                self.restore()
            except BaseException as secondary:
                if is_fatal(secondary):
                    secondary.add_note(f"Original GPU error: {original}")
                    raise
                original.add_note(f"GPU placement restoration failed: {secondary}")
            raise
        else:
            self.restore()

    def restore(self) -> None:
        if self._parked is not None:
            # A failed transfer can leave only some parameters on CUDA.
            self._parked.to("cuda")
            self._parked = None
            release_free_memory()


@contextmanager
def temporary_placement(
    module: Any, device: str, restore_device: str, *, failed: Callable[[], None]
) -> Iterator[None]:
    """Restore even a partial transfer, and invalidate the owner if restoration fails."""
    try:
        module.to(device)
        yield
    except BaseException as original:
        if is_fatal(original):
            failed()
            raise
        try:
            module.to(restore_device)
        except BaseException as secondary:
            failed()
            if is_fatal(secondary):
                secondary.add_note(f"Original GPU error: {original}")
                raise
            original.add_note(f"GPU placement restoration failed: {secondary}")
        raise
    else:
        try:
            module.to(restore_device)
        except BaseException:
            failed()
            raise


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
            if is_fatal(original):
                cleanup.pop_all()
                raise
            try:
                cleanup.close()
            except Exception as secondary:
                if not is_fatal(original) and is_fatal(secondary):
                    secondary.add_note(f"Original GPU error: {type(original).__name__}: {original}")
                    raise
                original.add_note(f"GPU cleanup also failed: {secondary}")
            raise
