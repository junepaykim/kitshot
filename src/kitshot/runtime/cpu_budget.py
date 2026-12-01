"""CPU thread budget and lazy CPU-only matting backend setup for the companion child."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kitshot.pipeline.masking import Masker


def _cpu_budget() -> int:
    if hasattr(os, "sched_getaffinity"):
        usable = len(os.sched_getaffinity(0))
    else:
        usable = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        if os.name == "nt":
            # Python 3.12 has no affinity-aware os.process_cpu_count on Windows.
            # The current-process pseudo-handle works in either pointer width.
            import ctypes

            mask, system = ctypes.c_size_t(), ctypes.c_size_t()
            if (
                ctypes.windll.kernel32.GetProcessAffinityMask(
                    ctypes.c_void_p(-1), ctypes.byref(mask), ctypes.byref(system)
                )
                and mask.value
            ):
                usable = mask.value.bit_count()
    return max(1, min(4, usable // 2))


def cpu_environment() -> dict[str, str]:
    return dict.fromkeys(
        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), str(_cpu_budget())
    )


def _cpu_factory() -> Callable[[str], Masker]:
    configured = False

    def create(model: str) -> Masker:
        nonlocal configured
        from kitshot.render.cutout import create_masker
        from kitshot.render.gpu import prepare_environment

        prepare_environment()
        import torch

        if not configured:
            torch.set_num_threads(_cpu_budget())
            torch.set_num_interop_threads(1)
            configured = True
        return create_masker(model, cpu_only=True)

    return create
