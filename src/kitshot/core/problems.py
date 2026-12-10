"""What went wrong, as one of a few kinds a person can act on (Phase 12e).

Errors arrive as text: an exception's type and message from the worker, a sync or the model
download. The pages say what happened and what to do for the kind, with the text itself folded
away as the technical details. The first kind whose words the text contains wins, so the
narrower kinds come first (a "CUDA error: out of memory" is a memory problem, not a fault).
"""

from __future__ import annotations

import re

UNKNOWN = "unknown"

_KINDS: tuple[tuple[str, tuple[str | re.Pattern[str], ...]], ...] = (
    (
        "gpu_memory",
        (
            "out of memory",
            "outofmemoryerror",
            "cuda_error_out_of_memory",
            "cudaerrormemoryallocation",
        ),
    ),
    (
        "unsupported_card",
        (
            "no kernel image is available",
            "invalid device function",
            "hiperrornobinaryforgpu",
            "no binary for gpu",
        ),
    ),
    (
        "no_gpu",
        (
            "torch not compiled with cuda",
            "no cuda gpus are available",
            "no hip gpus are available",
            "cuda driver version is insufficient",
            "found no nvidia driver",
            "no cuda graphics card",
        ),
    ),
    (
        "gpu_fault",
        (
            "illegal memory access",
            "cuda error",
            re.compile(r"\bhip ?error"),
            "miopen_status_",
            "miopenstatus",  # miopenStatusInternalError, as torch reports it
            "rocblas_status_",
            "hipblas_status_",
            "device-side assert",
            "cudnn_status",
            "cublas_status",
            "unspecified launch failure",
            "gpu fault",
            "graphics driver",
        ),
    ),
    ("disk_full", ("no space left on device", "[errno 28]", "[winerror 112]", "disk is full")),
    ("no_permission", ("permission denied", "[errno 13]", "[winerror 5]", "access is denied")),
    ("file_in_use", ("[winerror 32]", "being used by another process")),
    ("db_busy", ("database is locked", "database is busy")),
    ("folder", ("folder is not set", "fm27's folder is not")),
    # Before no_save: its text also says "No save found" (FEAT-023).
    ("cloud_save", ("cloud save (",)),
    ("no_save", ("no save found", "no such save")),
    ("save_busy", ("kept changing while it was copied",)),
    ("age_unknown", (re.compile(r"\bage unknown\b"),)),
    (
        "models_missing",
        (
            "models are not downloaded",
            "localentrynotfounderror",
            "cannot find the requested files in the disk cache",
            "does not appear to have a file named",
        ),
    ),
    (
        "network",
        (
            "connectionerror",
            "connection refused",
            "connection reset",
            "max retries exceeded",
            "getaddrinfo failed",
            "name resolution",
            "timed out",
            "readtimeout",
            "sslerror",
        ),
    ),
)

KINDS = (*(kind for kind, _ in _KINDS), UNKNOWN)

_CLOUD_SAVE_NAME = re.compile(r"cloud save \((.+)\) was found", re.IGNORECASE)


def problem_values(kind: str, text: str | None) -> dict[str, str]:
    """What a kind's words name, taken from the error's text: for `cloud_save`, the save's
    name (`name`); nothing for the other kinds."""
    if kind != "cloud_save":
        return {}
    m = _CLOUD_SAVE_NAME.search(text or "")
    return {"name": m.group(1) if m else "?"}


def diagnose(text: str | None) -> str:
    """The kind of problem an error's text describes; UNKNOWN when none fits."""
    low = (text or "").lower()
    for kind, patterns in _KINDS:
        if any(pat in low if isinstance(pat, str) else pat.search(low) for pat in patterns):
            return kind
    return UNKNOWN
