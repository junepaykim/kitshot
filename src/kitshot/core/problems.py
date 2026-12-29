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
    ("cloud_save_unnamed", ("xbox cloud containers detected.",)),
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
_NO_SAVE_FOLDERS = re.compile(r"^(?:[\w.]+: )?No save found in ", re.IGNORECASE)
_NO_SUCH_SAVE = re.compile(r"^(?:[\w.]+: )?No such save:", re.IGNORECASE)
_XBOX_NOTICE = re.compile(
    r"\. (?=(?:(?:The )?Xbox app's |A |Xbox )?cloud save \(.+\) was found(?:[.,: ]|$)"
    r"|Xbox cloud containers detected\.(?: |$)|Xbox / PC Game Pass(?: |$))",
    re.IGNORECASE,
)


def problem_values(kind: str, text: str | None) -> dict[str, str]:
    """Extract the save name or searched folders from the raw error."""
    raw = text or ""
    if kind == "cloud_save":
        if start := _NO_SAVE_FOLDERS.match(raw):
            raw = _XBOX_NOTICE.split(raw[start.end() :], maxsplit=1)[-1]
        m = _CLOUD_SAVE_NAME.search(raw)
        return {"name": m.group(1) if m else "?"}
    if kind == "no_save" and (m := _NO_SAVE_FOLDERS.match(raw)):
        folders = _XBOX_NOTICE.split(raw[m.end() :], maxsplit=1)[0].strip()
        if folders:
            return {"folders": folders}
    return {}


def diagnose(text: str | None) -> str:
    """The kind of problem an error's text describes; UNKNOWN when none fits."""
    raw = text or ""
    # Folder names can contain error keywords. Only the appended Xbox notice
    # can change the classification of a missing-save message.
    if m := _NO_SAVE_FOLDERS.match(raw):
        parts = _XBOX_NOTICE.split(raw[m.end() :], maxsplit=1)
        notice = parts[1].lower() if len(parts) > 1 else ""
        if notice.startswith("xbox cloud containers detected."):
            return "cloud_save_unnamed"
        if notice and not notice.startswith("xbox / pc game pass"):
            return "cloud_save"
        return "no_save"
    if _NO_SUCH_SAVE.match(raw):
        return "no_save"
    low = raw.lower()
    for kind, patterns in _KINDS:
        if any(pat in low if isinstance(pat, str) else pat.search(low) for pat in patterns):
            return kind
    return UNKNOWN
