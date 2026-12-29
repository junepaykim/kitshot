"""Errors sorted into the kinds a person can act on (Phase 12e)."""

from __future__ import annotations

import pytest

from kitshot.core.problems import KINDS, UNKNOWN, diagnose, problem_values


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        # The line that started the UI plan: a raw CUDA message, and an AttributeError.
        ("Mine: RuntimeError: CUDA error: an illegal memory access was encountered", "gpu_fault"),
        ("AttributeError: 'NoneType' object has no attribute 'unet'", UNKNOWN),
        ("OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", "gpu_memory"),
        ("RuntimeError: CUDA error: out of memory", "gpu_memory"),  # memory, not a fault
        ("HIP error: out of memory", "gpu_memory"),
        ("HIP error: invalid device function", "unsupported_card"),
        ("hipErrorNoBinaryForGpu", "unsupported_card"),
        ("No HIP GPUs are available", "no_gpu"),
        ("HIP error: illegal address", "gpu_fault"),
        ("MIOPEN_STATUS_INTERNAL_ERROR", "gpu_fault"),
        ("RuntimeError: miopenStatusInternalError", "gpu_fault"),  # BUG-016
        ("rocblas_status_internal_error", "gpu_fault"),
        ("hipblas_status_not_initialized", "gpu_fault"),
        ("hipErrorLaunchFailure", "gpu_fault"),
        ("membership error in the queue", UNKNOWN),  # "hip error" only as a word
        ("AssertionError: Torch not compiled with CUDA enabled", "no_gpu"),
        ("CUDA error: no kernel image is available for execution on the device", "unsupported_card"),
        ("OSError: [Errno 28] No space left on device: 'data/masters/x.png'", "disk_full"),
        ("PermissionError: [WinError 5] Access is denied: 'C:\\\\FM\\\\graphics'", "no_permission"),
        ("PermissionError: [Errno 13] Permission denied: '/fm/graphics/kitshot'", "no_permission"),
        ("[WinError 32] The process cannot access the file because it is being used by another process", "file_in_use"),
        ("sqlite3.OperationalError: database is locked", "db_busy"),
        ("FM27's folder is not set and was not found on this PC", "folder"),
        ("No save found in /fm/games", "no_save"),
        ("career.fm kept changing while it was copied; is FM27 saving?", "save_busy"),
        ("age unknown", "age_unknown"),
        ("Mine: age unknown", "age_unknown"),
        ("image unknown", UNKNOWN),
        ("package unknown", UNKNOWN),
        ("the models are not downloaded yet: download them once from the dashboard", "models_missing"),
        ("HTTPSConnectionPool(host='huggingface.co'): Max retries exceeded", "network"),
        ("the download stopped (ReadTimeout: timed out)", "network"),
        ("", UNKNOWN),
        (None, UNKNOWN),
    ],
)  # fmt: skip
def test_diagnose(text: str | None, kind: str) -> None:
    assert diagnose(text) == kind


def test_every_kind_is_listed_once() -> None:
    assert len(set(KINDS)) == len(KINDS) and KINDS[-1] == UNKNOWN


@pytest.mark.parametrize(
    ("raw", "kind", "values"),
    [
        (
            "No save found in /fm/games. The Xbox app's cloud save (Career (2027).fm) was found.",
            "cloud_save",
            {"name": "Career (2027).fm"},
        ),
        (
            "No save found in /fm/games. Xbox cloud containers detected. Save as Local.",
            "cloud_save_unnamed",
            {},
        ),
        (
            (
                "NoSaveError: No save found in C:\\FM\\games, C:\\FM\\cloud\\games"
                ". Xbox / PC Game Pass may require saving as Local."
            ),
            "no_save",
            {"folders": "C:\\FM\\games, C:\\FM\\cloud\\games"},
        ),
        (
            "No save found in /fm/Cloud save (archive)/Xbox cloud containers detected./games",
            "no_save",
            {"folders": "/fm/Cloud save (archive)/Xbox cloud containers detected./games"},
        ),
        (
            "No save found in /fm/CUDA error/permission denied/games",
            "no_save",
            {"folders": "/fm/CUDA error/permission denied/games"},
        ),
        (
            "No save found in /fm/games, /fm/cloud/games",
            "no_save",
            {"folders": "/fm/games, /fm/cloud/games"},
        ),
        ("No save found", "no_save", {}),
        ("No save found in ", "no_save", {}),
        ("No such save: cloud save (2027).fm", "no_save", {}),
    ],
)
def test_missing_save_contract(raw: str, kind: str, values: dict[str, str]) -> None:
    assert diagnose(raw) == kind
    assert problem_values(kind, raw) == values


def test_cloud_kinds_precede_no_save() -> None:
    start = KINDS.index("cloud_save")
    assert KINDS[start : start + 3] == ("cloud_save", "cloud_save_unnamed", "no_save")
