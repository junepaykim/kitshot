"""The CPU-only matting backend configures its own process lazily, before inference."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from kitshot.render import cutout, gpu
from kitshot.runtime import cpu_budget


@pytest.mark.parametrize(("usable", "budget"), [(1, 1), (3, 1), (5, 2), (8, 4), (64, 4)])
def test_companion_budget_uses_cpus_available_to_the_process(monkeypatch, usable, budget):
    monkeypatch.setattr(cpu_budget.os, "sched_getaffinity", lambda _: range(usable), raising=False)
    assert cpu_budget.cpu_environment() == dict.fromkeys(
        ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"), str(budget)
    )


def test_torch_and_masker_are_configured_on_first_use(monkeypatch):
    calls = []
    torch = SimpleNamespace(
        set_num_threads=lambda n: calls.append(("intra", n)),
        set_num_interop_threads=lambda n: calls.append(("inter", n)),
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(gpu, "prepare_environment", lambda: None)
    monkeypatch.setattr(cpu_budget, "_cpu_budget", lambda: 3)
    monkeypatch.setattr(
        cutout, "create_masker", lambda model, *, cpu_only: calls.append((model, cpu_only))
    )
    make = cpu_budget._cpu_factory()
    assert not calls
    make("matting")
    assert calls == [("intra", 3), ("inter", 1), ("matting", True)]
    make("matting")
    assert calls[3:] == [("matting", True)]


def test_windows_cpu_budget_observes_a_restricted_process_affinity(monkeypatch):
    import ctypes

    def affinity(_process, process_mask, system_mask):
        ctypes.cast(process_mask, ctypes.POINTER(ctypes.c_size_t))[0] = 0b1010
        ctypes.cast(system_mask, ctypes.POINTER(ctypes.c_size_t))[0] = 0xFFFF
        return 1

    monkeypatch.setattr(
        ctypes,
        "windll",
        SimpleNamespace(kernel32=SimpleNamespace(GetProcessAffinityMask=affinity)),
        raising=False,
    )
    monkeypatch.setattr(cpu_budget, "os", SimpleNamespace(name="nt", cpu_count=lambda: 16))
    assert cpu_budget._cpu_budget() == 1


def test_supervisor_import_and_construction_leave_cutout_libraries_cold(tmp_path):
    import subprocess

    probe = """
import sys
from pathlib import Path
class ForbiddenImports:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'transformers', 'onnxruntime'}:
            raise AssertionError(fullname)
sys.meta_path.insert(0, ForbiddenImports())
from kitshot.runtime.worker_process import WorkerProxy
WorkerProxy([], db_path=Path(sys.argv[1]))
"""
    subprocess.run([sys.executable, "-c", probe, str(tmp_path / "test.db")], check=True, timeout=30)
