"""Execute quiet disposable trials against a synthetic torch module."""

from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace

import pytest
from support.paths import ROOT

from kitshot.platform import procs
from kitshot.render import rocm_probe

_FAKE_TORCH = """
from contextlib import contextmanager, nullcontext
from math import exp
from pathlib import Path
from types import SimpleNamespace
import os
import sys
import time

version = SimpleNamespace(hip="7.17")
float16 = "float16"
inference_mode = nullcontext
assert sys.prefix == os.environ["PROBE_TEST_PREFIX"]
assert sys.executable == os.environ["PROBE_TEST_EXECUTABLE"]
mode = os.environ["PROBE_TEST_MODE"]
expected_backend = os.environ["PROBE_TEST_BACKEND"]
expected_device = "cuda:1"
current_backend = None
selected_device = None
launched = False
synchronized = False
last_shape = None

def set_device(device):
    global selected_device
    assert device == expected_device
    selected_device = device

def synchronize(device):
    global synchronized
    assert launched and selected_device == device == expected_device
    if mode == "delayed-fault" or (mode == "cross-fault" and last_shape[2] != last_shape[3]):
        raise RuntimeError("HIP error: hipErrorInvalidValue")
    if mode == "crash":
        os._exit(31)
    if mode == "malformed":
        print("not a reply")
    if mode == "hang":
        Path(os.environ["PROBE_TEST_READY"]).write_text(str(os.getpid()))
        time.sleep(60)
    synchronized = True

cuda = SimpleNamespace(set_device=set_device, synchronize=synchronize)

@contextmanager
def kernel(backend):
    global current_backend
    assert current_backend is None and backend == expected_backend
    current_backend = backend
    yield
    current_backend = None

class Tensor:
    def __init__(self, shape=(), value=None):
        self.shape = shape
        self.value = value
        self.offset = 0

    def __truediv__(self, right):
        assert right == 64 and self.shape == (64,)
        return self

    def __add__(self, right):
        assert self.shape == (64,) and 0 < right < 0.25
        return Tensor(self.shape, right)

    def __getitem__(self, index):
        self.row = index[1]
        return self

    def neg_(self):
        self.negated = True

    def fill_(self, value):
        self.filled = value

    def expand_as(self, key):
        assert self.shape == (64,)
        return Tensor(key.shape)

    def contiguous(self):
        return self

    def add_(self, offset):
        self.offset = offset

    def all(self):
        return self

    def item(self):
        assert synchronized
        return mode != "nonfinite"

def arange(size, *, dtype, device):
    assert dtype == float16 and device == selected_device
    return Tensor((size,))

def full(shape, value, *, dtype, device):
    assert current_backend == expected_backend
    assert shape[0] in (1, 2) and shape[1] in (10, 20) and shape[3] == 64
    assert dtype == float16 and device == selected_device
    return Tensor(shape, value)

def zeros(shape, *, dtype, device):
    return full(shape, 0.0, dtype=dtype, device=device)

def sdp_params(query, key, value, mask, dropout, causal, gqa):
    assert current_backend == expected_backend
    assert mask is None and not dropout and not causal and not gqa
    return query, key, value

def can_use(params):
    assert current_backend == expected_backend
    query, key, value = params
    assert key.shape == value.shape and query.shape[:2] == key.shape[:2]
    return mode != "self-only" or query.shape[2] == key.shape[2]

def sdpa(query, key, value):
    global launched, synchronized, last_shape
    assert current_backend == expected_backend
    assert (query.value, query.negated, key.value, key.filled, value.offset) == (
        0.5, True, 0.0, 0.25, 0.25
    )
    last_shape = (*query.shape[:3], key.shape[2])
    if mode == "cross-only" and query.shape[2] == key.shape[2]:
        raise RuntimeError("No available kernel. Aborting execution.")
    if mode == "self-only":
        assert query.shape[2] == key.shape[2]
    launched = True
    synchronized = False
    return Tensor(query.shape)

def isfinite(tensor):
    assert synchronized
    return tensor

def allclose(sample, expected, *, atol, rtol):
    assert synchronized and atol == 0.002 and rtol == 0
    assert sample.shape[:3] == last_shape[:3] and expected.shape == (64,)
    tokens = last_shape[-1]
    assert sample.row in (0, -1)
    weight = (tokens // 2) * exp(1.0 if sample.row == 0 else -1.0)
    assert abs(expected.value - 0.25 * weight / (weight + tokens - tokens // 2)) < 1e-12
    return mode != "zero"

backends = SimpleNamespace(
    cuda=SimpleNamespace(
        SDPAParams=(lambda: None) if mode == "params-signature" else sdp_params,
        can_use_flash_attention=can_use,
        can_use_efficient_attention=can_use,
    )
)

nn = SimpleNamespace(
    attention=SimpleNamespace(
        sdpa_kernel=kernel,
        SDPBackend=SimpleNamespace(FLASH_ATTENTION="flash", EFFICIENT_ATTENTION="efficient"),
    ),
    functional=SimpleNamespace(scaled_dot_product_attention=sdpa),
)
if mode == "no-api":
    del nn.attention.sdpa_kernel
"""


@pytest.fixture
def setup_probe(tmp_path, monkeypatch):
    (tmp_path / "torch.py").write_text(_FAKE_TORCH, encoding="utf-8")
    ready = tmp_path / "probe-ready"
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT / "src")]),
        "PROBE_TEST_READY": str(ready),
        "PROBE_TEST_PREFIX": sys.prefix,
        "PROBE_TEST_EXECUTABLE": sys.executable,
    }
    children = []
    original = procs.popen_quiet

    def record(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(procs, "popen_quiet", record)
    return env, children, ready


@pytest.mark.parametrize(
    ("backend", "mode", "status", "reason"),
    [
        ("flash", "normal", "passed", ""),
        ("efficient", "normal", "passed", ""),
        ("flash", "no-api", "unavailable", "sdpa_kernel"),
        ("flash", "params-signature", "unavailable", "positional arguments"),
        ("flash", "cross-fault", "failed", "hipErrorInvalidValue"),
        ("flash", "delayed-fault", "failed", "hipErrorInvalidValue"),
        ("flash", "crash", "crashed", "exit code 31"),
        ("flash", "malformed", "malformed", "invalid probe reply"),
        ("efficient", "nonfinite", "failed", "unexpected SDPA output"),
        ("efficient", "zero", "failed", "unexpected SDPA output"),
    ],
)
def test_real_probe_subprocess_checks_backend_and_synchronization(
    setup_probe, backend, mode, status, reason
):
    env, children, _ = setup_probe
    env.update(PROBE_TEST_MODE=mode, PROBE_TEST_BACKEND=backend)
    result = rocm_probe.probe_backend("cuda:1", backend, env)
    assert result.backend == backend
    assert result.status == status, result.reason
    assert reason in result.reason
    assert bool(result.shapes) == (status == "passed")
    assert len(children) == 1 and children[0].poll() is not None


@pytest.mark.parametrize("stage", ("open", "close"))
def test_temp_file_permission_error_makes_probe_unavailable(setup_probe, monkeypatch, stage):
    env, children, _ = setup_probe
    env.update(PROBE_TEST_MODE="normal", PROBE_TEST_BACKEND="flash")
    temporary_file = rocm_probe.TemporaryFile

    @contextmanager
    def inaccessible_temp_file():
        if stage == "open":
            raise PermissionError("cannot open probe output")
        with temporary_file() as output:
            yield output
        raise PermissionError("cannot close probe output")

    monkeypatch.setattr(rocm_probe, "TemporaryFile", inaccessible_temp_file)
    result = rocm_probe.probe_backend("cuda:1", "flash", env)
    assert result == rocm_probe.BackendResult(
        "flash", "unavailable", f"cannot {stage} probe output"
    )
    assert len(children) == (1 if stage == "close" else 0)
    assert all(child.poll() is not None for child in children)


def test_trials_have_isolated_contexts_after_a_deferred_fault(setup_probe):
    env, children, _ = setup_probe
    flash_env = dict(env, PROBE_TEST_MODE="delayed-fault", PROBE_TEST_BACKEND="flash")
    efficient_env = dict(env, PROBE_TEST_MODE="normal", PROBE_TEST_BACKEND="efficient")
    assert rocm_probe.probe_backend("cuda:1", "flash", flash_env).status == "failed"
    assert rocm_probe.probe_backend("cuda:1", "efficient", efficient_env).status == "passed"
    assert len(children) == 2 and all(child.poll() is not None for child in children)


@pytest.mark.parametrize(("mode", "self_attention"), [("self-only", True), ("cross-only", False)])
def test_clean_shape_rejections_preserve_other_shapes(setup_probe, mode, self_attention):
    env, children, _ = setup_probe
    env.update(PROBE_TEST_MODE=mode, PROBE_TEST_BACKEND="flash")
    result = rocm_probe.probe_backend("cuda:1", "flash", env)
    assert result.status == "passed", result.reason
    assert result.shapes == tuple(
        shape
        for shape in rocm_probe.CANDIDATE_SHAPES
        if (shape.query_tokens == shape.key_tokens) == self_attention
    )
    assert len(children) == 1 and children[0].poll() is not None


@pytest.mark.parametrize(
    "shapes",
    [[], [[True, 10, 4096, 4096]], [[2, 10, 4095, 4095]], [[2, 10, 4096, 4096]] * 2],
)
def test_passed_reply_rejects_malformed_shapes(shapes):
    data = json.dumps(
        {"backend": "flash", "status": "passed", "reason": "", "shapes": shapes}
    ).encode()
    assert rocm_probe._decode_reply(data, "flash").status == "malformed"


def test_probe_matrix_prioritizes_spatial_shapes_and_bounds_cross_attention():
    shapes = rocm_probe.CANDIDATE_SHAPES
    assert shapes[0] == (2, 10, 4096, 4096)
    assert len(shapes) == len(set(shapes)) == 144
    spatial = [shape for shape in shapes if shape.query_tokens == shape.key_tokens]
    assert list(shapes[:24]) == spatial
    assert {shape.query_tokens for shape in spatial if shape.heads == 10} == {
        4032,
        4096,
        6400,
        6624,
        9072,
        9216,
    }
    assert {shape.key_tokens for shape in shapes[24:]} == {16, 77, 154, 231, 308}
    assert {shape.batch for shape in shapes} == {1, 2}
    assert {shape.heads for shape in shapes} == {10, 20}


def test_probe_work_budget_retains_completed_shapes(monkeypatch):
    now = iter([0.0, 0.1, rocm_probe.SHAPE_BUDGET + 0.1])
    monkeypatch.setattr(rocm_probe, "monotonic", lambda: next(now))
    monkeypatch.setattr(rocm_probe, "backend_kernel", lambda *_: nullcontext())
    checked = []

    def check(_, device, backend, shape, channels):
        assert device == "cuda:1" and backend == "flash" and channels == 1
        checked.append(shape)
        return True

    monkeypatch.setattr(rocm_probe, "_test_shape", check)
    torch = SimpleNamespace(
        cuda=SimpleNamespace(set_device=lambda _: None),
        version=SimpleNamespace(hip="7.17"),
        inference_mode=nullcontext,
        arange=lambda *_args, **_kwargs: rocm_probe.HEAD_DIM,
        float16=object(),
    )
    result = rocm_probe._trial(torch, "cuda:1", "flash")
    assert result.status == "passed"
    assert result.shapes == tuple(checked) == rocm_probe.CANDIDATE_SHAPES[:1]


def test_trial_timeout_kills_and_reaps_the_process(setup_probe):
    env, children, ready = setup_probe
    env.update(PROBE_TEST_MODE="hang", PROBE_TEST_BACKEND="flash")
    result = rocm_probe.probe_backend("cuda:1", "flash", env, timeout=2.0)
    assert result.status == "timeout"
    assert len(children) == 1
    assert int(ready.read_text()) == children[0].pid
    assert children[0].poll() is not None


def _wait_for(path: Path) -> None:
    deadline = monotonic() + 5.0
    while monotonic() < deadline:
        if path.exists() and path.stat().st_size:
            return
        sleep(0.025)
    pytest.fail("helper did not start")


def test_probe_cancellation_reaps_and_prevents_another_trial(setup_probe):
    env, children, ready = setup_probe
    env.update(PROBE_TEST_MODE="hang", PROBE_TEST_BACKEND="flash")
    probes = rocm_probe.ProbeSession()
    with ThreadPoolExecutor(max_workers=1) as pool:

        def try_probes():
            with probes.activate():
                return [
                    rocm_probe.probe_backend("cuda:1", backend, env)
                    for backend in ("flash", "efficient")
                ]

        future = pool.submit(try_probes)
        try:
            _wait_for(ready)
        finally:
            probes.cancel()
        results = future.result(timeout=5)
    assert [result.status for result in results] == ["cancelled", "cancelled"]
    assert len(children) == 1
    assert int(ready.read_text()) == children[0].pid
    assert children[0].poll() is not None


@pytest.mark.skipif(sys.platform != "win32", reason="requires Windows process jobs")
@pytest.mark.parametrize("terminate", ("interpreter", "launcher"))
def test_killing_worker_process_also_kills_probe(setup_probe, tmp_path, terminate):
    import ctypes as ct
    from ctypes import wintypes as win

    env, _, ready = setup_probe
    env.update(PROBE_TEST_MODE="hang", PROBE_TEST_BACKEND="flash")
    worker_pid = tmp_path / "worker-pid"
    env["PROBE_TEST_WORKER_PID"] = str(worker_pid)
    worker = procs.popen_quiet(
        [
            sys.executable,
            "-c",
            (
                "import os; from pathlib import Path; "
                "from kitshot.render.rocm_probe import probe_backend; "
                "Path(os.environ['PROBE_TEST_WORKER_PID']).write_text(str(os.getpid())); "
                "probe_backend('cuda:1', 'flash', os.environ, timeout=30)"
            ),
        ],
        env=env,
    )
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (win.DWORD, win.BOOL, win.DWORD)
    kernel.OpenProcess.restype = win.HANDLE
    kernel.WaitForSingleObject.argtypes = (win.HANDLE, win.DWORD)
    kernel.WaitForSingleObject.restype = win.DWORD
    kernel.TerminateProcess.argtypes = (win.HANDLE, win.UINT)
    kernel.TerminateProcess.restype = win.BOOL
    kernel.CloseHandle.argtypes = (win.HANDLE,)
    kernel.CloseHandle.restype = win.BOOL
    owner = helper = None
    try:
        _wait_for(ready)
        owner = kernel.OpenProcess(0x100000 | 0x0001, False, int(worker_pid.read_text()))
        helper = kernel.OpenProcess(0x100000 | 0x0001, False, int(ready.read_text()))
        assert owner and helper
        if terminate == "interpreter":
            assert kernel.TerminateProcess(owner, 1)
        else:
            worker.kill()  # the supervisor's Popen PID, a venv redirector on Windows
        worker.wait(timeout=5)
        assert kernel.WaitForSingleObject(owner, 5000) == 0
        assert kernel.WaitForSingleObject(helper, 5000) == 0
    finally:
        if owner:
            if kernel.WaitForSingleObject(owner, 0) != 0:
                kernel.TerminateProcess(owner, 1)
            kernel.CloseHandle(owner)
        if worker.poll() is None:
            worker.kill()
            worker.wait(timeout=5)
        if helper:
            if kernel.WaitForSingleObject(helper, 0) != 0:
                kernel.TerminateProcess(helper, 1)
            kernel.CloseHandle(helper)
