"""ROCm policy applies in drawing factories and scopes the real input to a proven kernel."""

from __future__ import annotations

import builtins
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from kitshot.render import gpu, renderer, rocm_attention, tagger, zimage
from kitshot.render.rocm_diagnostics import observing
from kitshot.render.rocm_probe import AttentionShape, BackendResult
from kitshot.runtime.dependencies import default_renderer, default_tagger
from kitshot.setup import hardware

SAFE = {"math": True, "flash": False, "efficient": False, "cudnn": False}
SELF = AttentionShape(2, 10, 4096, 4096)
TEXT = AttentionShape(2, 10, 4096, 77)


def _passed(backend):
    return BackendResult(backend, "passed", shapes=(SELF, TEXT))


@pytest.fixture(autouse=True)
def fresh_policy(monkeypatch):
    monkeypatch.setattr(gpu, "_aotriton_defaulted", False)
    monkeypatch.setattr(rocm_attention, "_policies", {})
    monkeypatch.setattr(rocm_attention, "_current", None)
    monkeypatch.setenv(gpu.ROCM_SDPA_EXPERIMENTAL, "1")


@pytest.fixture
def torch(monkeypatch):
    flags = dict.fromkeys(SAFE, True)
    flags["math"] = False
    cuda = SimpleNamespace()
    cuda.enable_math_sdp = lambda value: flags.update(math=value)
    cuda.enable_flash_sdp = lambda value: flags.update(flash=value)
    cuda.enable_mem_efficient_sdp = lambda value: flags.update(efficient=value)
    cuda.enable_cudnn_sdp = lambda value: flags.update(cudnn=value)
    cuda.SDPAParams = lambda *args: args
    cuda.can_use_flash_attention = lambda params: flags["flash"]
    cuda.can_use_efficient_attention = lambda params: flags["efficient"]

    @contextmanager
    def sdpa_kernel(backend):
        saved = flags.copy()
        flags.update({name: name == backend for name in flags})
        try:
            yield
        finally:
            flags.update(saved)

    result = SimpleNamespace(
        version=SimpleNamespace(hip="7.17", cuda=None),
        backends=SimpleNamespace(cuda=cuda),
        nn=SimpleNamespace(
            attention=SimpleNamespace(
                sdpa_kernel=sdpa_kernel,
                SDPBackend=SimpleNamespace(
                    FLASH_ATTENTION="flash", EFFICIENT_ATTENTION="efficient"
                ),
            )
        ),
        float16=object(),
        flags=flags,
        cuda=SimpleNamespace(),
    )
    monkeypatch.setitem(sys.modules, "torch", result)
    return result


@pytest.mark.parametrize(
    ("flash", "efficient", "expected"),
    [
        ("passed", "passed", ("flash", "efficient")),
        ("failed", "passed", ("efficient",)),
        ("passed", "timeout", ("flash",)),
        ("malformed", "crashed", ()),
    ],
)
def test_only_passing_backends_enter_policy(monkeypatch, torch, flash, efficient, expected):
    statuses = {"flash": flash, "efficient": efficient}
    requests = []

    def probe(device, backend, env):
        assert torch.flags == SAFE
        requests.append((device, backend, env[gpu.ROCM_SDPA_EXPERIMENTAL]))
        status = statuses[backend]
        shapes = (SELF,) if status == "passed" else ()
        return BackendResult(backend, status, "probe result", shapes)

    monkeypatch.setattr(rocm_attention, "probe_backend", probe)
    seen = []
    with observing(seen.append):
        policy = rocm_attention.initialize(torch, 1)
    pending, decision = seen
    assert pending.flash == pending.efficient == "pending"
    assert (decision.flash, decision.efficient) == (flash, efficient)
    assert decision.flash_reason == decision.efficient_reason == "probe result"
    assert decision.eligible == expected
    assert decision.math_enabled is None
    assert policy is rocm_attention.current_policy()
    assert policy is rocm_attention.initialize(torch, 1)
    assert requests == [("cuda:1", "flash", "1"), ("cuda:1", "efficient", "1")]
    assert policy.backends == expected
    assert policy.mode == ("scoped-sdpa" if expected else "bounded")
    assert [result.reason for result in policy.results] == ["probe result", "probe result"]


@pytest.mark.parametrize("flag", ("0", "1"))
def test_opt_out_and_missing_dispatch_api_keep_safe_defaults(monkeypatch, torch, flag):
    monkeypatch.setenv(gpu.ROCM_SDPA_EXPERIMENTAL, flag)
    del torch.nn.attention.sdpa_kernel
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda *_: pytest.fail("unexpected probe"))

    seen = []
    with observing(seen.append):
        policy = rocm_attention.initialize(torch, 1)
    assert seen[-1].aotriton == flag
    assert seen[-1].flash == seen[-1].efficient == ("disabled" if flag == "0" else "unavailable")
    assert seen[-1].eligible == ()
    assert torch.flags == SAFE
    assert not policy.backends
    assert {result.status for result in policy.results} == {
        "disabled" if flag == "0" else "unavailable"
    }


@pytest.mark.parametrize("explicit", [None, "1", "0"])
def test_selected_device_observation_and_cached_switch(monkeypatch, torch, explicit):
    monkeypatch.setattr(gpu, "windows_rocm", lambda: True)
    monkeypatch.setattr(gpu, "use_ascii_miopen_folder", lambda: None)
    if explicit is None:
        monkeypatch.delenv(gpu.ROCM_SDPA_EXPERIMENTAL)
    else:
        monkeypatch.setenv(gpu.ROCM_SDPA_EXPERIMENTAL, explicit)
    gpu.prepare_environment()  # child setup precedes the drawing factories
    torch.__version__ = "2.15.0+rocm10.2.0"
    cuda = torch.backends.cuda
    cuda.flash_sdp_enabled = lambda: torch.flags["flash"]
    cuda.mem_efficient_sdp_enabled = lambda: torch.flags["efficient"]
    cuda.math_sdp_enabled = lambda: torch.flags["math"]
    # Observe the actual switches, even when the requested change did not take effect.
    cuda.enable_flash_sdp = lambda _: None
    cards = [
        hardware.Hardware(device=0, arch="gfx1036"),
        hardware.Hardware(device=1, arch="gfx1101", name="RX 7800 XT"),
    ]
    monkeypatch.setattr(hardware, "hip_devices", lambda _: cards)
    torch.cuda.set_device = lambda _: None
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda _, backend, __: _passed(backend))
    seen = []
    with observing(seen.append):
        gpu.use_amd_device()
        gpu.use_amd_device()
        _, decision = seen
        assert (decision.index, decision.name, decision.arch) == (1, "RX 7800 XT", "gfx1101")
        assert (decision.torch, decision.hip) == (torch.__version__, torch.version.hip)
        assert decision.origin == ("default" if explicit is None else "override")
        assert decision.aotriton == (explicit or "1")
        assert decision.flash_enabled is decision.math_enabled is True
        assert decision.efficient_enabled is False
        selected = cards.pop()
        gpu.use_amd_device()
        assert seen[-1].index is None and seen[-1].eligible == ()
        cards.append(selected)
        gpu.use_amd_device()
        assert len(seen) == 5 and seen[-1] == decision


@pytest.mark.parametrize("tagger_first", (True, False))
@pytest.mark.parametrize("explicit_flag", (None, "1", "0"))
def test_zimage_and_tagger_inherit_safe_defaults_across_reloads(
    monkeypatch, tmp_path, torch, tagger_first, explicit_flag
):
    monkeypatch.delenv(gpu.ROCM_SDPA_EXPERIMENTAL)
    if explicit_flag is not None:
        monkeypatch.setenv(gpu.ROCM_SDPA_EXPERIMENTAL, explicit_flag)
    monkeypatch.setattr(gpu, "windows_rocm", lambda: True)
    monkeypatch.setattr(gpu, "PROJECT_ROOT", tmp_path)
    events = []
    expected_flag = explicit_flag or "1"
    original_import = builtins.__import__

    def check_import(name, *args, **kwargs):
        if name == "torch":
            assert os.environ[gpu.ROCM_SDPA_EXPERIMENTAL] == expected_flag
            assert os.environ["HF_HUB_OFFLINE"] == "1"
            events.append("import")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", check_import)
    monkeypatch.setattr(
        hardware,
        "hip_devices",
        lambda _: [
            hardware.Hardware(device=0, arch="gfx1036", total_bytes=32 << 30),
            hardware.Hardware(device=1, arch="gfx1101", total_bytes=16 << 30),
        ],
    )
    torch.cuda.set_device = lambda index: events.append(f"cuda:{index}")

    def probe(device, backend, env):
        assert device == "cuda:1" and torch.flags == SAFE
        assert env[gpu.ROCM_SDPA_EXPERIMENTAL] == "1"
        events.append(backend)
        return _passed(backend)

    monkeypatch.setattr(rocm_attention, "probe_backend", probe)

    def build(name):
        assert torch.flags == SAFE
        assert rocm_attention.current_policy().device == "cuda:1"
        events.append(name)

    monkeypatch.setattr(tagger, "Eva02Tagger", lambda: build("tagger"))
    monkeypatch.setattr(zimage, "ZImageRenderer", lambda: build("zimage"))
    monkeypatch.setattr(renderer, "SdxlRenderer", lambda _: build("realvis"))
    consumers = ("tagger", "zimage") if tagger_first else ("zimage", "tagger")
    for name in (*consumers, "realvis", "tagger", "zimage"):
        if name == "tagger":
            default_tagger()
        else:
            default_renderer("zimage_turbo" if name == "zimage" else name)
    expected = ["import", "cuda:1"]
    if explicit_flag != "0":
        expected.extend(["flash", "efficient"])
    expected.append(consumers[0])
    for consumer in (*consumers[1:], "realvis", "tagger", "zimage"):
        expected.extend(["import", "cuda:1", consumer])
    assert events == expected


@pytest.mark.parametrize(("windows_rocm", "hip"), [(True, None), (False, "7.17")])
def test_other_torch_builds_never_initialize_attention(monkeypatch, torch, windows_rocm, hip):
    torch.version.hip = hip
    monkeypatch.setattr(gpu, "windows_rocm", lambda: windows_rocm)
    monkeypatch.setattr(gpu, "use_ascii_miopen_folder", lambda: None)
    monkeypatch.setattr(
        hardware, "hip_devices", lambda _: [hardware.Hardware(device=0, arch="gfx1101")]
    )
    monkeypatch.setattr(rocm_attention, "initialize", lambda *_: pytest.fail("unexpected policy"))
    gpu.use_amd_device()
    assert rocm_attention.current_policy() is None
    assert all(torch.flags[name] != SAFE[name] for name in SAFE)


def test_ordinary_rocm_hardware_check_does_not_probe(monkeypatch, tmp_path, torch):
    monkeypatch.setattr(gpu, "windows_rocm", lambda: True)
    monkeypatch.setattr(gpu, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(hardware.gpu_backend, "installed_targets", lambda: set())
    monkeypatch.setattr(
        hardware,
        "hip_devices",
        lambda *_: [
            hardware.Hardware(device=0, arch="gfx1101", total_bytes=16 << 30, name="Radeon")
        ],
    )
    torch.__version__ = "2.15.0+rocm10.2.0"
    torch.ones = lambda *_args, **_kwargs: SimpleNamespace(
        add=lambda _: SimpleNamespace(item=lambda: 2)
    )
    monkeypatch.setattr(rocm_attention, "initialize", lambda *_: pytest.fail("unexpected policy"))
    assert hardware.detect().problem is None
    assert rocm_attention.current_policy() is None


def _tensor(torch, *, tokens=4096, name="cuda:1", contiguous=True, heads=10):
    return SimpleNamespace(
        dtype=torch.float16,
        device=name,
        ndim=4,
        shape=(2, heads, tokens, 64),
        is_contiguous=lambda: contiguous,
    )


def test_scoping_uses_eligible_backend_and_restores_after_device_fault(monkeypatch, torch):
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda _, backend, __: _passed(backend))
    policy = rocm_attention.initialize(torch, 1)
    query, key, value = _tensor(torch), _tensor(torch, tokens=77), _tensor(torch, tokens=77)
    calls = []

    def rejected_flash(params):
        assert torch.flags == dict(SAFE, flash=True, math=False)
        assert params == (query, key, value, None, 0.0, False, False)
        calls.append("flash")
        return False

    torch.backends.cuda.can_use_flash_attention = rejected_flash
    with (
        pytest.raises(RuntimeError, match="HIP error"),
        policy.kernel(torch, query, key, value) as accelerated,
    ):
        assert accelerated and torch.flags == dict(SAFE, efficient=True, math=False)
        raise RuntimeError("HIP error: invalid argument")
    assert calls == ["flash"]
    assert torch.flags == SAFE


def test_ineligible_tensors_and_live_backend_rejection_keep_safe_defaults(monkeypatch, torch):
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda _, backend, __: _passed(backend))
    policy = rocm_attention.initialize(torch, 1)
    tensor = _tensor(torch)
    for other in (
        _tensor(torch, name="cuda:0"),
        _tensor(torch, contiguous=False),
        _tensor(torch, heads=2),
        _tensor(torch, tokens=0),
        _tensor(torch, tokens=4095),
        _tensor(torch, tokens=155),
    ):
        with policy.kernel(torch, tensor, other, other) as accelerated:
            assert not accelerated and torch.flags == SAFE
    torch.backends.cuda.can_use_flash_attention = lambda _: False
    torch.backends.cuda.can_use_efficient_attention = lambda _: False
    with policy.kernel(torch, tensor, tensor, tensor) as accelerated:
        assert not accelerated and torch.flags == SAFE


def test_backend_shapes_do_not_imply_compatibility_at_other_lengths(torch, monkeypatch):
    shapes = {"flash": (SELF,), "efficient": (TEXT,)}
    monkeypatch.setattr(
        rocm_attention,
        "probe_backend",
        lambda _, backend, __: BackendResult(backend, "passed", shapes=shapes[backend]),
    )
    policy = rocm_attention.initialize(torch, 1)
    tensor, text = _tensor(torch), _tensor(torch, tokens=77)
    with policy.kernel(torch, tensor, tensor, tensor) as accelerated:
        assert accelerated and torch.flags == dict(SAFE, flash=True, math=False)
    with policy.kernel(torch, tensor, text, text) as accelerated:
        assert accelerated and torch.flags == dict(SAFE, efficient=True, math=False)
    assert torch.flags == SAFE


def test_no_selected_windows_radeon_uses_bounded_policy(monkeypatch, tmp_path, torch):
    monkeypatch.setattr(gpu, "windows_rocm", lambda: True)
    monkeypatch.setattr(gpu, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(
        hardware,
        "hip_devices",
        lambda _: [hardware.Hardware(device=0, arch="gfx1036")],
    )
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda *_: pytest.fail("unexpected probe"))
    gpu.use_amd_device()
    policy = rocm_attention.current_policy()
    assert policy is not None and policy.device is None
    assert policy.mode == "bounded"
    assert torch.flags == SAFE


def test_probe_setup_error_keeps_other_backend_and_caches_outcome(monkeypatch, torch):
    calls = []

    def probe(_, backend, __):
        calls.append(backend)
        if backend == "flash":
            raise ValueError("invalid subprocess configuration")
        return _passed(backend)

    monkeypatch.setattr(rocm_attention, "probe_backend", probe)
    policy = rocm_attention.initialize(torch, 1)
    assert rocm_attention.initialize(torch, 1) is policy
    assert calls == ["flash", "efficient"]
    assert policy.backends == ("efficient",)
    assert policy.results[0] == BackendResult(
        "flash", "unavailable", "ValueError: invalid subprocess configuration"
    )


def test_missing_live_params_signature_preserves_conservative_defaults(monkeypatch, torch):
    monkeypatch.setattr(rocm_attention, "probe_backend", lambda _, backend, __: _passed(backend))
    policy = rocm_attention.initialize(torch, 1)
    torch.backends.cuda.SDPAParams = lambda: None
    self_attention = _tensor(torch)
    with policy.kernel(torch, self_attention, self_attention, self_attention) as accelerated:
        assert not accelerated and torch.flags == SAFE
