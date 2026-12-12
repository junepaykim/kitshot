"""Windows ROCm SDPA capabilities and scoped SDXL dispatch."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from threading import Lock
from typing import Any

from kitshot.render.gpu import ROCM_SDPA_EXPERIMENTAL
from kitshot.render.rocm_diagnostics import RocmSnapshot, observe
from kitshot.render.rocm_probe import (
    BACKENDS,
    HEAD_DIM,
    AttentionShape,
    BackendResult,
    backend_kernel,
    can_use_backend,
    probe_backend,
)

_lock = Lock()
_policies: dict[str | None, tuple[RocmAttentionPolicy, RocmSnapshot]] = {}
_current: RocmAttentionPolicy | None = None


@dataclass(frozen=True, slots=True)
class RocmAttentionPolicy:
    device: str | None
    results: tuple[BackendResult, ...]

    @property
    def backends(self) -> tuple[str, ...]:
        return tuple(
            result.backend for result in self.results if result.status == "passed" and result.shapes
        )

    @property
    def mode(self) -> str:
        return "scoped-sdpa" if self.backends else "bounded"

    @contextmanager
    def kernel(self, torch: Any, query: Any, key: Any, value: Any) -> Iterator[bool]:
        """Scope a validated fused backend to compatible, unmasked SDXL inference tensors.

        The caller uses bounded attention when this yields False. Launch errors propagate so
        genuine drawing faults still follow the worker's GPU fault path.
        """
        if self._eligible(torch, query, key, value):
            shape = AttentionShape(query.shape[0], query.shape[1], query.shape[2], key.shape[2])
            backends = [
                result.backend
                for result in self.results
                if result.status == "passed" and shape in result.shapes
            ]
            if backends:
                with _lock:
                    for backend in backends:
                        with ExitStack() as restore:
                            try:
                                restore.enter_context(backend_kernel(torch, backend))
                                supported = can_use_backend(torch, backend, query, key, value)
                            except (AttributeError, TypeError):
                                continue
                            if supported:
                                yield True
                                return
        yield False

    def _eligible(self, torch: Any, query: Any, key: Any, value: Any) -> bool:
        return (
            self.device is not None
            and all(
                tensor.ndim == 4
                and str(tensor.device) == self.device
                and tensor.dtype == torch.float16
                and tensor.shape[3] == HEAD_DIM
                and tensor.is_contiguous()
                for tensor in (query, key, value)
            )
            and query.shape[:2] == key.shape[:2]
            and key.shape == value.shape
        )


def current_policy() -> RocmAttentionPolicy | None:
    """The Windows ROCm policy in this drawing process, if initialized."""
    return _current


def initialize(
    torch: Any,
    device_index: int | None,
    *,
    name: str | None = None,
    arch: str | None = None,
    origin: str = "",
) -> RocmAttentionPolicy:
    """Set conservative defaults and probe once per selected device in this process."""
    global _current
    device = f"cuda:{device_index}" if device_index is not None else None
    with _lock:
        if device not in _policies:
            pending = RocmSnapshot(
                index=device_index,
                name=name or "",
                arch=arch or "",
                torch=str(getattr(torch, "__version__", "")),
                hip=getattr(torch.version, "hip", "") or "",
                aotriton=os.environ.get(ROCM_SDPA_EXPERIMENTAL, ""),
                origin=origin,
                flash="pending",
                efficient="pending",
            )
            observe(pending)
            _policies[device] = _initialize(torch, device, pending)
        _current, snapshot = _policies[device]
        observe(snapshot)
        return _current


def _enabled(cuda: Any, backend: str) -> bool | None:
    """Read the process default, outside any per-call SDPA kernel scope."""
    try:
        return getattr(cuda, f"{backend}_sdp_enabled")()
    except Exception:  # noqa: BLE001 - a missing or broken diagnostic must not prevent drawing
        return None


def _initialize(
    torch: Any, device: str | None, pending: RocmSnapshot
) -> tuple[RocmAttentionPolicy, RocmSnapshot]:
    # Only the scoped SDXL call may enable a probed backend. Z-Image, VAE, text encoders
    # and the tagger also run in this process and must inherit the conservative defaults.
    cuda = getattr(getattr(torch, "backends", None), "cuda", None)
    supports_policy = True
    for name, enabled in (
        ("flash", False),
        ("mem_efficient", False),
        ("cudnn", False),
        ("math", True),
    ):
        switch = getattr(cuda, f"enable_{name}_sdp", None)
        if switch is None:
            supports_policy = supports_policy and name == "cudnn"
        else:
            switch(enabled)
    environment = dict(os.environ)
    if environment.get(ROCM_SDPA_EXPERIMENTAL) != "1":
        results = tuple(
            BackendResult(backend, "disabled", "experimental SDPA opt-out") for backend in BACKENDS
        )
    elif device is None:
        results = tuple(
            BackendResult(backend, "unavailable", "no supported Radeon selected")
            for backend in BACKENDS
        )
    else:
        results = tuple(
            _probe(device, backend, environment)
            if supports_policy and _has_dispatch_api(torch, cuda, backend)
            else BackendResult(backend, "unavailable", "missing SDPA policy API")
            for backend in BACKENDS
        )
    policy = RocmAttentionPolicy(device, results)
    flash, efficient = results
    return policy, replace(
        pending,
        flash=flash.status,
        flash_reason=flash.reason,
        efficient=efficient.status,
        efficient_reason=efficient.reason,
        eligible=policy.backends,
        flash_enabled=_enabled(cuda, "flash"),
        efficient_enabled=_enabled(cuda, "mem_efficient"),
        math_enabled=_enabled(cuda, "math"),
    )


def _has_dispatch_api(torch: Any, cuda: Any, backend: str) -> bool:
    attention = getattr(getattr(torch, "nn", None), "attention", None)
    return (
        callable(getattr(attention, "sdpa_kernel", None))
        and hasattr(getattr(attention, "SDPBackend", None), BACKENDS[backend])
        and callable(getattr(cuda, "SDPAParams", None))
        and callable(getattr(cuda, f"can_use_{backend}_attention", None))
    )


def _probe(device: str, backend: str, environment: dict[str, str]) -> BackendResult:
    try:
        return probe_backend(device, backend, environment)
    except Exception as exc:  # noqa: BLE001 - a probe setup/IPC error must keep drawing available
        return BackendResult(backend, "unavailable", f"{type(exc).__name__}: {exc}")
