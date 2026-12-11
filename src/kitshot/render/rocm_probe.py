"""Disposable, model-free Windows ROCm SDPA trials (one process per backend)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass
from math import exp
from tempfile import TemporaryFile
from threading import Lock
from time import monotonic
from typing import Any, NamedTuple

from kitshot.core.settings_values import DETAIL_SIZES, RENDER_SIZES
from kitshot.platform import procs
from kitshot.platform.windows_jobs import kill_on_close_job

BACKENDS = {"flash": "FLASH_ATTENTION", "efficient": "EFFICIENT_ATTENTION"}
TRIAL_TIMEOUT = 15.0
REAP_TIMEOUT = 2.0
HANDSHAKE = b"1"
SHAPE_BUDGET = 8.0  # GPU work after torch import, within the process timeout above
_MAX_REPLY = 8192
HEAD_DIM = 64
_DISPATCH_REFUSALS = (
    "No available kernel. Aborting execution.",
    (
        "No viable backend for scaled_dot_product_attention was found. "
        "This is likely due to turning off both the math kernel and the fused kernels."
    ),
)


class AttentionShape(NamedTuple):
    batch: int
    heads: int
    query_tokens: int
    key_tokens: int


def _candidate_shapes() -> tuple[AttentionShape, ...]:
    sizes = set(RENDER_SIZES.values())
    for detail_sizes in DETAIL_SIZES.values():
        if detail_sizes is not None:
            sizes.update(detail_sizes.values())
    spatial = {
        (heads, (width // scale) * (height // scale))
        for width, height in sizes
        for heads, scale in ((10, 16), (20, 32))
    }
    # Prioritize the reported benchmark, then all spatial attention, then cross-attention.
    benchmark = AttentionShape(2, 10, 4096, 4096)
    self_attention = [
        AttentionShape(batch, heads, tokens, tokens)
        for heads, tokens in sorted(spatial)
        for batch in (1, 2)
    ]
    self_attention.sort(key=lambda shape: shape != benchmark)
    # SDXL text contexts use 77-token CLIP chunks. Plus-face IP-Adapter uses 16 image tokens.
    cross_attention = [
        AttentionShape(batch, heads, tokens, keys)
        for keys in (77, 16, 154, 231, 308)
        for heads, tokens in sorted(spatial)
        for batch in (1, 2)
    ]
    return *self_attention, *cross_attention


CANDIDATE_SHAPES = _candidate_shapes()
_CANDIDATE_SET = frozenset(CANDIDATE_SHAPES)


@dataclass(frozen=True, slots=True)
class BackendResult:
    backend: str
    status: str
    reason: str = ""
    shapes: tuple[AttentionShape, ...] = ()


class ProbeSession:
    """One worker's active trial, reaped before a Pause, Skip or Quit may exit the worker."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._child: subprocess.Popen[bytes] | None = None
        self._cancelled = False

    @contextmanager
    def activate(self) -> Iterator[None]:
        token = _session.set(self)
        try:
            yield
        finally:
            self.cancel()
            _session.reset(token)

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True
            if self._child is not None:
                _reap(self._child)

    def run(
        self, device: str, backend: str, environment: Mapping[str, str], *, timeout: float
    ) -> BackendResult:
        executable = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # Start the venv's real interpreter directly. Its redirector can otherwise
            # spawn a second process before we assign the Popen PID to our job.
            environment = {**environment, "__PYVENV_LAUNCHER__": executable}
            executable = sys._base_executable
        command = [executable, "-m", "kitshot.render.rocm_probe", device, backend]
        try:
            # A regular file avoids Windows pipe-reader threads waiting on a crashed helper.
            with TemporaryFile() as output, ExitStack() as lifetime:
                with self._lock:
                    if self._cancelled:
                        return BackendResult(backend, "cancelled")
                    child = self._child = procs.popen_quiet(
                        command,
                        env=environment,
                        stdin=subprocess.PIPE,
                        stdout=output,
                        stderr=subprocess.DEVNULL,
                    )
                    lifetime.callback(self._finish, child)
                    if os.name == "nt":
                        lifetime.enter_context(kill_on_close_job(child.pid))
                    # Only start HIP after the job owns the process. If we die before
                    # assigning the job, EOF releases the child without starting HIP.
                    assert child.stdin is not None
                    with child.stdin as stdin:
                        stdin.write(HANDSHAKE)
                code = child.wait(timeout=timeout)
                with self._lock:
                    if self._cancelled:
                        return BackendResult(backend, "cancelled")
                if code != 0:
                    return BackendResult(backend, "crashed", procs.describe_exit(code))
                output.seek(0)
                return _decode_reply(output.read(_MAX_REPLY + 1), backend)
        except subprocess.TimeoutExpired:
            return BackendResult(backend, "timeout", f"exceeded {timeout:g} seconds")
        except OSError as exc:
            return BackendResult(backend, "unavailable", str(exc))

    def _finish(self, child: subprocess.Popen[bytes]) -> None:
        with self._lock:
            try:
                if child.stdin is not None:
                    child.stdin.close()
            finally:
                self._child = None
                _reap(child)


_session: ContextVar[ProbeSession | None] = ContextVar("rocm_probe_session", default=None)


def probe_backend(
    device: str, backend: str, environment: Mapping[str, str], *, timeout: float = TRIAL_TIMEOUT
) -> BackendResult:
    session = _session.get()
    if session is None:
        session = ProbeSession()
    return session.run(device, backend, environment, timeout=timeout)


def _reap(child: subprocess.Popen[bytes]) -> None:
    if child.poll() is not None:
        return
    with suppress(ProcessLookupError):
        child.kill()
    # On Windows the job also terminates the helper if process shutdown outlasts this
    # wait. In particular it also applies when a supervisor kills the worker directly.
    with suppress(subprocess.TimeoutExpired):
        child.wait(timeout=REAP_TIMEOUT)


def _decode_reply(data: bytes, backend: str) -> BackendResult:
    malformed = BackendResult(backend, "malformed", "invalid probe reply")
    if len(data) > _MAX_REPLY:
        return malformed
    try:
        reply = json.loads(data)
    except (UnicodeError, ValueError, RecursionError):
        return malformed
    if (
        not isinstance(reply, dict)
        or reply.get("backend") != backend
        or reply.get("status") not in ("passed", "failed", "unavailable")
        or not isinstance(reply.get("reason"), str)
    ):
        return malformed
    raw_shapes = reply.get("shapes")
    if not isinstance(raw_shapes, list) or len(raw_shapes) > len(CANDIDATE_SHAPES):
        return malformed
    if bool(raw_shapes) != (reply["status"] == "passed"):
        return malformed
    shapes = []
    for dimensions in raw_shapes:
        if (
            not isinstance(dimensions, list)
            or len(dimensions) != 4
            or any(type(size) is not int for size in dimensions)
        ):
            return malformed
        shapes.append(AttentionShape(*dimensions))
    if len(set(shapes)) != len(shapes) or not _CANDIDATE_SET.issuperset(shapes):
        return malformed
    return BackendResult(backend, reply["status"], reply["reason"], tuple(shapes))


def backend_kernel(torch: Any, backend: str) -> Any:
    attention = torch.nn.attention
    return attention.sdpa_kernel(getattr(attention.SDPBackend, BACKENDS[backend]))


def can_use_backend(torch: Any, backend: str, query: Any, key: Any, value: Any) -> bool:
    cuda = torch.backends.cuda
    params = cuda.SDPAParams(query, key, value, None, 0.0, False, False)
    return bool(getattr(cuda, f"can_use_{backend}_attention")(params))


def is_dispatch_refusal(exc: RuntimeError) -> bool:
    """Recognize dispatcher errors raised before launching an SDPA kernel."""
    return str(exc) in _DISPATCH_REFUSALS


def _trial(torch: Any, device: str, backend: str) -> BackendResult:
    if not getattr(torch.version, "hip", None):
        return BackendResult(backend, "unavailable", "PyTorch does not use HIP")
    deadline = monotonic() + SHAPE_BUDGET
    torch.cuda.set_device(device)
    passed = []
    try:
        with torch.inference_mode(), backend_kernel(torch, backend):
            # Each input varies by token and V also varies across channels. Their
            # piecewise values make the expected softmax output inexpensive to check.
            channels = torch.arange(HEAD_DIM, dtype=torch.float16, device=device) / HEAD_DIM
            for shape in CANDIDATE_SHAPES:
                if monotonic() >= deadline:
                    break
                result = _test_shape(torch, device, backend, shape, channels)
                if result is False:
                    return BackendResult(backend, "failed", f"unexpected SDPA output for {shape}")
                if result is True:
                    passed.append(shape)
    except (AttributeError, TypeError) as exc:
        return BackendResult(backend, "unavailable", str(exc))
    if not passed:
        return BackendResult(backend, "unavailable", "no validated SDXL shapes")
    reason = f"{len(passed)}/{len(CANDIDATE_SHAPES)} SDXL shapes"
    return BackendResult(backend, "passed", reason, tuple(passed))


def _test_shape(
    torch: Any, device: str, backend: str, shape: AttentionShape, channels: Any
) -> bool | None:
    """True for a validated shape, None for a pre-launch compatibility rejection."""
    batch, heads, query_tokens, key_tokens = shape
    query = torch.full(
        (batch, heads, query_tokens, HEAD_DIM), 0.5, dtype=torch.float16, device=device
    )
    query[..., query_tokens // 2 :, :].neg_()
    key = torch.zeros((batch, heads, key_tokens, HEAD_DIM), dtype=torch.float16, device=device)
    selected = key_tokens // 2
    key[..., :selected, :].fill_(0.25)
    value = channels.expand_as(key).contiguous()
    value[..., :selected, :].add_(0.25)
    if not can_use_backend(torch, backend, query, key, value):
        return None
    try:
        output = torch.nn.functional.scaled_dot_product_attention(query, key, value)
    except RuntimeError as exc:
        if is_dispatch_refusal(exc):
            return None
        raise
    torch.cuda.synchronize(device)  # a launch may fault only here
    # The first block of keys has scaled scores +1 or -1, depending on the query.
    # Other keys have score zero. Check the first and last rows against that softmax.
    remaining = key_tokens - selected
    if not torch.isfinite(output).all().item():
        return False
    for row, score in ((0, 1.0), (-1, -1.0)):
        weight = selected * exp(score)
        expected = channels + (0.25 * weight / (weight + remaining))
        if not torch.allclose(output[..., row, :], expected, atol=0.002, rtol=0):
            return False
    return True


def main() -> int:
    device, backend = sys.argv[1:]
    if sys.stdin.buffer.read(1) != HANDSHAKE:
        return 1
    try:
        import torch

        result = _trial(torch, device, backend)
    except Exception as exc:  # noqa: BLE001 - the probe is disposable even after a HIP fault
        reason = f"{type(exc).__name__}: {exc}".splitlines()[0][:300]
        result = BackendResult(backend, "failed", reason)
    print(json.dumps(asdict(result)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
