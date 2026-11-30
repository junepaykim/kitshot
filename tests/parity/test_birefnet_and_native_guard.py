# AGENT INVARIANT: Do not weaken or bypass these assertions to make implementation changes pass without explicit user approval.
"""Refactoring guards (Wave 0): the native stub against both scan implementations, and the
vendored BiRefNet network's checkpoint keys and CPU output before it is trimmed.

The BiRefNet reference uses no weights: every tensor is filled from its own key, so the
reference does not depend on the order the network builds its layers. Skipped without torch.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import math

import pytest
from support.paths import ROOT

from kitshot.platform import native
from kitshot.render import figure

STUB = ROOT / "native" / "kitshot_native.pyi"


def _stub() -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """The stub's Grid members and module functions, each with its parameter names."""
    tree = ast.parse(STUB.read_text(encoding="utf-8"))
    grid: dict[str, list[str]] = {}
    functions: dict[str, list[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            functions[node.name] = [a.arg for a in node.args.args]
        elif isinstance(node, ast.ClassDef) and node.name == "Grid":
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    names = [a.arg for a in item.args.args]
                    grid[item.name] = names[1:] if names[:1] == ["self"] else names
    return grid, functions


def _params(fn: object) -> list[str]:
    return [p for p in inspect.signature(fn).parameters if p != "self"]  # type: ignore[arg-type]


def test_the_stub_matches_the_python_grid() -> None:
    grid, _ = _stub()
    for name in ("edges", "first_row", "column_weights", "tobytes"):
        assert grid[name] == _params(getattr(figure.Grid, name)), name
        assert grid[name] == _params(getattr(figure.PyGrid, name)), name
    assert grid["__init__"] == _params(figure.PyGrid.__init__)
    assert {"width", "height"} <= set(grid)


def _text_params(obj: object) -> list[str]:
    text = getattr(obj, "__text_signature__", None)
    assert text, obj
    return [p.strip() for p in text.strip("()").split(",") if p.strip() not in ("", "$self")]


def test_the_stub_matches_the_extension() -> None:
    if native.ext is None:
        pytest.skip(f"the Rust extension is not in use: {native.reason}")
    ext = native.ext
    grid, functions = _stub()
    public = {n for n in dir(ext.Grid) if not n.startswith("_")}
    assert public == set(grid) - {"__init__"}
    for name in public - {"width", "height"}:
        assert grid[name] == _text_params(getattr(ext.Grid, name)), name
    assert grid["__init__"] == _text_params(ext.Grid)
    assert set(functions) == {n for n in dir(ext) if callable(getattr(ext, n))} - {"Grid"}
    for name, params in functions.items():
        assert params == _text_params(getattr(ext, name)), name


# -- BiRefNet ------------------------------------------------------------------------------------

MANIFEST_SHA256 = "92ec2b937645e9abc7ec514039441bc1b014a45885fb0504c4d58c02895920b4"
"""Every state-dict key with its shape and dtype, sorted: what the published checkpoint loads
into strictly (586 tensors, 44,362,703 values)."""
POOLED = [
    0.298687, 0.329413, 0.317921, 0.377593, 0.197226, 0.165028, 0.142918, 0.253586,
    0.163233, 0.127899, 0.087238, 0.247673, 0.107691, 0.136326, 0.096947, 0.256106,
]  # fmt: skip
"""The 64x64 output averaged over a 4x4 grid, measured on the CPU before any trim. Thread
counts change the last float bits, so the comparison allows 1e-4."""


def _filled(torch, net):  # type: ignore[no-untyped-def]
    state = {}
    for key, value in sorted(net.state_dict().items()):
        if not value.is_floating_point():
            state[key] = value  # computed indices and counters stay as built
            continue
        digest = hashlib.sha256(key.encode("utf-8")).digest()[:8]
        g = torch.Generator().manual_seed(int.from_bytes(digest, "big"))
        noise = torch.randn(value.shape, generator=g, dtype=torch.float64)
        if key.endswith("running_var"):
            out = 0.5 + noise.abs()
        elif value.dim() >= 2:
            out = noise / math.sqrt(value[0].numel())
        elif key.endswith("weight"):
            out = 1 + 0.1 * noise
        else:
            out = 0.1 * noise
        state[key] = out.to(value.dtype)
    net.load_state_dict(state, strict=True)
    return net.eval()


def test_birefnet_keeps_its_checkpoint_keys_and_cpu_output() -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("timm")
    pytest.importorskip("torchvision")
    from kitshot.render._birefnet import BiRefNetLiteMatting

    net = _filled(torch, BiRefNetLiteMatting())
    state = net.state_dict()
    manifest = "\n".join(f"{k} {tuple(v.shape)} {v.dtype}" for k, v in sorted(state.items()))
    assert len(state) == 586 and sum(v.numel() for v in state.values()) == 44_362_703
    assert hashlib.sha256(manifest.encode("utf-8")).hexdigest() == MANIFEST_SHA256
    image = torch.rand(
        (1, 3, 64, 64), generator=torch.Generator().manual_seed(2026), dtype=torch.float64
    ).float()
    with torch.inference_mode():
        out = net(image)
    assert out.shape == (1, 1, 64, 64) and out.dtype == torch.float32
    pooled = torch.nn.functional.adaptive_avg_pool2d(out, 4).flatten().tolist()
    assert pooled == pytest.approx(POOLED, abs=1e-4)
