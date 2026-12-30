"""Local Hugging Face cache fixtures and fresh-process checks for offline startup."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

from kitshot.platform.procs import run_quiet
from support.paths import ROOT, TESTS

if TYPE_CHECKING:
    import pytest

    from kitshot.setup.model_catalog import ModelFile

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def make_snapshot(cache: Path, repo_id: str) -> Path:
    """Create the repository's main reference and the snapshot directory it names."""
    repo = cache / ("models--" + repo_id.replace("/", "--"))
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text(COMMIT, encoding="utf-8")
    snapshot = repo / "snapshots" / COMMIT
    snapshot.mkdir(parents=True, exist_ok=True)
    return snapshot


def put(cache: Path, f: ModelFile, data: bytes | None = None) -> None:
    """Write one catalog file into the temporary cache's main snapshot."""
    target = make_snapshot(cache, f.repo) / f.filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data if data is not None else b"x")


def synthetic_compact_pins(
    monkeypatch: pytest.MonkeyPatch,
    *,
    repo_prefix: str,
    repo_label: str,
    layers: Callable[[int], dict[str, dict[str, object]]],
    tensors: dict[str, dict[str, object]],
) -> dict[ModelFile, bytes]:
    """Install synthetic catalog pins with caller-selected layer and tensor metadata."""
    from kitshot.setup import model_catalog, models

    payloads: dict[models.ModelFile, bytes] = {}

    def pin(repo: str, filename: str, data: bytes) -> models.ModelFile:
        f = models.ModelFile(repo, filename, len(data), "a" * 40, hashlib.sha256(data).hexdigest())
        payloads[f] = data
        return f

    for model, components in model_catalog.COMPACT_COMPONENTS.items():
        repo = f"{repo_prefix}/{model}"

        for component in components:
            codec, dtype, source_dtype, count = {
                "transformer": ("nf4", "torch.bfloat16", "torch.float32", 238),
                "text_encoder": ("int8", "torch.bfloat16", "torch.bfloat16", 252),
                "unet": ("int8", "torch.float16", "torch.float16", 700),
            }[component]
            weight = pin(repo, f"{component}/weights.safetensors", b"synthetic weights")
            pin(repo, f"{component}/config.json", b"{}")
            parameters = (
                {"group_size": 64, "packing": "low-nibble-first", "codebook": list(range(16))}
                if codec == "nf4"
                else {"axis": 0, "maximum": 127, "minimum_scale": 1e-8}
            )
            pin(
                repo,
                f"{component}/manifest.json",
                json.dumps(
                    {
                        "format_version": 1,
                        "source_repo": models.files_for(model)[0].repo,
                        "source_revision": model_catalog.COMPACT_SOURCE_REVISIONS[model],
                        "component": component,
                        "codec": codec,
                        "dtype": dtype,
                        "source_dtype": source_dtype,
                        "layer_count": count,
                        "layers": layers(count),
                        "tensors": tensors,
                        "parameters": parameters,
                        "file": {
                            "name": "weights.safetensors",
                            "bytes": weight.size,
                            "sha256": weight.sha256,
                        },
                    }
                ).encode(),
            )
        monkeypatch.setitem(
            model_catalog.COMPACT_PINS, model, tuple(f for f in payloads if f.repo == repo)
        )
        monkeypatch.setitem(models.REPOS, repo, repo_label)
    return payloads


def run_with_fresh_hub(
    cache_dir: Path, script: str, *args: str, timeout: float = 30, allow_blocked: bool = False
) -> None:
    """Run a socket-guarded import-order check with a temporary cache and unset offline flags."""
    env = os.environ.copy()
    for name in (
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "DISABLE_TELEMETRY",
        "DO_NOT_TRACK",
    ):
        env.pop(name, None)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env.update(
        HF_HOME=str(cache_dir / "hf-home"),
        HF_HUB_CACHE=str(cache_dir),
        PYTHONPATH=os.pathsep.join(map(str, (ROOT / "src", TESTS))),
    )
    guarded_script = dedent(
        f"""
        import atexit
        import os
        import socket
        import sys

        _net_attempts = []
        _allow_blocked = {allow_blocked!r}

        def block_connection(*args, **kwargs):
            _net_attempts.append((args, kwargs))
            raise AssertionError("unexpected network access")

        socket.socket.connect = block_connection
        socket.socket.connect_ex = block_connection
        socket.create_connection = block_connection

        @atexit.register
        def check_teardown():
            if not _allow_blocked and _net_attempts:
                print("unexpected network access", file=sys.stderr, flush=True)
                os._exit(1)

        try:
            exec({dedent(script)!r})
        finally:
            if not _allow_blocked:
                assert not _net_attempts, "unexpected network access"
        """
    )
    result = run_quiet(
        [sys.executable, "-c", guarded_script, *args],
        cwd=cache_dir,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert result.returncode == 0, result.stdout + result.stderr
