"""Local Hugging Face cache fixtures and fresh-process checks for offline startup."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING

from kitshot.platform.procs import run_quiet
from support.paths import ROOT, TESTS

if TYPE_CHECKING:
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
