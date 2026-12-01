"""`kitshot worker` with a fake GPU, for the Phase 7 exit test: `kitshot serve` starts this
in place of the real worker process (cli.Gpu.program).

    python gpu_child.py MARKER [--slow | --slow-once | --fm-running] [--config X] worker

The renderer raises a fatal CUDA error on the first picture of its third job, and freeing
it fails too, as on 2026-11-13. That happens once: MARKER records it, so the next process
draws normally.

With `--slow` the renderer writes the seed to MARKER and takes a minute over each picture.
`--slow-once` only delays the first picture, so a restarted worker can finish it.
`--fm-running` reports FM27 open throughout the test.
`--fault-second-candidate` raises a fatal error on the second render of the first process.
`--repeat-fault` also faults on the second render in each replacement process.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fakes import FakeRenderer, FakeTagger

from kitshot.cli import Gpu, main
from kitshot.core.prompt import Prompt

FAULT = "CUDA error: an illegal memory access was encountered"


class FaultOnThirdJob(FakeRenderer):
    def __init__(self, marker: Path) -> None:
        super().__init__()
        self.marker = marker
        self.jobs: list[str] = []
        self.faulted = False

    def render(self, prompt: Prompt, seed: int, reference: Any = None, **kw: Any):  # type: ignore[no-untyped-def]
        if prompt.positive not in self.jobs:
            self.jobs.append(prompt.positive)
        if len(self.jobs) == 3 and not self.marker.exists():
            self.marker.write_text("faulted", encoding="utf-8")
            self.faulted = True
            raise RuntimeError(FAULT)
        return super().render(prompt, seed, reference, **kw)

    def close(self) -> None:
        if self.faulted:
            raise RuntimeError(FAULT)


class Slow(FakeRenderer):
    def __init__(self, marker: Path, *, once: bool) -> None:
        super().__init__()
        self.marker = marker
        self.once = once

    def render(self, prompt: Prompt, seed: int, reference: Any = None, **kw: Any):  # type: ignore[no-untyped-def]
        if not self.once or not self.marker.exists():
            self.marker.write_text(str(seed), encoding="utf-8")
            time.sleep(60)
        return super().render(prompt, seed, reference, **kw)


class SlowSecond(FakeRenderer):
    """Hold the second distinct portrait so the first can be finalized and published."""

    def __init__(self, marker: Path) -> None:
        super().__init__()
        self.marker = marker
        self.first: str | None = None

    def render(self, prompt: Prompt, seed: int, reference: Any = None, **kw: Any):
        if self.first is None:
            self.first = prompt.positive
        if prompt.positive != self.first:
            self.marker.touch()
            time.sleep(60)
        return super().render(prompt, seed, reference, **kw)


if __name__ == "__main__":
    marker = Path(sys.argv[1])
    args = sys.argv[2:]
    if "--hold-handoff" in args:
        from kitshot.runtime.companion_process import RemoteFiles
        from kitshot.runtime.worker_process import ChildLink

        args.remove("--hold-handoff")
        master = RemoteFiles.master
        skip_result = ChildLink.skip_result

        def hold_after_ack(self, record, image):
            master(self, record, image)
            marker.touch()
            time.sleep(60)

        def reply_or_crash(self, request, job, revision, applied):
            if marker.with_suffix(".crash").exists():
                os._exit(3)
            skip_result(self, request, job, revision, applied)

        RemoteFiles.master = hold_after_ack
        ChildLink.skip_result = reply_or_crash
    fm_running = "--fm-running" in args
    if fm_running:
        args.remove("--fm-running")
    second = "--slow-second" in args
    if second:
        args.remove("--slow-second")
    candidate_fault = "--fault-second-candidate" in args
    if candidate_fault:
        args.remove("--fault-second-candidate")
    repeat_fault = "--repeat-fault" in args
    if repeat_fault:
        args.remove("--repeat-fault")
    slow = args[0] if args and args[0] in {"--slow", "--slow-once"} else None
    if slow:
        args = args[1:]

    def renderer(_model: str) -> FakeRenderer:
        if candidate_fault:
            if marker.exists() and not repeat_fault:
                return FakeRenderer()
            marker.touch()
            return FakeRenderer(fail_on_call=2, exc=RuntimeError(FAULT))
        if second:
            return SlowSecond(marker)
        if slow:
            return Slow(marker, once=slow == "--slow-once")
        return FaultOnThirdJob(marker)

    gpu = Gpu(
        renderer=renderer,
        tagger=FakeTagger,
        fm_check=lambda: fm_running,
    )
    raise SystemExit(main(args, gpu=gpu))
