"""Run the real companion with publication held between staging PNGs and committing mappings."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

from kitshot.cli import main
from kitshot.pipeline import publish
from kitshot.pipeline.draw_files import finalize_master, save_candidate, save_master
from kitshot.runtime import companion, cpu_budget

if __name__ == "__main__":
    gate = Path(sys.argv[1])

    if (gate / "fake-cutouts").exists():
        from PIL import Image

        def alpha(image):
            result = Image.new("L", image.size)
            result.putpixel((0, 0), 255)
            return result

        cpu_budget._cpu_factory = lambda: lambda _: alpha
        companion.MaskProcessor.ready = lambda self: True

    stage_pictures = publish.stage_pictures

    def gated_stage(*args, **kwargs):
        staged = stage_pictures(*args, **kwargs)
        if staged and not (gate / "release").exists():
            (gate / "published").touch()
            while not (gate / "release").exists():
                time.sleep(0.02)
        return staged

    def crash_after_commit(*args, **kwargs):
        outcome = finalize_master(*args, **kwargs)
        if (gate / "crash-after-commit").exists():
            (gate / "crash-after-commit").unlink()
            os._exit(3)
        return outcome

    def fail_while_next_portrait_draws(*args, **kwargs):
        while (gate / "fail-master").exists():
            if (gate / "second-draw").exists():
                raise OSError("master disk full")
            time.sleep(0.02)
        return save_master(*args, **kwargs)

    if (gate / "stall-encoder-once").exists():
        (gate / "stall-encoder-once").unlink()

        def stuck_candidate(*args, **kwargs):
            (gate / "encoding").touch()
            while not (gate / "release").exists():
                time.sleep(0.02)
            return save_candidate(*args, **kwargs)

        companion.draw_files.save_candidate = stuck_candidate

    companion.draw_files.save_master = fail_while_next_portrait_draws
    companion.draw_files.finalize_master = crash_after_commit
    publish.stage_pictures = gated_stage
    raise SystemExit(main(sys.argv[2:]))
