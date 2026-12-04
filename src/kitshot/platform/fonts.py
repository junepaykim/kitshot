"""The font for text drawn into pictures: the name on a 건조폼 card (FEAT-006).

Bahnschrift, a condensed face that ships with Windows 10 and later, from Windows' fonts folder
(also from WSL, under /mnt/c). Elsewhere DejaVu Sans Condensed Bold where the system has it,
else None: the caller then uses Pillow's own font. Nothing is downloaded or bundled.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

BAHNSCHRIFT = "bahnschrift.ttf"
_DEJAVU = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf"),
    Path("/usr/share/fonts/dejavu/DejaVuSansCondensed-Bold.ttf"),
)


def _windows_fonts() -> Path:
    if sys.platform == "win32":
        return Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    return Path("/mnt/c/Windows/Fonts")


@lru_cache(maxsize=1)
def card_font() -> Path | None:
    """The first font file present, looked up once per process."""
    for path in (_windows_fonts() / BAHNSCHRIFT, *_DEJAVU):
        if path.is_file():
            return path
    return None
