#!/usr/bin/env python3
"""Run the opt-in offline Chromium cases against Kitshot's served web app."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]

from support.web_browser import main

if __name__ == "__main__":
    raise SystemExit(main())
