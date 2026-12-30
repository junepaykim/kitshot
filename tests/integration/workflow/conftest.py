"""Development CLIs use POSIX locking and WSL Git, outside the app package."""

import sys

from support.paths import ROOT

if sys.platform == "win32":
    collect_ignore_glob = ["test_*.py"]
else:
    sys.path.insert(0, str(ROOT))
