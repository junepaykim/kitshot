"""The experimental AMD Radeon setup on Windows (FEAT-004): which torch Start.bat installs.

`data/gpu-backend.txt` names one `amd-<gfx>` uv group (pyproject.toml); without it Start.bat
installs the default NVIDIA (CUDA) torch. Start.bat runs this file before the venv exists,
through `uv run --no-project ... python -I`, so it uses only the standard library:

- `--data <dir> group` prints `nvidia` or the stored group, nothing else on stdout: cmd.exe
  puts it on the `uv sync` line. A file it cannot read exits 1 with the fix on stderr.
- `--data <dir> choose amd` asks which card series (Start.bat --amd); `choose nvidia` forgets
  the choice (Start.bat --nvidia).

The app imports it too: `TARGETS` is the one list of supported cards, and `installed_targets`
says which card's kernels the venv holds.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable, Sequence
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TextIO

TARGETS = {
    "gfx1201": ("amd-gfx1201", "Radeon RX 9070 series"),
    "gfx1200": ("amd-gfx1200", "Radeon RX 9060 series"),
    "gfx1100": ("amd-gfx1100", "Radeon RX 7900 series"),
    "gfx1101": ("amd-gfx1101", "Radeon RX 7800 / 7700 series"),
    "gfx1102": ("amd-gfx1102", "Radeon RX 7600 series"),
}
COMPATIBILITY_URL = (
    "https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/"
    "compatibilityrad/windows/windows_compatibility.html"
)
EXPERIMENTAL = "Experimental — unverified on Radeon hardware"


def installed_targets(version: Callable[[str], str] = metadata.version) -> set[str]:
    targets = set()
    for arch in TARGETS:
        try:
            version(f"amd-torch-device-{arch}")
        except metadata.PackageNotFoundError:
            continue
        targets.add(arch)
    return targets


def read_group(path: Path) -> str:
    try:
        value = path.read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return "nvidia"
    for group, _ in TARGETS.values():
        if value == group:
            return group
    raise ValueError("Unknown GPU setup in gpu-backend.txt.")


def choose_amd(path: Path, platform: str, stdin: TextIO, out: TextIO, err: TextIO) -> int:
    if platform != "win32" or not stdin.isatty():
        print("Run Start.bat --amd in an interactive Windows console.", file=err)
        return 1
    try:
        current = read_group(path)
    except (ValueError, OSError):
        current = None  # A fresh choice can repair an invalid selection.
    print(EXPERIMENTAL, file=out)
    print(
        "AMD's ROCm PyTorch needs a supported Radeon and a current AMD Adrenalin driver.", file=out
    )
    print(COMPATIBILITY_URL, file=out)
    print("About 1.7 GB will be downloaded, replacing NVIDIA PyTorch.", file=out)
    groups = {}
    for number, (group, series) in enumerate(TARGETS.values(), start=1):
        groups[str(number)] = group
        print(f"{number}. {series}" + (" (current)" if group == current else ""), file=out)
    print("Card number (Enter to cancel): ", end="", file=out, flush=True)
    choice = stdin.readline().strip()
    if choice not in groups:
        print("Invalid card number." if choice else "Cancelled.", file=err)
        return 1
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as folder:
        temp = Path(folder) / path.name
        temp.write_text(groups[choice] + "\n", encoding="ascii")
        temp.replace(path)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    platform: str = sys.platform,
    stdin: TextIO = sys.stdin,
    out: TextIO = sys.stdout,
    err: TextIO = sys.stderr,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("group")
    commands.add_parser("choose").add_argument("backend", choices=("amd", "nvidia"))
    args = parser.parse_args(argv)
    path = args.data / "gpu-backend.txt"
    try:
        if args.command == "group":
            print(read_group(path), file=out)
        elif args.backend == "amd":
            return choose_amd(path, platform, stdin, out, err)
        else:
            path.unlink(missing_ok=True)
            print("Using the default NVIDIA setup.", file=out)
    except (OSError, ValueError) as exc:
        print(f"GPU setup: {exc} Run Start.bat --amd or --nvidia again.", file=err)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
