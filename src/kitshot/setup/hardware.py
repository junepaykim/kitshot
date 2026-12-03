"""CUDA detection and pure recommendations for picture settings.

`detect` loads torch lazily and returns failures as reasons. The web process uses `probe`
(`kitshot hardware --json` in a child), keeping torch out of the server.
Presets set candidates, detail size, VAE tiling, SDXL UNet offloading and tagger residency.

The RTX 4080 measurements (docs/research.md section 12) put reference redraws at 7.70,
6.66 and 5.00 GiB for high, medium and low, with about 3 GB held by Windows. The defaults
therefore target 12 GB or more. Medium targets 10–11 GB and Memory saver targets 8–9 GB.
6–7 GB cards get the Low preset targeting 6 GB on SDXL. Z-Image-Turbo already moves its
transformer off the card during text encoding and needs about 5.9 GiB for rendering alone
(research section 20). No CUDA card means no changes.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from kitshot.core.presets import QUALITY
from kitshot.platform import procs

PROBE_SECONDS = 180.0
"""How long `probe` waits for the child: importing torch takes several seconds, longer on a
cold disk."""

PRESET_KEYS = tuple(QUALITY["high"])
MIN_MEMORY_GB = 6
UNSUPPORTED_CARD = "unsupported_card"
SMALL_CARD = "small_card"

VC_RUNTIME = "vc_runtime"
"""`Hardware.problem` when torch's DLLs could not load and Windows lacks the Visual C++ runtime."""

VC_RUNTIME_URL = "https://aka.ms/vc14/vc_redist.x64.exe"
"""Microsoft's link to its current x64 Visual C++ Redistributable; the installer uses it too."""

VC_RUNTIME_DLLS = (
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
    "msvcp140.dll",
    "msvcp140_atomic_wait.dll",
)
"""The Visual C++ runtime files torch 2.15's DLLs import and neither torch nor Python ships
(BUG-012). `torch_cpu.dll` imports `vcruntime140_threads.dll`, new in late 2023 (14.38), so an
older runtime fails `import torch` with WinError 126 naming `shm.dll`. The installer checks the
same names (installer/kitshot.iss, RuntimeMissing)."""


@dataclass(frozen=True, slots=True)
class Hardware:
    name: str | None = None
    """The CUDA card's name; None when there is none."""
    total_bytes: int | None = None
    reason: str | None = None
    """Detection failure or the explanation for an unsupported_card or small_card."""
    torch: str | None = None
    cuda: str | None = None
    problem: str | None = None
    """A localizable cause: vc_runtime, unsupported_card or small_card."""
    capability: str | None = None
    """The detected CUDA compute capability, e.g. "8.9"."""

    @property
    def blocked(self) -> bool:
        return self.problem in (UNSUPPORTED_CARD, SMALL_CARD)

    @property
    def has_gpu(self) -> bool:
        """Whether Kitshot can draw on this card."""
        return self.name is not None and self.total_bytes is not None and self.problem is None

    @property
    def sm(self) -> str | None:
        return "sm_" + self.capability.replace(".", "") if self.capability else None

    @property
    def problem_values(self) -> dict[str, str | int | None]:
        return {"card": self.name, "sm": self.sm, "gb": self.memory_gb}

    @property
    def vram_gib(self) -> float | None:
        return None if self.total_bytes is None else self.total_bytes / 2**30

    @property
    def memory_gb(self) -> int | None:
        """Its memory in whole GB as pages show it ("16 GB"), rounded as `recommend` rounds."""
        return None if self.vram_gib is None else round(self.vram_gib)

    def describe(self) -> str:
        if self.has_gpu:
            assert self.vram_gib is not None
            return f"{self.name}, {self.vram_gib:.1f} GiB"
        if self.name and self.reason:
            return self.reason
        return f"no CUDA graphics card ({self.reason or 'unknown reason'})"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Hardware:
        total = data.get("total_bytes")
        return cls(
            name=str(data["name"]) if data.get("name") else None,
            total_bytes=int(total) if total is not None else None,
            reason=str(data["reason"]) if data.get("reason") else None,
            torch=str(data["torch"]) if data.get("torch") else None,
            cuda=str(data["cuda"]) if data.get("cuda") else None,
            problem=str(data["problem"]) if data.get("problem") else None,
            capability=str(data["capability"]) if data.get("capability") else None,
        )


def missing_vc_runtime(system_dir: Path | None = None) -> list[str]:
    """The `VC_RUNTIME_DLLS` missing from Windows' System32, or from `system_dir`; none
    elsewhere than Windows, which needs no such runtime."""
    if system_dir is None:
        if sys.platform != "win32":
            return []
        system_dir = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    return [name for name in VC_RUNTIME_DLLS if not (system_dir / name).is_file()]


def arch_supported(capability: tuple[int, int], arch_list: Sequence[str]) -> bool:
    """A binary kernel needs the same major. PTX can compile for later majors too."""
    for arch in arch_list:
        match = re.fullmatch(r"(sm|compute)_([0-9]+)([0-9])", arch)
        if match:
            kind, major, minor = match.groups()
            target = int(major), int(minor)
            if target <= capability and (kind == "compute" or target[0] == capability[0]):
                return True
    return False


def card_problem(
    name: str, capability: tuple[int, int], arches: Sequence[str], vram_gib: float
) -> tuple[str | None, str | None]:
    """Return the blocking code and its English reason for a detected card."""
    unsupported = bool(arches) and not arch_supported(capability, arches)
    if unsupported:
        major, minor = capability
        return UNSUPPORTED_CARD, (
            f"{name} (sm_{major}{minor}) is not supported. "
            "Kitshot needs an NVIDIA GTX 16 / RTX 20 series or newer card."
        )
    gb = round(vram_gib)
    if gb < MIN_MEMORY_GB:
        return SMALL_CARD, (
            f"{name} has {gb} GB of graphics memory. Kitshot needs at least {MIN_MEMORY_GB} GB."
        )
    return None, None


def detect() -> Hardware:
    """This PC's CUDA card, through torch. Never raises: a failure is the reason."""
    try:
        from kitshot.render.gpu import prepare_environment

        prepare_environment()
        import torch
    except Exception as exc:  # noqa: BLE001 - no torch, or a broken one
        failed = f"{type(exc).__name__}: {exc}"
        # WinError 126: a DLL torch needs was not found. Named only when the files are absent.
        missing = missing_vc_runtime() if getattr(exc, "winerror", None) == 126 else []
        if missing:
            return Hardware(
                reason=(
                    "the Microsoft Visual C++ runtime is missing or too old"
                    f" (no {', '.join(missing)}): {failed}"
                ),
                problem=VC_RUNTIME,
            )
        return Hardware(reason=f"torch could not be loaded: {failed}")
    version = getattr(torch, "__version__", None)
    cuda = getattr(getattr(torch, "version", None), "cuda", None)
    try:
        if cuda is None:
            return Hardware(
                reason="this torch was built without CUDA (on Windows, PyPI's torch has none)",
                torch=version,
            )
        if not torch.cuda.is_available():
            return Hardware(
                reason="torch finds no CUDA device: no NVIDIA card, or its driver is missing",
                torch=version,
                cuda=cuda,
            )
        props = torch.cuda.get_device_properties(0)
        capability = torch.cuda.get_device_capability(0)
        try:
            arches = torch.cuda.get_arch_list()
        except Exception:  # noqa: BLE001 - an unavailable arch list is inconclusive
            arches = []
        name = str(props.name)
        total_bytes = int(props.total_memory)
        problem, reason = card_problem(name, capability, arches, total_bytes / 2**30)
        return Hardware(
            name=name,
            total_bytes=total_bytes,
            reason=reason,
            torch=version,
            cuda=cuda,
            capability=f"{capability[0]}.{capability[1]}",
            problem=problem,
        )
    except Exception as exc:  # noqa: BLE001 - a driver error is an answer too
        return Hardware(
            reason=f"the card could not be read: {type(exc).__name__}: {exc}",
            torch=version,
            cuda=cuda,
        )


def command(program: Sequence[str] | None = None, config: Path | None = None) -> list[str]:
    """The command line of `kitshot hardware --json`: this Python, unless `program` says."""
    return procs.cli_command(program, "hardware", "--json", config=config)


def probe(
    program: Sequence[str] | None = None,
    config: Path | None = None,
    *,
    timeout: float = PROBE_SECONDS,
) -> Hardware:
    """`detect` in a child process, so the caller never loads torch. Never raises."""
    try:
        done = procs.run_quiet(
            command(program, config),
            timeout=timeout,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except subprocess.TimeoutExpired:
        return Hardware(reason=f"the check did not answer within {timeout:.0f} s")
    except OSError as exc:
        return Hardware(reason=f"the check could not be started: {exc}")
    for line in reversed(done.stdout.splitlines()):
        try:
            data = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(data, dict):
            try:
                return Hardware.from_json(data)
            except (KeyError, TypeError, ValueError):
                break
    last = (done.stderr.strip().splitlines() or [f"exit code {done.returncode}"])[-1]
    return Hardware(reason=f"the check failed: {last[:300]}")


@dataclass(frozen=True, slots=True)
class Preset:
    name: str
    """The quality preset key, or "none" when no card was found."""
    title: str
    changes: dict[str, Any]
    """Setting key to value; empty for "none"."""
    note: str


HIGH = Preset(
    "high",
    "12 GB or more",
    dict(QUALITY["high"]),
    "Group A uses the best of 3 candidates with a 1.5x detail pass."
    " The quality tagger stays on the GPU while drawing.",
)
MEDIUM = Preset(
    "medium",
    "10 to under 12 GB",
    dict(QUALITY["medium"]),
    "Group A uses the best of 3 candidates with a smaller detail pass."
    " The quality tagger stays on the GPU while drawing.",
)
LOW = Preset(
    "low",
    "8 to under 10 GB",
    dict(QUALITY["low"]),
    "Group A uses the best of 2 with no detail pass. Tiled decoding and moving the tagger"
    " to system memory between checks save graphics memory.",
)
LOW_6GB = Preset(
    "low_6gb",
    "6 to under 8 GB",
    dict(QUALITY["low_6gb"]),
    "Group A uses the best of 2 with no detail pass. Tiled decoding and moving the tagger"
    " to system memory between checks save graphics memory."
    " For RealVisXL and Animagine, the UNet also moves to system memory during text encoding"
    " to target cards down to 6 GB. These settings can slow generation.",
)
NONE = Preset(
    "none",
    "no CUDA graphics card",
    {},
    "Nothing is changed: Kitshot draws on an NVIDIA card with CUDA, and none was found, so"
    " pictures cannot be drawn on this PC.",
)


def recommend(vram_gib: float | None) -> Preset:
    """The preset for a card with this much memory (GiB, as torch reports it); None: no card.
    Pure."""
    if vram_gib is None:
        return NONE
    whole = round(vram_gib)  # as Hardware.memory_gb
    if whole >= 12:
        return HIGH
    if whole >= 10:
        return MEDIUM
    if whole >= 8:
        return LOW
    return LOW_6GB if whole >= MIN_MEMORY_GB else NONE


@dataclass(frozen=True, slots=True)
class Change:
    key: str
    before: Any
    after: Any


def changes(preset: Preset, current: Mapping[str, Any]) -> list[Change]:
    """What applying the preset would change, from the current values. Pure."""
    return [
        Change(key, current.get(key), value)
        for key, value in preset.changes.items()
        if current.get(key) != value
    ]
