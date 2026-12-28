"""GPU detection and pure recommendations for picture settings.

`detect` loads torch lazily and returns failures as reasons. The web process uses `probe`
(`kitshot hardware --json` in a child), keeping torch out of the server.
Presets set candidates, detail size, VAE tiling, SDXL UNet offloading and tagger residency.

The RTX 4080 preset measurements put reference redraws at 7.70, 6.66 and 5.00 GiB for high,
medium and low, with about 3 GB held by Windows. See
docs/research/graphics-and-models.md#hardware-presets-preset-memory-2026-11-16-low_6gb-2026-11-29.
The defaults therefore target 12 GB or more. Medium targets 10–11 GB and Memory saver targets 8–9 GB.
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
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Literal

from kitshot.core.presets import QUALITY, quality_values
from kitshot.platform import procs
from kitshot.setup import gpu_backend

PROBE_SECONDS = 180.0
"""How long `probe` waits for the child: importing torch takes several seconds, longer on a
cold disk."""

PRESET_KEYS = tuple(QUALITY["high"])
MIN_MEMORY_GB = 6
UNSUPPORTED_CARD = "unsupported_card"
SMALL_CARD = "small_card"
AMD_RUNTIME = "amd_runtime"
AMD_WRONG_TARGET = "amd_wrong_target"
ZIMAGE_NORMAL_BYTES = 8 * 2**30
ZIMAGE_REDUCED_BYTES = 11 * 2**29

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
    """The graphics card's name, if detected."""
    total_bytes: int | None = None
    reason: str | None = None
    """Detection failure or the explanation for an unsupported_card or small_card."""
    torch: str | None = None
    cuda: str | None = None
    problem: str | None = None
    """A localizable cause of a failed check."""
    capability: str | None = None
    """The detected CUDA compute capability, e.g. "8.9"."""
    hip: str | None = None
    arch: str | None = None
    device: int | None = None
    native_bf16: bool | None = None
    """Native BF16 support on this device, or None when the check was unavailable."""
    free_bytes: int | None = None
    """Driver-reported free VRAM at probe time, or None when sampling failed."""

    @property
    def experimental(self) -> bool:
        return bool(self.hip)

    @property
    def blocked(self) -> bool:
        return self.problem in (UNSUPPORTED_CARD, SMALL_CARD, AMD_RUNTIME, AMD_WRONG_TARGET)

    @property
    def has_gpu(self) -> bool:
        """Whether Kitshot can draw on this card."""
        return self.name is not None and self.total_bytes is not None and self.problem is None

    @property
    def sm(self) -> str | None:
        return "sm_" + self.capability.replace(".", "") if self.capability else None

    @property
    def problem_values(self) -> dict[str, str | int | None]:
        values = {"card": self.name, "sm": self.sm, "gb": self.memory_gb}
        if self.experimental:
            values["arch"] = self.arch
            values["problem_key"] = self.problem_key
            if self.arch in gpu_backend.TARGETS:
                values["series"] = gpu_backend.TARGETS[self.arch][1]
        return values

    @property
    def problem_key(self) -> str | None:
        if self.experimental and self.problem == UNSUPPORTED_CARD:
            return "amd_unsupported_card"
        return self.problem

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
            name = f"{self.name} ({self.arch})" if self.experimental else self.name
            return f"{name}, {self.vram_gib:.1f} GiB"
        if self.name and self.reason:
            return self.reason
        backend = "AMD" if self.experimental else "CUDA"
        return f"no {backend} graphics card ({self.reason or 'unknown reason'})"

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Hardware:
        total = data.get("total_bytes")
        free = data.get("free_bytes")
        bf16 = data.get("native_bf16")
        return cls(
            name=str(data["name"]) if data.get("name") else None,
            total_bytes=int(total) if total is not None else None,
            reason=str(data["reason"]) if data.get("reason") else None,
            torch=str(data["torch"]) if data.get("torch") else None,
            cuda=str(data["cuda"]) if data.get("cuda") else None,
            problem=str(data["problem"]) if data.get("problem") else None,
            capability=str(data["capability"]) if data.get("capability") else None,
            hip=str(data["hip"]) if data.get("hip") else None,
            arch=str(data["arch"]) if data.get("arch") else None,
            device=int(data["device"]) if data.get("device") is not None else None,
            native_bf16=bf16 if isinstance(bf16, bool) else None,
            free_bytes=int(free) if free is not None else None,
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
    return memory_problem(name, vram_gib)


def memory_problem(name: str, vram_gib: float) -> tuple[str | None, str | None]:
    gb = round(vram_gib)
    if gb < MIN_MEMORY_GB:
        return SMALL_CARD, (
            f"{name} has {gb} GB of graphics memory. Kitshot needs at least {MIN_MEMORY_GB} GB."
        )
    return None, None


def best_amd_device(cards: Sequence[Hardware]) -> Hardware | None:
    return max(
        (card for card in cards if card.arch in gpu_backend.TARGETS),
        key=lambda card: card.total_bytes or 0,
        default=None,
    )


def hip_devices(torch: Any, card: Hardware | None = None) -> list[Hardware]:
    """Every device a ROCm torch lists, as `card` with its name, memory, gfx target and index;
    empty when torch finds none. An all-AMD PC also lists its Ryzen iGPU (gfx1036)."""
    base = card or Hardware()
    if not torch.cuda.is_available():
        return []
    cards = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        cards.append(
            replace(
                base,
                name=str(props.name),
                total_bytes=int(props.total_memory),
                arch=(getattr(props, "gcnArchName", "") or "unknown").partition(":")[0],
                device=index,
            )
        )
    return cards


def _detect_hip(torch: Any, card: Hardware) -> Hardware:
    from kitshot.render.gpu import select_amd_device

    try:
        cards = hip_devices(torch, card)
        if not cards:
            return replace(
                card,
                problem=AMD_RUNTIME,
                reason=(
                    "torch finds no usable AMD card. Check for a supported Radeon and a current "
                    "AMD Adrenalin driver."
                ),
            )
        chosen = select_amd_device(torch, cards)
        if chosen is None:
            card = max(cards, key=lambda c: c.total_bytes or 0)
            return replace(
                card,
                problem=UNSUPPORTED_CARD,
                reason=(
                    f"{card.name} ({card.arch}) is not supported. The experimental AMD setup "
                    "requires a supported RX 9000 / RX 7000 series card."
                ),
            )
        card = chosen
        targets = gpu_backend.installed_targets()
        if targets and card.arch not in targets:
            installed = ", ".join(gpu_backend.TARGETS[arch][1] for arch in sorted(targets))
            series = gpu_backend.TARGETS[card.arch][1]
            return replace(
                card,
                problem=AMD_WRONG_TARGET,
                reason=(
                    f"The setup has files for {installed}. This card is {card.name} ({card.arch}). "
                    f"Run Start.bat --amd and choose {series}."
                ),
            )
        problem, reason = memory_problem(card.name, card.vram_gib)
        if problem:
            return replace(card, problem=problem, reason=reason)
        torch.ones(1, device=f"cuda:{card.device}").add(1).item()
        return card
    except Exception as exc:  # noqa: BLE001 - a HIP runtime or kernel error must also block the worker.
        return replace(card, problem=AMD_RUNTIME, reason=f"ROCm: {type(exc).__name__}: {exc}")


def _cuda_memory_facts(torch: Any, card: Hardware) -> Hardware:
    """Optional facts for a usable NVIDIA card. A failed sample leaves its preset intact."""
    free_bytes = None
    try:
        with torch.cuda.device(card.device):
            native_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except Exception:  # noqa: BLE001 - unknown support must not imply native BF16
        native_bf16 = None
    try:
        free, total = torch.cuda.mem_get_info(card.device)
        if 0 <= free <= total:
            free_bytes = int(free)
    except Exception:  # noqa: BLE001 - memory availability is sampled independently
        free_bytes = None
    return replace(card, native_bf16=native_bf16, free_bytes=free_bytes)


def detect(*, device: int = 0) -> Hardware:
    """This PC's drawing card through torch; `device` selects the NVIDIA index.

    Never raises: a failure is the reason. AMD retains its own device selection.
    """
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
    hip = getattr(getattr(torch, "version", None), "hip", None)
    if hip:
        return _detect_hip(torch, Hardware(torch=version, hip=hip))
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
        props = torch.cuda.get_device_properties(device)
        capability = torch.cuda.get_device_capability(device)
        try:
            arches = torch.cuda.get_arch_list()
        except Exception:  # noqa: BLE001 - an unavailable arch list is inconclusive
            arches = []
        name = str(props.name)
        total_bytes = int(props.total_memory)
        problem, reason = card_problem(name, capability, arches, total_bytes / 2**30)
        card = Hardware(
            name=name,
            total_bytes=total_bytes,
            reason=reason,
            torch=version,
            cuda=cuda,
            capability=f"{capability[0]}.{capability[1]}",
            device=device,
            problem=problem,
        )
        return _cuda_memory_facts(torch, card) if card.has_gpu else card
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


NONE_AMD = Preset("none_amd", "no usable Radeon", {}, "A supported Radeon is needed to draw.")


def recommend(
    vram_gib: float | None, *, experimental: bool = False, models: Sequence[str] = ()
) -> Preset:
    """The preset for a card with this much memory (GiB, as torch reports it); None: no card.
    Pass all effective role models when explicitly applying model-specific tuning.
    The shared preset is retained for mixed models and unspecified models. Pure.
    """
    if vram_gib is None:
        return NONE_AMD if experimental else NONE
    whole = round(vram_gib)  # as Hardware.memory_gb
    if whole >= 12:
        values = quality_values("high", models=models)
        if values != HIGH.changes:
            return replace(HIGH, changes=values, note=MEDIUM.note)
        return HIGH
    if whole >= 10:
        return MEDIUM
    if whole >= 8:
        return LOW
    if whole >= MIN_MEMORY_GB:
        return LOW_6GB
    return NONE_AMD if experimental else NONE


@dataclass(frozen=True, slots=True)
class ZImageRecommendation:
    eligible: bool
    """Static recommendation eligibility, independent of transient memory pressure."""
    mode: Literal["normal", "reduced", "waiting"] | None
    reason: str
    """Stable reason code for localization by the caller."""
    detail_size: str | None = None
    """Group A detail choice for explicit Z-Image-only tuning on an eligible card."""


def recommend_zimage(
    card: Hardware, *, allow_8gb: bool = False, sample_fresh: bool = True
) -> ZImageRecommendation:
    """Pure Z-Image-Turbo recommendation for a cold worker on the selected card.

    Callers recheck cached probe samples before drawing and pass sample_fresh=False
    when a sample has expired. The 8–9 GB tier requires explicit opt-in.
    """
    if not card.has_gpu:
        return ZImageRecommendation(False, None, card.problem or "no_gpu")
    if card.experimental:
        return ZImageRecommendation(False, None, "experimental_amd")
    capability = re.fullmatch(r"(\d+)\.\d+", card.capability or "")
    if capability is None or int(capability[1]) < 8:
        return ZImageRecommendation(False, None, "cuda_capability")
    if card.native_bf16 is not True:
        return ZImageRecommendation(False, None, "native_bf16_required")
    tier = card.memory_gb or 0
    if tier < 8:
        return ZImageRecommendation(False, None, "zimage_small_card")
    if tier < 10 and not allow_8gb:
        return ZImageRecommendation(False, None, "zimage_opt_in_required")
    detail = recommend(card.vram_gib, models=("zimage_turbo",)).changes["groups.a.detail_size"]
    if not sample_fresh or card.free_bytes is None or card.free_bytes < 0:
        return ZImageRecommendation(True, "waiting", "zimage_recheck_memory", detail)
    if tier >= 12 and card.free_bytes >= ZIMAGE_NORMAL_BYTES:
        return ZImageRecommendation(True, "normal", "zimage_normal", detail)
    if card.free_bytes >= ZIMAGE_REDUCED_BYTES:
        reason = "zimage_memory_pressure" if tier >= 12 else "zimage_reduced_tier"
        return ZImageRecommendation(True, "reduced", reason, detail)
    return ZImageRecommendation(True, "waiting", "zimage_insufficient_free_memory", detail)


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
