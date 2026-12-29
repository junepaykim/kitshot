"""The Log page's report (Phase 17i, decision D11): plain text for the user to paste where they
ask for help.

It holds the app's version, system, graphics card, configured image models with weights and
readiness, picture settings, worker state, save watcher, last sync, FM27 folders, photo scan
with warnings and the worker log, oldest first. Player and career names remain visible.
The report uses English and redacts home paths with %USERPROFILE% on Windows or ~ on Linux.

The caller gathers runtime facts (web/routes/log.py); `build` also checks which configured
cloud save folders exist.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from kitshot.core.settings_values import (
    IMAGE_MODELS,
    RENDER_SIZES,
    GroupSpec,
    Settings,
    detail_size,
)
from kitshot.i18n import ENGLISH
from kitshot.render.rocm_diagnostics import RocmSnapshot
from kitshot.runtime.contracts import (
    CLUB_CHANGE_NUMBERS,
    LogLine,
    PollerStatus,
    SyncStatus,
    WorkerStatus,
)
from kitshot.setup.hardware import Hardware

if TYPE_CHECKING:
    from kitshot.persistence.photo_index import PhotoStatus
    from kitshot.platform.fm_paths import XboxCloudStatus

GROUP_NAMES = {"a": "Detailed", "b": "Standard", "c": "Light"}
WINDOWS_HOME = "%USERPROFILE%"
_CLUB_CHANGE_LABELS = {
    "signings": ("signing", "signings"),
    "loan_arrivals": ("loan arrival", "loan arrivals"),
    "loan_returns": ("loan return", "loan returns"),
    "departures": ("departure", "departures"),
    "new_players": ("new player", "new players"),
}

# C:\Users\<name>\ (or with forward or doubled slashes) and WSL's /mnt/c/Users/<name>/: the
# name runs to the next separator, so one with a space goes whole. A path that ends at the name
# (no separator after it) takes the name up to a space or quote.
_HOMES = (
    re.compile(r"(?i)\b[a-z]:[\\/]+users[\\/]+[^\\/\r\n]+(?=[\\/])"),
    re.compile(r"(?i)/mnt/[a-z]/users/[^/\r\n]+(?=/)"),
    re.compile(r"(?i)\b[a-z]:[\\/]+users[\\/]+[^\\/\s\"'<>|]+"),
    re.compile(r"(?i)/mnt/[a-z]/users/[^/\s\"'<>|]+"),
)


_SEP = r"[\\/]+"
_PATH_END = r"""(?![^\\/\s"'<>|])"""
"""A home folder ends at a separator, a space, a quote or the end, not inside a longer name."""


@dataclass(frozen=True, slots=True)
class ReportFacts:
    """What the report says, gathered by the caller."""

    made_at: str
    """Local time, "YYYY-MM-DD HH:MM:SS"."""
    version: str
    install: str
    """"installed", "git checkout" or "" when unknown."""
    system: str
    python: str
    card: Hardware | None
    """None: not known (not asked here, or still being asked)."""
    card_asked: bool
    """This process can ask for the card."""
    settings: Settings
    models_ready: Mapping[str, bool] | None
    """Whether each checked model's files are present. Missing entries are unchecked."""
    career: str | None
    worker: WorkerStatus | None
    poller: PollerStatus | None
    watching: bool
    last_sync: Mapping[str, Any] | None
    """The latest sync_runs row."""
    sync: SyncStatus | None
    """This run's last sync, with its warnings."""
    homes: Sequence[str] = ()
    """Home folders to hide, besides any C:\\Users\\<name>: this process's, as found."""
    photos: PhotoStatus | None = None
    """The last stored photo scan; None before the first."""
    xbox_cloud: XboxCloudStatus | None = None
    """Read-only Xbox package and container metadata, if inspected."""


def redact(text: str, homes: Iterable[str] = ()) -> str:
    """The text with every home folder replaced: C:\\Users\\<name> and /mnt/c/Users/<name> by
    %USERPROFILE%, and each of `homes` (Path.home() and the like) by %USERPROFILE% when it is
    a Windows one, else by ~."""
    for home in sorted({h.rstrip("\\/") for h in homes if h}, key=len, reverse=True):
        parts = [re.escape(part) for part in re.split(r"[\\/]+", home) if part]
        if len(parts) < 2:  # "/" or "C:": nothing to hide, and everything would match
            continue
        lead = _SEP if home[0] in "\\/" else ""
        pattern = re.compile("(?i)" + lead + _SEP.join(parts) + _PATH_END)
        windows = re.match(r"(?i)[a-z]:[\\/]|/mnt/[a-z]/", home) is not None
        text = pattern.sub(lambda _, mark=WINDOWS_HOME if windows else "~": mark, text)
    for found in _HOMES:
        text = found.sub(lambda _: WINDOWS_HOME, text)
    return text


def _yes(value: bool) -> str:
    return "on" if value else "off"


def _card(facts: ReportFacts) -> str:
    card = facts.card
    if card is None:
        return "not known yet" if facts.card_asked else "not asked in this process"
    extra = ", ".join(
        part
        for part in (
            card.sm,
            f"torch {card.torch}" if card.torch else "",
            f"CUDA {card.cuda}" if card.cuda else "",
        )
        if part
    )
    return card.describe() + (f" ({extra})" if extra else "")


def _zimage_probe(card: Hardware | None) -> list[str]:
    if card is None:
        return []
    tier = f"{card.memory_gb} GB" if card.memory_gb is not None else "unavailable"
    device = card.device if card.device is not None else "unavailable"
    free = f"{card.free_bytes / 2**30:.2f} GiB" if card.free_bytes is not None else "unavailable"
    bf16 = {True: "yes", False: "no", None: "unavailable"}[card.native_bf16]
    return [
        f"Graphics probe: tier {tier}; device {device}; native BF16 {bf16}; free at probe {free}"
    ]


def _zimage_worker(worker: WorkerStatus | None) -> list[str]:
    observation = worker.zimage if worker is not None else None
    if not isinstance(observation, Mapping):
        return []
    if not {"tier", "device", "mode", "reason", "eligible"} <= observation.keys():
        return []
    tier, device = observation["tier"], observation["device"]
    if tier is not None and (type(tier) is not int or tier <= 0):
        return []
    if device is not None and (type(device) is not int or device < 0):
        return []
    if observation["mode"] not in ("normal", "reduced", "waiting"):
        return []
    if not isinstance(observation["reason"], str) or type(observation["eligible"]) is not bool:
        return []
    tier_text = f"{tier} GB" if tier is not None else "unavailable"
    mode_key = f"hardware.zimage.mode.{observation['mode']}"
    reason_key = f"hardware.zimage.reason.{observation['reason']}"
    if not ENGLISH.has(reason_key):
        return []
    reason = ENGLISH(reason_key)
    mode = ENGLISH(mode_key) if ENGLISH.has(mode_key) else "Unknown"
    return [
        (
            f"Z-Image execution (last worker observation): tier {tier_text};"
            f" device {device if device is not None else 'unavailable'}; mode {mode};"
            f" eligible {'yes' if observation['eligible'] else 'no'}; reason: {reason}"
        )
    ]


def _group(name: str, spec: GroupSpec, aspect: str) -> str:
    detail = detail_size(spec.detail, aspect)
    pass_text = (
        f"detail pass {spec.detail} ({detail[0]}x{detail[1]})" if detail else "no detail pass"
    )
    return (
        f"  {GROUP_NAMES[name]} ({name.upper()}): published {spec.published_long_edge} px,"
        f" {spec.candidates} candidate(s), {pass_text}"
    )


def _image_models(facts: ReportFacts) -> list[str]:
    labels: dict[str, list[str]] = {}
    roles = ("players", "staff", "journalists")
    for role, key in zip(roles, facts.settings.style.role_models(), strict=True):
        labels.setdefault(key, []).append(ENGLISH(f"model_role.{role}"))
    ready = facts.models_ready or {}
    files = {True: "on this PC", False: "missing", None: "not checked in this process"}
    lines = []
    for key, role_labels in labels.items():
        model = IMAGE_MODELS.get(key)
        if model is None:
            model_text = f"{key} (unknown)"
        else:
            model_text = f"{model.name} ({model.weights})" if model.weights else model.name
        lines.append(
            f"Image model: {model_text}; files {files[ready.get(key)]}"
            f" [{key} · {', '.join(role_labels)}]"
        )
    return lines


def _settings(facts: ReportFacts) -> list[str]:
    s = facts.settings
    width, height = RENDER_SIZES.get(s.picture.aspect, (0, 0))
    lines = [
        *_image_models(facts),
        f"Portrait gender: players {s.style.player_gender}, staff and media {s.style.staff_gender}",
        f"Portrait appearance: {s.style.palette_mode}",
        f"Portrait face realism: {s.style.face_realism}",
        f"Portrait framing: {s.style.framing}; background: {s.picture.background}",
        f"Picture shape: {s.picture.aspect}, rendered at {width}x{height}",
        "Groups:",
    ]
    for name in ("a", "b", "c"):
        lines.append(_group(name, getattr(s.groups, name), s.picture.aspect))
    auto = ", ".join(g.upper() for g in sorted(s.schedule.auto_groups)) or "none"
    lines += [
        f"Drawn automatically: {auto}",
        f"Draw while FM27 runs: {_yes(s.schedule.generate_while_fm_running)}",
        f"VAE tiling: {_yes(s.render.vae_tiling)}",
        f"SDXL UNet CPU offload during text encoding: {_yes(s.render.unet_cpu_offload)}",
        f"Keep quality tagger on GPU while drawing: {_yes(s.render.tagger_keep_on_gpu)}",
        f"SDXL late CFG skip: {_yes(s.render.sdxl_late_cfg_skip)}",
    ]
    return lines


def _switch(value: bool | None) -> str:
    return "unavailable" if value is None else _yes(value)


def _trial(status: str, reason: str) -> str:
    if status == "disabled":
        return "skipped (opted out)"
    return f"{status} ({reason})" if reason else status


def _renderer_policy(r: RocmSnapshot) -> str:
    slicing = _switch(r.slicing)
    if r.slicing is False:
        slicing += " (scoped SDPA with bounded fallback)"
    elif r.slicing is True:
        slicing += " (sliced fallback)"
    return (
        f"Renderer: {r.renderer or 'unavailable'}; SDXL slicing: {slicing}; "
        f"VAE tiling (configured base): {_switch(r.base_tiling)}; "
        f"VAE tiling (effective detail): {_switch(r.detail_tiling)}"
    )


def _device(r: RocmSnapshot) -> str:
    index = r.index if r.index is not None else "unavailable"
    return (
        f"GPU {index}: {r.name or 'unavailable'} ({r.arch or 'unavailable'}), "
        f"torch {r.torch or 'unavailable'}, HIP {r.hip or 'unavailable'}"
    )


def _switches(r: RocmSnapshot) -> str:
    return (
        f"Flash {_switch(r.flash_enabled)}, Efficient {_switch(r.efficient_enabled)}, "
        f"math {_switch(r.math_enabled)}"
    )


def _eligible(r: RocmSnapshot) -> str:
    if "pending" in (r.flash, r.efficient):
        return "pending"
    if r.eligible is None:
        return "unavailable"
    return ", ".join(r.eligible) or "none"


def rocm_log(r: RocmSnapshot) -> str:
    """One decision line, then only changes to the renderer configuration."""
    if r.renderer:
        return (
            f"ROCm GPU {r.index if r.index is not None else 'unavailable'}: {_renderer_policy(r)}"
        )
    return (
        f"ROCm {_device(r)}; AOTriton={r.aotriton or 'unavailable'}; "
        f"Flash: {_trial(r.flash, r.flash_reason)}; "
        f"Efficient: {_trial(r.efficient, r.efficient_reason)}; "
        f"eligible: {_eligible(r)}; defaults: {_switches(r)}"
    )


def _attention(worker: WorkerStatus | None) -> list[str]:
    if worker is None or worker.rocm is None:
        return ["GPU attention: no worker result available"]
    r = worker.rocm
    historical = (
        worker.rocm_historical or worker.gpu_fault or worker.state in ("gpu-fault", "stopped")
    )
    source = "historical worker result" if historical else "current worker"
    origin = f" ({r.origin})" if r.origin else ""
    return [
        f"ROCm attention ({source}):",
        f"  {_device(r)}",
        f"  TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL={r.aotriton or 'unavailable'}{origin}",
        f"  Flash: {_trial(r.flash, r.flash_reason)}",
        f"  Efficient: {_trial(r.efficient, r.efficient_reason)}",
        f"  Eligible backends for tested inputs: {_eligible(r)}",
        f"  SDPA switches outside scoped calls: {_switches(r)}",
        f"  {_renderer_policy(r)}",
    ]


def _worker(worker: WorkerStatus | None) -> list[str]:
    if worker is None:
        return ["Worker: not in this process"]
    state = worker.state + (f" ({worker.reason})" if worker.reason else "")
    if worker.paused and worker.state != "paused":
        state += ", paused"
    lines = [f"Worker: {state}" + (f" since {worker.since}" if worker.since else "")]
    if worker.detail:
        lines.append(f"  {worker.detail}")
    job = worker.current
    if job is not None:
        lines.append(f"  Drawing: {job.name} ({job.unique_id}), {job.kind} {job.group.upper()}")
    lines.append(
        f"  This run: {worker.done} made, {worker.failed} sent to review;"
        f" models {'loaded' if worker.models_loaded else 'not loaded'}"
        + ("; Generate now on" if worker.generate_now else "")
    )
    if worker.last_error:
        lines.append(f"  Last error: {worker.last_error}")
    if worker.cpu_pending or worker.cpu_stage:
        lines.append(f"  CPU: {worker.cpu_stage or 'pending'} ({worker.cpu_pending} pending)")
    if worker.cpu_last_error:
        lines.append(f"  Last CPU error: {worker.cpu_last_error}")
    if worker.cpu_active_error and worker.cpu_active_error != worker.cpu_last_error:
        lines.append(f"  Active CPU error: {worker.cpu_active_error}")
    return lines


def _watcher(facts: ReportFacts) -> str:
    poller = facts.poller
    if not facts.watching or poller is None:
        return "Save watcher: off"
    checked = f" (checked {poller.checked})" if poller.checked else ""
    return f"Save watcher: {poller.state}{checked}" + (
        f": {poller.detail}" if poller.detail else ""
    )


def describe_club_changes(counts: Mapping[str, int]) -> str:
    """The English club changes for the CLI, log and support report."""
    return ", ".join(
        f"{count:,} {_CLUB_CHANGE_LABELS[kind][count != 1]}"
        for kind in CLUB_CHANGE_NUMBERS
        if (count := counts.get(kind))
    )


def _sync(facts: ReportFacts) -> list[str]:
    row = facts.last_sync
    sync = facts.sync
    if row is None:
        lines = ["Last sync: none yet"]
    else:
        when = row.get("finished_at") or row.get("started_at") or "?"
        lines = [
            f"Last sync: {row.get('save_file')} at {when}",
            (
                f"  Build: {row.get('build') or 'unknown'};"
                f" in-game date {row.get('game_date') or '?'};"
                f" started by {row.get('trigger') or '?'}"
            ),
        ]
        if row.get("error"):
            unsupported = " (the build is not supported)" if row.get("unsupported") else ""
            lines.append(f"  Error{unsupported}: {row['error']}")
        else:
            stored = describe_club_changes((row.get("counts") or {}).get("club_changes") or {})
            if stored:
                details = f"My club: {stored}."
                if sync is None or details not in (sync.message or ""):
                    lines.append(f"  {details}")
    if sync is not None:
        if sync.running:
            lines.append(f"  Running now, started {sync.started} by {sync.trigger}")
        if sync.message:
            lines.append(f"  This run: {sync.message}")
        if sync.error and not sync.running:
            lines.append(f"  This run's error: {sync.error}")
        lines.extend(f"  Warning: {w}" for w in sync.warnings)
    return lines


def _photos(status: PhotoStatus | None) -> list[str]:
    if status is None:
        return ["Photo scan: none yet"]
    game = f"{status.game:,} FM27 photo(s)" if status.game_known else "FM27's photo list not read"
    facepacks = f"{status.facepack:,} facepack photo(s) in {status.facepack_files:,} file(s)"
    if not status.facepack_complete:
        facepacks += ", incomplete"
    lines = [
        f"Photo scan: {game}; {facepacks}; scanned {status.scanned_at}",
        f"  People without a photo known: {'yes' if status.coverage_known else 'no'}",
    ]
    lines.extend(f"  Warning: {w}" for w in status.warnings)
    return lines


def log_line(line: LogLine) -> str:
    """One worker log line for the report: time, level, text."""
    return f"{line.time} {line.level.upper():<7} {line.text}"


def _xbox_cloud(facts: ReportFacts) -> list[str]:
    xbox = facts.xbox_cloud
    if xbox is None or not (xbox.package_found or xbox.has_containers or xbox.save_names):
        return []
    if xbox.save_names:
        summary = f"{len(xbox.save_names)} named save(s) detected"
    elif xbox.has_containers:
        summary = "containers detected, save names unavailable"
    else:
        summary = "package or install detected, no readable containers"
    return [f"Xbox cloud saves: {summary}"]


def build(facts: ReportFacts) -> str:
    """The report's text, the home folder hidden in every path."""
    s = facts.settings
    lines = [
        f"Kitshot report, {facts.made_at}",
        "",
        f"Version: {facts.version}" + (f" ({facts.install})" if facts.install else ""),
        f"System: {facts.system}; Python {facts.python}",
        f"Graphics card: {_card(facts)}",
        *_zimage_probe(facts.card),
        *_settings(facts),
        "",
        f"Career: {facts.career or 'none yet'}",
        *_worker(facts.worker),
        *_zimage_worker(facts.worker),
        *_attention(facts.worker),
        _watcher(facts),
        *_sync(facts),
        "",
        f"Data folder: {s.paths.data_dir}",
        f"FM27 folder: {s.paths.fm_user_dir or 'not set'}",
        f"FM27 install folder: {s.paths.fm_install_dir or 'not set / not found'}",
        f"FM27 cloud folder: {s.paths.fm_cloud_dir or 'not set / not found'}",
        "Save folders checked: "
        + (", ".join(str(folder) for folder in s.paths.searched_save_dirs) or "none"),
        *_xbox_cloud(facts),
        *_photos(facts.photos),
        "",
    ]
    log = facts.worker.log if facts.worker is not None else ()
    lines.append(f"Worker log, oldest first ({len(log)} line(s)):")
    lines.extend(log_line(line) for line in log)
    return redact("\n".join(lines) + "\n", facts.homes)
