"""Bounded worker observations. Importing or reading these never initializes the GPU."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, replace

_OUTCOMES = (
    "pending",
    "passed",
    "failed",
    "disabled",
    "skipped",
    "unavailable",
    "timeout",
    "crashed",
    "cancelled",
    "malformed",
)


def _text(value: object, limit: int) -> str:
    if not isinstance(value, str):
        return ""
    # Keep the first line only. Exception continuations can include tracebacks or environment.
    first = value[:limit].splitlines()[0] if value else ""
    return "".join(c for c in first if c.isprintable()).strip()


@dataclass(frozen=True, slots=True)
class RocmSnapshot:
    """Probe evidence, process defaults and the last renderer configuration, separately."""

    index: int | None = None
    name: str = ""
    arch: str = ""
    torch: str = ""
    hip: str = ""
    aotriton: str = ""
    origin: str = ""
    flash: str = "unavailable"
    flash_reason: str = ""
    efficient: str = "unavailable"
    efficient_reason: str = ""
    eligible: tuple[str, ...] | None = None
    flash_enabled: bool | None = None
    efficient_enabled: bool | None = None
    math_enabled: bool | None = None
    renderer: str = ""
    slicing: bool | None = None
    base_tiling: bool | None = None
    detail_tiling: bool | None = None

    def __post_init__(self) -> None:
        # Apply the same bounds at the source and when reading older or malformed messages.
        for key in ("name", "arch", "torch", "hip", "flash_reason", "efficient_reason"):
            limit = 160 if key.endswith("_reason") else 96
            object.__setattr__(self, key, _text(getattr(self, key), limit))
        for key, choices, fallback in (
            ("flash", _OUTCOMES, "unavailable"),
            ("efficient", _OUTCOMES, "unavailable"),
            ("origin", ("default", "override"), ""),
            ("renderer", ("SDXL", "Z-Image"), ""),
        ):
            if getattr(self, key) not in choices:
                object.__setattr__(self, key, fallback)
        if self.aotriton not in ("0", "1", ""):
            object.__setattr__(self, "aotriton", "other" if isinstance(self.aotriton, str) else "")
        if type(self.index) is not int or not 0 <= self.index < 2**31:
            object.__setattr__(self, "index", None)
        for key in (
            "flash_enabled",
            "efficient_enabled",
            "math_enabled",
            "slicing",
            "base_tiling",
            "detail_tiling",
        ):
            if type(getattr(self, key)) is not bool:
                object.__setattr__(self, key, None)
        if isinstance(self.eligible, (list, tuple)):
            eligible = tuple(
                key
                for key in ("flash", "efficient")
                if key in self.eligible and getattr(self, key) == "passed"
            )
            object.__setattr__(self, "eligible", eligible)
        else:
            object.__setattr__(self, "eligible", None)


def snapshot_from_json(value: object) -> RocmSnapshot | None:
    if not isinstance(value, dict):
        return None
    data = {f.name: value[f.name] for f in fields(RocmSnapshot) if f.name in value}
    return RocmSnapshot(**data) if data else None


@dataclass
class _Observer:
    send: Callable[[RocmSnapshot], None]
    latest: RocmSnapshot | None


_observer: ContextVar[_Observer | None] = ContextVar("rocm_observer", default=None)


@contextmanager
def observing(
    send: Callable[[RocmSnapshot], None], latest: RocmSnapshot | None = None
) -> Iterator[None]:
    """Scope notifications to the drawing thread, including during model construction."""
    token = _observer.set(_Observer(send, latest))
    try:
        yield
    finally:
        _observer.reset(token)


def observe(snapshot: RocmSnapshot) -> None:
    observer = _observer.get()
    if observer is None:
        return
    previous = observer.latest
    if previous is not None and not snapshot.renderer:
        # The tagger can reuse the renderer's cached device policy.
        previous = replace(
            previous, renderer="", slicing=None, base_tiling=None, detail_tiling=None
        )
    if snapshot != previous:
        observer.latest = snapshot
        observer.send(snapshot)


def applied(*, renderer: str, slicing: bool | None, base_tiling: bool, detail_tiling: bool) -> None:
    observer = _observer.get()
    if observer is not None and observer.latest is not None:
        observe(
            replace(
                observer.latest,
                renderer=renderer,
                slicing=slicing,
                base_tiling=base_tiling,
                detail_tiling=detail_tiling,
            )
        )
