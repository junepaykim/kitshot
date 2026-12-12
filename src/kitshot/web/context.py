"""Injected web services and the existing first-run setup state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.job_records import Career
from kitshot.core.settings_values import IMAGE_MODELS, Settings
from kitshot.platform import platform_info
from kitshot.runtime.contracts import SyncControl, WorkerControl, WorkerStatus
from kitshot.runtime.poller_service import PollerService
from kitshot.runtime.update_service import UpdateService
from kitshot.setup import folder_setup, hardware
from kitshot.setup.models import (
    ConfiguredModelsStatus,
    DownloadStatus,
    HubCache,
    ModelDownload,
    ModelsStatus,
    status,
    status_for_style,
)

if TYPE_CHECKING:
    from kitshot.setup.portrait_plugin import PortraitPluginService


@dataclass(frozen=True, slots=True)
class ModelStatusProvider:
    """Check a single model or one catalog union for the configured portrait models."""

    cache_dir: Callable[[], Path | None]

    def __call__(self, key: str) -> ModelsStatus:
        return status(key, model_cache_dir=self.cache_dir())

    def for_style(self, settings: Settings) -> ConfiguredModelsStatus:
        return status_for_style(settings.style, model_cache_dir=settings.paths.model_cache_dir)


@dataclass
class AppContext:
    db_path: Path
    defaults_path: Path | None = None
    worker: WorkerControl | None = None
    """WorkerService in a thread, or worker_process.WorkerProxy for a worker process."""
    syncer: SyncControl | None = None
    poller: PollerService | None = None
    models: Callable[[str], ModelsStatus] | None = None
    """Per-key status for the separate cutout flow and injected setup providers."""
    download: ModelDownload | None = None
    hardware: Callable[[], hardware.Hardware] | None = None
    """Asks for the graphics card (hardware.probe, in a child process); asked once."""
    browse: Callable[..., str | None] | None = None
    """Opens a folder dialog on this PC (folder_setup.browse): called with the folder to start
    in, and `title=` naming what is chosen (FEAT-015); None where there is no display."""
    platform: platform_info.Kind | None = None
    """The system the folder check reads paths for; None: this one."""
    updates: UpdateService | None = None
    """The update check (Phase 13); None where nothing looks for releases (the tests)."""
    install_update: Callable[[], None] | None = None
    """Starts `Start.bat --update` and quits Kitshot: set by the desktop app on Windows, in a
    folder that is not a git checkout. None elsewhere: the dashboard says how to update."""
    open_folder: Callable[[Path], None] | None = None
    """Shows a folder in Explorer (platform.explorer, Phase 17i); None where it cannot: WSL,
    Linux and the tests unless they give one."""
    model_cache: Callable[[], HubCache] | None = None
    """The Hugging Face cache the model files are in, for Settings' Storage card (user,
    2026-11-29); None, as `models`, where no real GPU
    worker runs."""

    portrait_plugin: PortraitPluginService | None = field(default=None, kw_only=True)
    """Read-only detection and confirmed action service for the optional FM plugin."""

    def models_for(self, settings: Settings) -> ConfiguredModelsStatus | None:
        """The configured portrait models' files, or None when setup is unavailable."""
        if isinstance(self.models, ModelStatusProvider):
            return self.models.for_style(settings)
        if self.models is not None:
            return status_for_style(settings.style, status_provider=self.models)
        return None

    def worker_status_for(self, career: Career | None) -> WorkerStatus | None:
        """Reflect a sync's career switch even before the worker reads the next queue."""
        status = self.worker.status() if self.worker else None
        if (
            status
            and status.generate_now
            and status.generate_now_career_id is not None
            and (career is None or career.id != status.generate_now_career_id)
        ):
            return replace(status, generate_now=False)
        return status

    def setup(self, settings: Settings) -> SetupState:
        """What first-run setup still needs, including files for every configured role."""
        folder = settings.paths.fm_user_dir
        return SetupState(
            folder_missing=folder is None,
            folder_gone=folder is not None and not folder_setup.RealDisk().is_dir(folder),
            models=self.models_for(settings),
            download=self.download.status() if self.download is not None else None,
            browse=self.browse is not None,
        )


@dataclass(frozen=True, slots=True)
class SetupState:
    folder_missing: bool
    """FM27's folder is neither set nor found on this PC."""
    folder_gone: bool
    """It is set, but no such folder is there (moved, or a drive not connected)."""
    models: ConfiguredModelsStatus | None
    download: DownloadStatus | None
    browse: bool
    """Browse can open a folder dialog here."""

    @property
    def needs_folder(self) -> bool:
        return self.folder_missing or self.folder_gone

    @property
    def needs_models(self) -> bool:
        return self.models is not None and not self.models.ready

    @property
    def missing_model_names(self) -> str:
        return (
            ", ".join(IMAGE_MODELS[key].name for key in self.models.missing_models)
            if self.models
            else ""
        )

    @property
    def state(self) -> str:
        """ready, needs-folder or needs-models."""
        if self.needs_folder:
            return "needs-folder"
        return "needs-models" if self.needs_models else "ready"
