"""Injected web services and the existing first-run setup state."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from inspect import getattr_static
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.job_records import Career
from kitshot.core.settings_values import IMAGE_MODELS, Settings, StyleSettings
from kitshot.platform import platform_info
from kitshot.runtime.contracts import SyncControl, WorkerControl, WorkerStatus
from kitshot.runtime.poller_service import PollerService
from kitshot.runtime.update_service import UpdateService
from kitshot.setup import folder_setup, hardware
from kitshot.setup.models import (
    CacheInspectionError,
    ConfiguredModelsStatus,
    DownloadPlan,
    DownloadStatus,
    HubCache,
    ModelDownload,
    ModelsStatus,
    resolve_download_plan,
    status,
    status_for_style,
    validate_download_plan,
    validate_worker_cache_dir,
)

if TYPE_CHECKING:
    from kitshot.setup.portrait_plugin import PortraitPluginService


@dataclass(frozen=True, slots=True)
class ModelStatusProvider:
    """Check a single model or one catalog union for the configured portrait models."""

    cache_dir: Callable[[], Path | None]

    def __call__(self, key: str) -> ModelsStatus:
        folder = self.cache_dir()
        validate_worker_cache_dir(folder)
        return status(key, model_cache_dir=folder)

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
    """Model inspection service, also accepting legacy per-key test injection."""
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

    def model_plan(self, settings: Settings, token: str | None = None) -> DownloadPlan:
        """Resolve or validate a plan using the same configured-model inspection."""
        if self.models is None:
            raise ValueError("model setup unavailable")
        validate_worker_cache_dir(settings.paths.model_cache_dir)

        # Adapt legacy per-key injection at the boundary. Look up a declared capability
        # so callable mocks do not manufacture a plan provider through __getattr__.
        provider = self.models

        def per_key(current: Settings) -> ConfiguredModelsStatus:
            return status_for_style(
                current.style,
                model_cache_dir=current.paths.model_cache_dir,
                status_provider=provider,
            )

        for_style: Callable[[Settings], ConfiguredModelsStatus] = (
            provider.for_style
            if getattr_static(provider, "for_style", None) is not None
            else per_key
        )

        def inspect(style: StyleSettings) -> ConfiguredModelsStatus:
            return for_style(replace(settings, style=style))

        if token is None:
            return resolve_download_plan(settings.style, plan_provider=inspect)
        return validate_download_plan(settings.style, token, plan_provider=inspect)

    def inspect_models(
        self, settings: Settings
    ) -> tuple[ConfiguredModelsStatus | None, str | None]:
        """Keep inspection errors distinct from missing files and an absent provider."""
        if self.models is None:
            return None, None
        try:
            return self.model_plan(settings).snapshot, None
        except (OSError, ValueError) as exc:
            return None, str(exc)

    def models_for(self, settings: Settings) -> ConfiguredModelsStatus | None:
        """Supply known readiness for diagnostic reports."""
        return self.inspect_models(settings)[0]

    def inspect_model(self, key: str, settings: Settings) -> ModelsStatus | None:
        """Check a separate optional model against the configured folder."""
        if self.models is None:
            return None
        validate_worker_cache_dir(settings.paths.model_cache_dir)
        try:
            return self.models(key)
        except ValueError as exc:
            raise CacheInspectionError(str(exc)) from exc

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
        models, model_error = self.inspect_models(settings)
        return SetupState(
            folder_missing=folder is None,
            folder_gone=folder is not None and not folder_setup.RealDisk().is_dir(folder),
            models=models,
            model_error=model_error,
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
    model_error: str | None = None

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
        """ready, needs-folder, needs-models or model-error."""
        if self.needs_folder:
            return "needs-folder"
        if self.model_error is not None:
            return "model-error"
        return "needs-models" if self.needs_models else "ready"
