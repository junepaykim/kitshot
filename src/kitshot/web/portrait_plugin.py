"""Presentation helpers for the optional manager portrait plugin."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

from kitshot.core.settings_values import FOUND, Settings
from kitshot.platform.portrait_plugin import AFFECTED_BUILD

if TYPE_CHECKING:
    from kitshot.setup.portrait_plugin import PortraitPluginService

CONTROL_URL = "/settings/advanced#portrait-plugin"
ROUTE_PATH = "/settings/portrait-plugin"
INSTALLED_STATES = ("current", "update_available", "owned")
_AFFECTED_VERSION = tuple(map(int, AFFECTED_BUILD.split(".")))


def configured_root(settings: Settings) -> Path | None:
    """Let the service recheck a detected location and report its original source."""
    if settings.paths.origins.get("paths.fm_install_dir") == FOUND:
        return None
    return settings.paths.fm_install_dir


def manager_plugin_view(
    service: PortraitPluginService | None,
    settings: Settings,
    pack_state: str,
    manual_root: str | None,
) -> dict[str, str | bool]:
    """Describe the build only once the selected portrait's publication is verified."""
    if service is None or pack_state != "published":
        return {}
    status = service.status(manual_root=manual_root, configured_root=configured_root(settings))
    if not status.build or not re.fullmatch(
        r"27\.[0-9]{1,4}\.[0-9]{1,4}\.[0-9]{1,10}", status.build
    ):
        return {}
    build = tuple(map(int, status.build.split(".")))
    if build < _AFFECTED_VERSION:
        return {}
    return {
        "manager_plugin_notice": "affected" if build == _AFFECTED_VERSION else "unverified",
        "manager_plugin_installed": status.plugin in INSTALLED_STATES,
        "manager_plugin_url": CONTROL_URL,
    }
