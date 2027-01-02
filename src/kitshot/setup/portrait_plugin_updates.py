"""Reconcile receipt-owned manager portrait updates after launch and FM exit."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import replace
from pathlib import Path

from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.portrait_plugin import (
    AFFECTED_BUILD,
    PLUGIN_PATH,
    GameObservation,
    check_directories,
    checked_stat,
    read_small,
)
from kitshot.platform.portrait_plugin_evidence import (
    combination_inputs,
    current_combination,
    read_result,
)
from kitshot.platform.portrait_plugin_files import (
    MAX_DLL_BYTES,
    directory_identity,
    inspect_file,
    locked_directories,
    mutation_file,
)
from kitshot.setup.portrait_plugin import (
    PluginError,
    PortraitPluginService,
    _compatibility,
    _Inspection,
    _offer,
    _pinned_loader,
    _recovery,
    _version,
)
from kitshot.setup.portrait_plugin_payload import (
    PortraitPluginPayload,
    probe_revision,
    supports_unpinned_loader,
)
from kitshot.setup.portrait_plugin_records import (
    Consent,
    DllIdentity,
    Journal,
    RecordPaths,
    read_consent,
    read_receipt,
    write_local,
    write_record,
)

logger = logging.getLogger(__name__)
_ERRORS = (OSError, ValueError, KeyError, TypeError, RuntimeError)


def _enrollments(service: PortraitPluginService) -> list[tuple[RecordPaths, Consent]]:
    # Discovery is driven by opt-ins, including manually selected installations.
    # Never select a new destination from the app's current folder settings.
    entries = []
    folder = service.data_dir / "manager-portrait-plugin"
    try:
        check_directories(folder)
        homes = list(folder.iterdir())
    except OSError:
        return []
    for home in homes:
        if not re.fullmatch("[0-9a-f]{64}", home.name):
            continue
        try:
            consent = read_consent(home / "automatic.json")
            if not consent or not consent.enabled or consent.owner != service.owner:
                continue
            paths = RecordPaths.for_root(service.data_dir, Path(consent.root))
            if paths.consent.parent == home:
                entries.append((paths, consent))
        except _ERRORS:
            continue
    return entries


def watch(service: PortraitPluginService, interval: float) -> None:
    """Inspect enrolled installs once at startup and after each transition to closed."""
    previous = ()
    while not service._stopping.is_set():
        try:
            tokens = tuple(sorted(c.token for _, c in _enrollments(service)))
            ready = tokens if tokens and not service._process_reason() else ()
            if ready and ready != previous:
                service.reconcile()
            previous = ready
        except Exception:
            logger.exception("Manager portrait update check failed")
            previous = ()
        if service._stopping.wait(interval):
            return


def reconcile(service: PortraitPluginService) -> None:
    if service.detector.host() != "windows" or service._process_reason():
        return
    for paths, consent in _enrollments(service):
        try:
            root = Path(consent.root)
            with locked_directories(paths.lock.parent):
                try:
                    checked_stat(paths.lock, single_link=True)
                except FileNotFoundError:
                    # Recreate an absent lock exclusively. Never follow a competing link.
                    _authorized(service, paths, consent)
                    with mutation_file(paths.lock, create=True) as lock:
                        lock.preserve()
                    checked_stat(paths.lock, single_link=True)
                with (
                    file_lock(paths.lock, blocking=False),
                    locked_directories((root / PLUGIN_PATH).parent),
                ):
                    if service._stopping.is_set():
                        return
                    _reconcile_locked(service, paths, consent)
        except LockBusy:
            continue
        except _ERRORS as exc:
            logger.warning("Manager portrait update deferred (%s)", type(exc).__name__)


def _authorized(service: PortraitPluginService, paths: RecordPaths, consent: Consent) -> None:
    root = Path(consent.root)
    if (
        service._stopping.is_set()
        or read_consent(paths.consent) != consent
        or not consent.enabled
        or consent.owner != service.owner
        or directory_identity(root) != consent.root_id
        or directory_identity((root / PLUGIN_PATH).parent) != consent.directory_id
        or RecordPaths.for_root(service.data_dir, root) != paths
    ):
        raise PluginError("stale_preview")
    service._check_process()


def _recover(
    service: PortraitPluginService,
    paths: RecordPaths,
    consent: Consent,
    current: _Inspection,
    payload: PortraitPluginPayload | None,
) -> None:
    """Finish a committed swap, otherwise restore the old target without resuming the offer."""
    operation = current.journal
    assert operation
    before = operation.previous
    if (
        operation.action != "update"
        or operation.automatic != consent.token
        or operation.owner != service.owner
        or operation.discarding
        or not before
        or before.owner != service.owner
        or current.status.plugin != "interrupted"
    ):
        return
    phase = _recovery(
        operation,
        current.target,
        current.receipt,
        current.staged,
        current.rollback,
        current.stage_unreadable,
    )
    _authorized(service, paths, consent)
    if phase == "complete":
        service._finish(paths, operation)
        return
    if phase not in ("pending", "uninstall_only"):
        return
    if current.target is None and current.rollback and operation.rollback:
        with mutation_file(operation.rollback) as parked:
            if not before.owns(parked.evidence()) or inspect_file(operation.target):
                return
            _authorized(service, paths, consent)
            parked.rename(operation.target)
    if not before.owns(inspect_file(operation.target)) or phase != "pending":
        return
    if current.staged and operation.staging:
        with mutation_file(operation.staging) as stage:
            if stage.identity != operation.staged_id or not operation.offered:
                return
            if not operation.offered.matches(stage.evidence()):
                # A partial restore came from the verified backup, which differs
                # from the app resource. Never discard an unverified partial file.
                if before.dll == consent.trial and operation.offered == consent.previous:
                    payload = _backup(paths, operation.offered)
                if (
                    not payload
                    or operation.offered != _offer(payload)
                    or not stage.is_prefix_of(payload.data)
                ):
                    return
            _authorized(service, paths, consent)
            stage.remove()
    paths.journal.unlink()


def _backup(paths: RecordPaths, previous: DllIdentity) -> PortraitPluginPayload:
    data = read_small(paths.backup, MAX_DLL_BYTES)
    saved = PortraitPluginPayload(previous.version, previous.sha256, data, ())
    if _offer(saved) != previous:
        raise PluginError("conflict")
    return saved


def _restore_compatible(game: GameObservation, version: str) -> bool:
    # Backups have receipt-verified bytes but no manifest. Preserve the conservative
    # legacy build and pinned-loader checks for older runtime contracts.
    return (
        not game.reasons
        and game.loader == "ready"
        and (supports_unpinned_loader(version) or _pinned_loader(game))
        and (probe_revision(version) > 0 or game.build == AFFECTED_BUILD)
    )


def _retire_trial(service: PortraitPluginService, paths: RecordPaths, consent: Consent) -> Consent:
    _authorized(service, paths, consent)
    retired = consent.without_trial()
    write_record(paths.consent, retired)
    paths.clear_backup(consent.previous)
    return retired


def _reconcile_locked(service: PortraitPluginService, paths: RecordPaths, consent: Consent) -> None:
    _authorized(service, paths, consent)
    root = Path(consent.root)
    payload = service._payload()
    current = service._inspect(root, None, payload)
    if (
        current.paths != paths
        or current.consent != consent
        or current.directory != consent.directory_id
        or "unsupported_platform" in current.game.reasons
        or "unsupported_filesystem" in current.game.reasons
    ):
        return
    if current.journal:
        committed = current.journal.expected_receipt
        _recover(service, paths, consent, current, payload)
        if not committed or not committed.owns(current.target):
            return
        # The game may have already recorded success before receipt recovery.
        current = service._inspect(root, None, payload)
        if current.journal or current.receipt != committed or current.consent != consent:
            return
    receipt = current.receipt
    if not receipt or receipt.owner != service.owner or not receipt.owns(current.target):
        return

    # Record an existing failure before a newer bundle supersedes its evidence.
    # Never restore a DLL that already failed on this same FM configuration.
    upgrade = (
        "update" in current.status.actions and payload is not None and current.offered is not None
    )
    if consent.trial and (consent.trial != receipt.dll or not consent.trial_combination):
        consent = _retire_trial(service, paths, consent)

    inputs = combination_inputs(current.game)
    interrupted = None
    if probe_revision(receipt.dll.version):
        result = read_result(current.game, receipt.dll.sha256, service.local_app_data)
        if consent.trial:
            key = result.combination or current_combination(current.game, receipt.dll.sha256)
            if result.state == "assigned" or (key and key != consent.trial_combination):
                consent = _retire_trial(service, paths, consent)
        if result.stage == "session.interrupted":
            # Interruption cannot justify a downgrade. A different offer may
            # supersede this checkpoint, so remember the pair before replacing it.
            if not result.combination:
                return
            interrupted = (receipt.dll.sha256, result.combination)
        elif result.state in ("failed", "incompatible") and result.combination:
            pair = (receipt.dll.sha256, result.combination)
            if pair not in consent.quarantine:
                _authorized(service, paths, consent)
                consent = replace(consent, quarantine=(*consent.quarantine, pair))
                write_record(paths.consent, consent)
            previous = consent.previous
            if (
                not upgrade
                and consent.trial == receipt.dll
                and consent.trial_combination == result.combination
                and previous
            ):
                if not _restore_compatible(current.game, previous.version) or _version(
                    previous.version
                ) >= _version(receipt.dll.version):
                    return
                if any(digest == previous.sha256 for digest, _ in consent.quarantine):
                    key = current_combination(current.game, previous.sha256)
                    if not key or (previous.sha256, key) in consent.quarantine:
                        return
                backup = _backup(paths, previous)
                _swap(service, paths, consent, current, backup, inputs, restore=True)
                _retire_trial(service, paths, consent)
                return

    if not upgrade:
        return
    assert payload and current.offered
    key = current_combination(current.game, payload.sha256)
    if (
        not key
        or (payload.sha256, key) in consent.quarantine
        or (payload.sha256, key) == interrupted
    ):
        return
    _authorized(service, paths, consent)
    with mutation_file(root / PLUGIN_PATH) as target:
        if not receipt.owns(target.evidence()):
            return
        target.stream.seek(0)
        write_local(paths.backup, target.stream.read(MAX_DLL_BYTES + 1))
    _backup(paths, receipt.dll)
    _authorized(service, paths, consent)
    if interrupted and interrupted not in consent.quarantine:
        consent = replace(consent, quarantine=(*consent.quarantine, interrupted))
    consent = replace(consent, trial=current.offered, previous=receipt.dll, trial_combination=key)
    write_record(paths.consent, consent)
    _swap(service, paths, consent, current, payload, inputs, restore=False)


def _swap(
    service: PortraitPluginService,
    paths: RecordPaths,
    consent: Consent,
    current: _Inspection,
    payload: PortraitPluginPayload,
    inputs: tuple[tuple[int, ...], ...],
    *,
    restore: bool,
) -> None:
    operation = Journal(
        consent.root,
        consent.root_id,
        consent.directory_id,
        "update",
        uuid.uuid4().hex,
        current.receipt,
        _offer(payload),
        owner=service.owner,
        automatic=consent.token,
    )

    def guard() -> None:
        root = Path(consent.root)
        if read_receipt(paths.receipt, root, consent.root_id) != current.receipt:
            raise PluginError("conflict")
        if (
            service.detector.inspect(root) != current.game
            or combination_inputs(current.game) != inputs
        ):
            raise PluginError("stale_preview")
        if restore:
            if (
                not consent.previous
                or not _restore_compatible(current.game, consent.previous.version)
                or _backup(paths, consent.previous) != payload
            ):
                raise PluginError("conflict")
        elif service._payload() != payload or _compatibility(current.game, payload) != (True, True):
            raise PluginError("stale_preview")
        _authorized(service, paths, consent)

    guard()
    service._check_siblings_absent(operation)
    write_record(paths.journal, operation)
    try:
        operation = service._stage(paths, operation, None, payload, guard)
        service._place(operation, guard)
        if read_receipt(paths.receipt, Path(consent.root), consent.root_id) != operation.previous:
            raise PluginError("conflict")
        _authorized(service, paths, consent)
        service._finish(paths, operation)
    except (OSError, PluginError):
        # A killed process takes the same path on the next safe launch.
        fresh = service._inspect(Path(consent.root), None, service._payload())
        if fresh.journal:
            _recover(service, paths, consent, fresh, payload)
        raise
