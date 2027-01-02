"""Read-only previews and explicitly confirmed manager portrait plug-in changes."""

from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path

from kitshot.locations import PROJECT_ROOT
from kitshot.platform.locking import LockBusy, file_lock
from kitshot.platform.portrait_plugin import (
    PLUGIN_PATH,
    FileId,
    GameObservation,
    PortraitPluginDetector,
    UnsafePath,
    checked_stat,
)
from kitshot.platform.portrait_plugin_evidence import (
    ProbeResult,
    clear_result,
    current_combination,
    read_result,
)
from kitshot.platform.portrait_plugin_files import (
    MAX_DLL_BYTES,
    FileEvidence,
    directory_identity,
    inspect_file,
    locked_directories,
    mutation_file,
)
from kitshot.platform.portrait_plugin_windows import UnsafeHandle, game_process_state
from kitshot.setup import portrait_plugin_payload
from kitshot.setup.portrait_plugin_payload import (
    PROBE_LOADER,
    PortraitPluginPayload,
    load_payload,
    probe_revision,
    supports_unpinned_loader,
)
from kitshot.setup.portrait_plugin_records import (
    VERSION,
    Consent,
    DllIdentity,
    Journal,
    Receipt,
    RecordPaths,
    read_consent,
    read_journal,
    read_receipt,
    write_record,
)

_PREVIEW_SECONDS = 300
_PREVIEW_LIMIT = 128


class PluginError(RuntimeError):
    """Typed mutation failure safe for UI translation."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class PluginStatus:
    root: Path | None
    source: str
    build: str | None
    storefront: str | None
    loader: str
    loader_version: str | None = None
    plugin: str = "absent"
    installed_version: str | None = None
    offered_version: str | None = None
    actions: tuple[str, ...] = ()
    reasons: tuple[str, ...] = ()
    show_loader_guide: bool = False
    probe: ProbeResult | None = None
    scope: str = ""
    auto_update: bool = False
    can_recheck: bool = False


@dataclass(frozen=True)
class PluginPreview:
    id: str
    action: str
    root: Path
    target: Path
    staging: Path | None
    rollback: Path | None
    receipt: Path
    journal: Path
    lock: Path
    current_version: str | None
    current_sha256: str | None
    current_size: int | None
    offered_version: str | None
    offered_sha256: str | None
    offered_size: int | None
    restart_required: bool = True
    mode: str = "normal"
    rollback_version: str | None = None
    rollback_sha256: str | None = None
    rollback_size: int | None = None
    preserved_staging: Path | None = None
    other_installation: bool = False


@dataclass(frozen=True)
class _Inspection:
    game: GameObservation
    status: PluginStatus
    paths: RecordPaths | None = None
    directory: FileId | None = None
    target: FileEvidence | None = None
    receipt: Receipt | None = None
    journal: Journal | None = None
    offered: DllIdentity | None = None
    staged: FileEvidence | None = None
    rollback: FileEvidence | None = None
    stage_unreadable: bool = False
    consent: Consent | None = None


@dataclass(frozen=True)
class _Plan:
    preview: PluginPreview
    inspection: _Inspection
    operation: Journal
    expires: float


def _error(exc: Exception) -> PluginError:
    if isinstance(exc, PluginError):
        return exc
    winerror = getattr(exc, "winerror", None)
    if isinstance(exc, LockBusy) or winerror in (32, 33):
        return PluginError("locked")
    if isinstance(exc, (UnsafePath, UnsafeHandle)):
        return PluginError("unsafe_path")
    if isinstance(exc, FileExistsError) or winerror in (80, 183):
        return PluginError("conflict")
    if isinstance(exc, PermissionError) or winerror == 5:
        return PluginError("permission_denied")
    if isinstance(exc, (FileNotFoundError, NotADirectoryError)):
        return PluginError("stale_preview")
    return PluginError("io_error")


def _offer(payload: PortraitPluginPayload | None) -> DllIdentity | None:
    if (
        payload is None
        or not VERSION.fullmatch(payload.version)
        or not 0 < len(payload.data) <= MAX_DLL_BYTES
        or hashlib.sha256(payload.data).hexdigest() != payload.sha256
    ):
        return None
    return DllIdentity(payload.version, len(payload.data), payload.sha256)


def _version(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _pinned_loader(game: GameObservation) -> bool:
    if not game.root or game.loader_version != PROBE_LOADER or game.loader != "ready":
        return False
    try:
        assembly = inspect_file(game.root / "BepInEx/core/BepInEx.Unity.IL2CPP.dll")
    except OSError:
        return False
    return assembly is not None and assembly.sha256 == portrait_plugin_payload.PROBE_LOADER_SHA


def _compatibility(
    game: GameObservation,
    payload: PortraitPluginPayload | None,
) -> tuple[bool, bool]:
    if payload is None or not game.build or not game.build.startswith("27.") or game.reasons:
        return False, False
    revision = probe_revision(payload.version)
    rows = tuple(
        row
        for row in payload.tested
        if (row.storefront, row.arch) == (game.storefront, game.arch)
        and (row.fm_build == game.build or revision)
    )
    if not rows:
        return False, False
    observed = game.loader_version
    if supports_unpinned_loader(payload.version):
        return True, game.loader == "ready"
    if revision:
        return True, all(
            row.loader_version == PROBE_LOADER for row in payload.tested
        ) and _pinned_loader(game)
    return True, observed is not None and any(
        row.loader_version == observed or row.loader_version == observed.split("+", 1)[0]
        for row in rows
    )


def _recovery(
    journal: Journal,
    target: FileEvidence | None,
    receipt: Receipt | None,
    stage: FileEvidence | None,
    rollback: FileEvidence | None,
    stage_unreadable: bool,
) -> str:
    """Determine which recovery actions are safe from known on-disk identities."""
    before = journal.previous
    after = journal.expected_receipt
    stage_conflict = stage_unreadable or (stage is not None and stage.file_id != journal.staged_id)
    if rollback is not None and (before is None or not before.owns(rollback)):
        return "conflict"
    previous_at_target = before is not None and before.owns(target)
    if journal.discarding:
        return (
            "discarding"
            if (target is None and receipt in (before, None))
            or (previous_at_target and rollback is None and receipt == before)
            else "conflict"
        )
    if receipt not in (before, after):
        return "conflict"
    if journal.action == "uninstall":
        if target is None:
            return "complete"
        return "pending" if receipt == before and previous_at_target else "conflict"
    if after is not None and after.owns(target):
        return "complete" if stage is None and not stage_conflict else "conflict"
    if receipt != before:
        return "conflict"
    if journal.action == "install":
        return "pending" if target is None and not stage_conflict else "conflict"
    if (previous_at_target and rollback is None) or (target is None and rollback is not None):
        return "uninstall_only" if stage_conflict else "pending"
    return "conflict"


class PortraitPluginService:
    def __init__(
        self,
        data_dir: Path,
        *,
        detector: PortraitPluginDetector | None = None,
        load_bundle: Callable[[], PortraitPluginPayload | None] = load_payload,
        process_state: Callable[[], str] = game_process_state,
        clock: Callable[[], float] = time.monotonic,
        local_app_data: Path | None = None,
    ) -> None:
        self.data_dir = data_dir.absolute()
        self.detector = detector or PortraitPluginDetector()
        self.load_bundle = load_bundle
        self.process_state = process_state
        self.clock = clock
        self.local_app_data = local_app_data
        # The private launcher rotates snapshots. Only its installation root is stable.
        personal = os.environ.get("KITSHOT_PERSONAL_INSTALLATION")
        edition = "personal" if personal else "standard"
        installation = os.path.normcase(personal or str(PROJECT_ROOT))
        self.owner = hashlib.sha256(
            repr((edition, installation, os.path.normcase(str(self.data_dir)))).encode()
        ).hexdigest()
        self._stopping = threading.Event()
        self._thread: threading.Thread | None = None
        self._scope_nonce = uuid.uuid4().hex
        self._plans: dict[str, _Plan] = {}
        self._plans_lock = threading.Lock()

    def _payload(self) -> PortraitPluginPayload | None:
        try:
            payload = self.load_bundle()
            return payload if _offer(payload) is not None else None
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            return None

    def _process_reason(self) -> str | None:
        try:
            state = self.process_state()
        except OSError:
            return "process_unknown"
        if state == "running":
            return "game_running"
        return None if state == "closed" else "process_unknown"

    @staticmethod
    def _matching_quarantine(
        inspected: _Inspection, probe: ProbeResult | None = None
    ) -> set[tuple[str, str]]:
        consent = inspected.consent
        if not consent or not consent.quarantine:
            return set()
        matches = set()
        digests = {item.sha256 for item in (inspected.target, inspected.offered) if item}
        for digest in digests.intersection(dll for dll, _ in consent.quarantine):
            # The status fragment has already verified the installed fingerprint.
            # An explicit reset must revalidate it under the mutation lock.
            key = (
                probe.combination
                if probe
                and probe.combination
                and inspected.target
                and inspected.target.sha256 == digest
                else current_combination(inspected.game, digest)
            )
            if key and (digest, key) in consent.quarantine:
                matches.add((digest, key))
        return matches

    def status(
        self,
        manual_root: str | Path | None = None,
        configured_root: Path | None = None,
    ) -> PluginStatus:
        inspected = self._inspect(manual_root, configured_root, self._payload())
        status = replace(inspected.status, scope=self._scope(inspected))
        if not status.installed_version or inspected.journal:
            return status
        assert inspected.target and inspected.paths
        if not probe_revision(status.installed_version):
            probe = ProbeResult("legacy")
        else:
            probe = read_result(inspected.game, inspected.target.sha256, self.local_app_data)
        quarantined = self._matching_quarantine(inspected, probe)
        return replace(
            status,
            probe=probe,
            reasons=(*status.reasons, "quarantined") if quarantined else status.reasons,
            can_recheck=bool(status.scope)
            and (probe.state != "legacy" or bool(quarantined))
            and "uninstall" in status.actions,
        )

    @staticmethod
    def _interrupted(inspected: _Inspection) -> bool:
        return bool(
            inspected.consent
            and inspected.journal
            and inspected.status.plugin == "interrupted"
            and inspected.journal.automatic == inspected.consent.token
        )

    def _scope(self, inspected: _Inspection) -> str:
        # Only a displayed, still-owned installation may receive a preference or reset.
        if (
            "other_installation" in inspected.status.reasons
            or (
                not inspected.status.auto_update
                and not self._interrupted(inspected)
                and (not inspected.status.installed_version or inspected.journal)
            )
            or self.detector.host() != "windows"
            or "unsupported_filesystem" in inspected.game.reasons
        ):
            return ""
        token = (self._scope_nonce, inspected.receipt, inspected.consent)
        return hashlib.sha256(repr(token).encode()).hexdigest()

    def _set_auto_update(self, inspected: _Inspection, enabled: bool) -> None:
        paths, game, directory = inspected.paths, inspected.game, inspected.directory
        assert paths and game.root and game.root_id
        consent = inspected.consent
        if enabled and not self._interrupted(inspected):
            if not directory:
                raise PluginError("ineligible")
            # Claim a pre-upgrade receipt for this edition only on explicit enrollment.
            receipt = read_receipt(paths.receipt, game.root, game.root_id)
            if (
                not receipt
                or receipt.owner not in ("", self.owner)
                or not receipt.owns(inspect_file(game.root / PLUGIN_PATH))
            ):
                raise PluginError("conflict")
            if not receipt.owner:
                write_record(paths.receipt, replace(receipt, owner=self.owner))
            if not consent or consent.directory_id != directory:
                consent = Consent(
                    str(game.root), game.root_id, directory, self.owner, uuid.uuid4().hex, True
                )
        if consent:
            interrupted = self._interrupted(inspected)
            # A resumed transaction still needs its token and backup to validate
            # partial staging. A new enrollment cannot revive the former trial.
            policy = (
                replace(consent, trial_combination="")
                if interrupted
                else replace(consent.without_trial(), token=uuid.uuid4().hex)
            )
            write_record(paths.consent, replace(policy, enabled=enabled))
            if not interrupted:
                paths.clear_backup(consent.previous)
            self._scope_nonce = uuid.uuid4().hex

    def reconcile(self) -> None:
        """One safe launch or FM exit. Ordinary display and app updates never call this."""
        from kitshot.setup.portrait_plugin_updates import reconcile

        reconcile(self)

    def start(self, interval: float = 5.0) -> None:
        from kitshot.setup.portrait_plugin_updates import watch

        if self.detector.host() != "windows" or self._thread is not None:
            return
        self._thread = threading.Thread(
            target=watch, args=(self, interval), daemon=True, name="portrait-plugin"
        )
        self._thread.start()

    def stop(self) -> None:
        if self._stopping.is_set():
            return
        self._stopping.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def local_action(
        self,
        action: str,
        scope: str,
        *,
        manual_root: str | Path | None = None,
        configured_root: Path | None = None,
    ) -> None:
        """Act only on the current selection. A form cannot supply a target path."""
        selected = self._inspect(manual_root, configured_root, self._payload())
        paths = selected.paths
        root = selected.game.root
        if not scope or scope != self._scope(selected) or not paths or not root:
            raise PluginError("stale_preview")
        try:
            with locked_directories(paths.lock.parent):
                try:
                    checked_stat(paths.lock, single_link=True)
                except FileNotFoundError:
                    pass
                with file_lock(paths.lock, blocking=False):
                    current = self._inspect(manual_root, configured_root, self._payload())
                    if paths != current.paths or scope != self._scope(current):
                        raise PluginError("stale_preview")
                    if action == "recheck":
                        matches = self._matching_quarantine(current)
                        if (
                            current.journal
                            or not current.status.installed_version
                            or not (matches or probe_revision(current.status.installed_version))
                        ):
                            raise PluginError("ineligible")
                        consent = current.consent
                        if consent and consent.trial and current.target:
                            # Reset must not erase a verified success and thereby
                            # extend rollback eligibility to a later failure.
                            self._check_process()
                            result = read_result(
                                current.game, current.target.sha256, self.local_app_data
                            )
                            if result.state == "assigned":
                                self._check_process()
                                write_record(paths.consent, consent.without_trial())
                                paths.clear_backup(consent.previous)
                                consent = consent.without_trial()
                        clear_result(root, self.local_app_data, self._check_process)
                        if consent and matches:
                            remaining = tuple(
                                pair for pair in consent.quarantine if pair not in matches
                            )
                            write_record(paths.consent, replace(consent, quarantine=remaining))
                    elif action == "disable" and current.status.auto_update:
                        self._set_auto_update(current, False)
                    elif action == "enable" and not current.status.auto_update:
                        self._set_auto_update(current, True)
                    else:
                        raise PluginError("ineligible")
        except (LockBusy, OSError, KeyError, TypeError, ValueError) as exc:
            raise _error(exc) from exc

    def _inspect(
        self,
        manual_root: str | Path | None,
        configured_root: Path | None,
        payload: PortraitPluginPayload | None,
    ) -> _Inspection:
        game = self.detector.inspect(manual_root, configured_root)
        offered = _offer(payload)
        reasons = list(game.reasons)
        supported, loader_tested = _compatibility(game, payload)
        if payload is None:
            reasons.append("payload_unavailable")
        if (
            payload
            and not probe_revision(payload.version)
            and game.build
            and all(row.fm_build != game.build for row in payload.tested)
        ):
            reasons.append("build_untested")
        if game.loader != "ready":
            reasons.append(f"loader_{game.loader}")
        elif supported and not loader_tested:
            reasons.append("loader_untested")
        available = supported and game.loader == "ready" and loader_tested
        status = PluginStatus(
            game.root,
            game.source,
            game.build,
            game.storefront,
            game.loader,
            loader_version=game.loader_version,
            offered_version=offered.version if offered is not None else None,
            reasons=tuple(reasons),
            show_loader_guide=supported and game.loader == "absent",
        )
        if game.root is None or game.root_id is None:
            return _Inspection(game, status)
        root = game.root
        target = root / PLUGIN_PATH
        try:
            paths = RecordPaths.for_root(self.data_dir, root)
            directory = directory_identity(target.parent)
            actual = inspect_file(target)
            receipt = read_receipt(paths.receipt, root, game.root_id)
            journal = read_journal(paths.journal, root, game.root_id)
            other_installation = any(
                item and item.owner not in ("", self.owner) for item in (receipt, journal)
            )
            rollback = (
                inspect_file(journal.rollback) if journal is not None and journal.rollback else None
            )
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            reason = "unsafe_path" if isinstance(exc, UnsafePath) else "local_state_unavailable"
            return _Inspection(game, replace(status, plugin="conflict", reasons=(*reasons, reason)))

        try:
            consent = read_consent(paths.consent)
            if consent and (
                other_installation
                or consent.owner != self.owner
                or Path(consent.root) != root
                or consent.root_id != game.root_id
            ):
                consent = None
        except (OSError, ValueError, TypeError, KeyError, RecursionError):
            consent = None
            reasons.append("local_state_unavailable")
        staged = None
        stage_unreadable = False
        if journal is not None and journal.staging is not None:
            try:
                staged = inspect_file(journal.staging)
            except OSError:
                stage_unreadable = True
        actions: tuple[str, ...] = ()
        installed = receipt.dll.version if receipt is not None and receipt.owns(actual) else None
        if journal is not None:
            phase = _recovery(journal, actual, receipt, staged, rollback, stage_unreadable)
            plugin = (
                "conflict"
                if phase == "conflict" or journal.directory_id != directory
                else "interrupted"
            )
            reasons.append(f"plugin_{plugin}")
            if plugin == "interrupted":
                if phase in ("discarding", "uninstall_only"):
                    actions = ("uninstall",)
                else:
                    if (
                        phase == "complete"
                        or journal.action == "uninstall"
                        or (available and offered == journal.offered)
                    ):
                        actions = (journal.action,)
                    if phase == "pending" and journal.action == "update":
                        actions += ("uninstall",)
        elif actual is None:
            plugin = "missing" if receipt is not None else "absent"
            if receipt is not None:
                actions = ("uninstall",)
                reasons.append("plugin_missing")
            elif available:
                actions = ("install",)
        elif receipt is None or not receipt.owns(actual):
            plugin = "conflict"
            reasons.append("plugin_conflict")
        else:
            actions = ("uninstall",)
            plugin = "current" if offered == receipt.dll else "owned"
            if offered is not None and _version(offered.version) > _version(receipt.dll.version):
                plugin = "update_available"
                if available:
                    actions = ("update", "uninstall")
        if other_installation and plugin != "conflict":
            # A moved Kitshot folder can still prove the file's identity. It cannot
            # assume the former installation's consent or replace its DLL.
            reasons.append("other_installation")
            actions = ("uninstall",) if "uninstall" in actions else ()
            if plugin == "update_available":
                plugin = "owned"
        if self.detector.host() != "windows" or "unsupported_filesystem" in game.reasons:
            actions = ()
        elif reason := self._process_reason():
            actions = ()
            reasons.append(reason)
        status = replace(
            status,
            plugin=plugin,
            auto_update=bool(consent and consent.enabled),
            installed_version=installed,
            actions=actions,
            reasons=tuple(dict.fromkeys(reasons)),
        )
        return _Inspection(
            game,
            status,
            paths,
            directory,
            actual,
            receipt,
            journal,
            offered,
            staged,
            rollback,
            stage_unreadable,
            consent,
        )

    def preview(
        self,
        action: str,
        manual_root: str | Path | None = None,
        configured_root: Path | None = None,
    ) -> PluginPreview:
        inspected = self._inspect(manual_root, configured_root, self._payload())
        status = inspected.status
        root = status.root
        root_id = inspected.game.root_id
        paths = inspected.paths
        if action not in status.actions or root is None or root_id is None or paths is None:
            for reason in ("game_running", "process_unknown", "unsafe_path"):
                if reason in status.reasons:
                    raise PluginError(reason)
            if status.plugin == "conflict":
                raise PluginError("conflict")
            raise PluginError("ineligible")
        operation = inspected.journal or Journal(
            str(root),
            root_id,
            inspected.directory,
            action,
            uuid.uuid4().hex,
            inspected.receipt,
            inspected.offered if action != "uninstall" else None,
            owner=self.owner,
        )
        if inspected.journal is None:
            try:
                for sibling in (operation.staging, operation.rollback):
                    if sibling is not None and inspect_file(sibling) is not None:
                        raise PluginError("conflict")
            except OSError as exc:
                raise _error(exc) from exc
        previous = operation.previous
        expected = operation.expected_receipt
        current = next(
            (
                claim.dll
                for claim in (previous, expected)
                if claim is not None and claim.owns(inspected.target)
            ),
            None,
        )
        parked = (
            previous.dll if previous is not None and previous.owns(inspected.rollback) else None
        )
        mode = "normal"
        staging = operation.staging
        rollback = operation.rollback
        offered = operation.offered
        preserved_staging = None
        if action == "uninstall" and operation.action == "update":
            mode = "discard_update"
            if expected is None or not expected.owns(inspected.staged):
                if inspected.staged is not None or inspected.stage_unreadable:
                    preserved_staging = staging
                staging = None
            rollback = rollback if inspected.rollback is not None else None
            offered = offered if staging is not None else None
        elif action == "uninstall" and inspected.target is None:
            mode = "receipt_only"
        elif inspected.journal is not None:
            mode = (
                "finish_records"
                if expected is not None and expected.owns(inspected.target)
                else "resume"
            )
            if mode == "finish_records":
                staging = None
                rollback = rollback if inspected.rollback is not None else None
        result = PluginPreview(
            uuid.uuid4().hex,
            action,
            root,
            operation.target,
            staging,
            rollback,
            paths.receipt,
            paths.journal,
            paths.lock,
            current.version if current else None,
            current.sha256 if current else None,
            current.size if current else None,
            offered.version if offered else None,
            offered.sha256 if offered else None,
            offered.size if offered else None,
            restart_required=(
                mode in ("normal", "resume", "finish_records")
                or (mode == "discard_update" and current is not None)
            ),
            mode=mode,
            rollback_version=parked.version if parked else None,
            rollback_sha256=parked.sha256 if parked else None,
            rollback_size=parked.size if parked else None,
            preserved_staging=preserved_staging,
            other_installation="other_installation" in status.reasons,
        )
        now = self.clock()
        with self._plans_lock:
            self._plans = {key: plan for key, plan in self._plans.items() if now < plan.expires}
            if len(self._plans) >= _PREVIEW_LIMIT:
                del self._plans[next(iter(self._plans))]
            self._plans[result.id] = _Plan(result, inspected, operation, now + _PREVIEW_SECONDS)
        return result

    def confirm(self, preview_id: str, *, auto_update: bool = False) -> PluginStatus:
        with self._plans_lock:
            plan = self._plans.pop(preview_id, None)
        if plan is None or self.clock() >= plan.expires:
            raise PluginError("stale_preview")
        if auto_update and plan.preview.action != "install":
            raise PluginError("ineligible")
        old = plan.inspection
        paths = old.paths
        assert paths is not None
        root = plan.preview.root
        target = plan.preview.target
        try:
            if self.detector.host() != "windows":
                raise PluginError("ineligible")
            if directory_identity(root) != plan.operation.root_id:
                raise PluginError("stale_preview")
            if RecordPaths.for_root(self.data_dir, root) != paths:
                raise PluginError("unsafe_path")
            try:
                checked_stat(paths.lock, single_link=True)
            except FileNotFoundError:
                pass
            with file_lock(paths.lock, blocking=False):
                guard = target.parent if old.directory is not None else root
                with locked_directories(guard):
                    if reason := self._process_reason():
                        raise PluginError(reason)
                    payload = self._payload()
                    actual = self._inspect(root, None, payload)
                    # An auto/configured preview still refers to its original canonical root.
                    actual = replace(
                        actual,
                        game=replace(actual.game, source=old.game.source),
                        status=replace(actual.status, source=old.status.source),
                    )
                    if "unsafe_path" in actual.status.reasons:
                        raise PluginError("unsafe_path")
                    if actual != old or plan.preview.action not in actual.status.actions:
                        raise PluginError("stale_preview")
                    # A human confirmation supersedes even an interrupted automatic
                    # operation. Persist manual intent before touching the target. A
                    # crash at any subsequent step now requires a fresh confirmation.
                    operation = replace(plan.operation, automatic="")
                    if old.journal is None:
                        self._check_siblings_absent(operation)
                    if old.journal != operation:
                        write_record(paths.journal, operation)
                    # The manual journal blocks automatic recovery even if cleanup
                    # is interrupted before the policy write.
                    if actual.consent:
                        paths.clear_backup(actual.consent.previous)
                    retired = None
                    if plan.preview.action == "update":
                        if actual.consent and actual.consent.trial:
                            write_record(paths.consent, actual.consent.without_trial())
                        elif "local_state_unavailable" in actual.status.reasons:
                            # An unreadable policy cannot confer permission later.
                            # Retire it just as we do on manual reinstall.
                            paths.consent.unlink(missing_ok=True)
                    else:
                        # Reinstall never inherits permission. Retain only known bad
                        # pairs for this owner so a fresh opt-in cannot retry them.
                        if actual.consent and actual.consent.quarantine:
                            retired = replace(
                                actual.consent.without_trial(),
                                enabled=False,
                                token=uuid.uuid4().hex,
                            )
                            write_record(paths.consent, retired)
                        else:
                            paths.consent.unlink(missing_ok=True)
                    if plan.preview.mode == "discard_update":
                        self._discard_update(paths, operation, old)
                    else:
                        self._apply(paths, operation, old, payload)
                    if auto_update:
                        self._set_auto_update(replace(actual, consent=retired), True)
        except (LockBusy, OSError, PluginError, ValueError, KeyError, TypeError) as exc:
            if isinstance(exc, PluginError):
                raise
            raise _error(exc) from exc
        return replace(self.status(root), source=old.status.source)

    @staticmethod
    def _check_siblings_absent(operation: Journal) -> None:
        for sibling in (operation.staging, operation.rollback):
            if sibling is not None and inspect_file(sibling) is not None:
                raise PluginError("conflict")

    def _apply(
        self,
        paths: RecordPaths,
        operation: Journal,
        actual: _Inspection,
        payload: PortraitPluginPayload | None,
    ) -> None:
        phase = _recovery(
            operation,
            actual.target,
            actual.receipt,
            actual.staged,
            actual.rollback,
            actual.stage_unreadable,
        )
        if phase not in ("complete", "pending"):
            raise PluginError("conflict")
        if phase != "complete":
            if operation.action == "uninstall":
                self._remove_target(operation)
            else:
                if payload is None or actual.offered != operation.offered:
                    raise PluginError("stale_preview")
                operation = self._stage(paths, operation, actual.staged, payload)
                try:
                    self._place(operation)
                except OSError as exc:
                    if operation.action == "install" and _error(exc).code == "conflict":
                        self._discard_failed_install(paths, operation)
                    raise
        self._finish(paths, operation)

    def _check_process(self) -> None:
        if reason := self._process_reason():
            raise PluginError(reason)

    def _remove_target(self, operation: Journal) -> None:
        self._check_process()
        previous = operation.previous
        assert previous is not None
        with mutation_file(operation.target) as target:
            if not previous.owns(target.evidence()):
                raise PluginError("conflict")
            self._check_process()
            target.remove()

    def _stage(
        self,
        paths: RecordPaths,
        operation: Journal,
        staged: FileEvidence | None,
        payload: PortraitPluginPayload,
        guard: Callable[[], None] | None = None,
    ) -> Journal:
        stage = operation.staging
        offered = operation.offered
        assert stage is not None and offered is not None
        self._check_process()
        if staged is not None:
            if offered.matches(staged):
                return operation
            with mutation_file(stage) as partial:
                if partial.identity != operation.staged_id or not partial.is_prefix_of(
                    payload.data
                ):
                    raise PluginError("conflict")
                partial.remove()
        if guard:
            guard()
        with mutation_file(stage, create=True) as file:
            begun = replace(operation, staged_id=file.identity)
            write_record(paths.journal, begun)
            if guard:
                guard()
            file.preserve()
            file.write(payload.data)
            if not offered.matches(file.evidence()):
                raise PluginError("io_error")
        return begun

    def _discard_update(self, paths: RecordPaths, operation: Journal, actual: _Inspection) -> None:
        """Uninstall the verified previous DLL and remove only a fully verified stage."""
        self._check_process()
        if not operation.discarding:
            operation = replace(operation, discarding=True)
            write_record(paths.journal, operation)
        expected = operation.expected_receipt
        verified_stage = (
            actual.staged if expected is not None and expected.owns(actual.staged) else None
        )
        sources = (
            (operation.staging, verified_stage, expected),
            (operation.rollback, actual.rollback, operation.previous),
            (operation.target, actual.target, operation.previous),
        )
        with ExitStack() as stack:
            files = []
            for path, evidence, claim in sources:
                if path is not None and evidence is not None:
                    file = stack.enter_context(mutation_file(path))
                    if claim is None or not claim.owns(file.evidence()):
                        raise PluginError("conflict")
                    files.append(file)
            if actual.target is None and inspect_file(operation.target) is not None:
                raise PluginError("conflict")
            self._check_process()
            for file in files:
                file.remove()
        if inspect_file(operation.target) is not None:
            raise PluginError("conflict")
        paths.receipt.unlink(missing_ok=True)
        paths.journal.unlink()

    def _discard_failed_install(self, paths: RecordPaths, operation: Journal) -> None:
        """A foreign file won the slot. Remove only our exclusively created staging file."""
        stage = operation.staging
        after = operation.expected_receipt
        assert stage is not None and after is not None
        if inspect_file(stage) is None:
            return
        self._check_process()
        with mutation_file(stage) as staged:
            if not after.owns(staged.evidence()):
                raise PluginError("conflict")
            staged.remove()
        paths.journal.unlink()

    def _place(self, operation: Journal, guard: Callable[[], None] | None = None) -> None:
        check = guard or self._check_process
        stage = operation.staging
        rollback = operation.rollback
        after = operation.expected_receipt
        assert stage is not None and after is not None
        check()
        with mutation_file(stage) as staged:
            if not after.owns(staged.evidence()):
                raise PluginError("conflict")
            if rollback is None:
                staged.rename(operation.target)
                return
            previous = operation.previous
            assert previous is not None
            if inspect_file(rollback) is not None:
                with mutation_file(rollback) as old:
                    if not previous.owns(old.evidence()):
                        raise PluginError("conflict")
                    staged.rename(operation.target)
                return
            with mutation_file(operation.target) as target:
                if not previous.owns(target.evidence()):
                    raise PluginError("conflict")
                check()
                target.rename(rollback)
                try:
                    check()
                    staged.rename(operation.target)
                except OSError:
                    # No-replace restoration preserves any concurrently created replacement.
                    check()
                    if inspect_file(operation.target) is None:
                        target.rename(operation.target)
                    raise

    def _finish(self, paths: RecordPaths, operation: Journal) -> None:
        receipt = operation.expected_receipt
        if operation.action == "uninstall":
            if inspect_file(operation.target) is not None:
                raise PluginError("conflict")
            paths.receipt.unlink(missing_ok=True)
        elif receipt is not None:
            with mutation_file(operation.target) as target:
                if not receipt.owns(target.evidence()):
                    raise PluginError("conflict")
                write_record(paths.receipt, receipt)
                rollback = operation.rollback
                if rollback is not None and inspect_file(rollback) is not None:
                    self._check_process()
                    with mutation_file(rollback) as old:
                        if operation.previous is None or not operation.previous.owns(
                            old.evidence()
                        ):
                            raise PluginError("conflict")
                        old.remove()
        else:
            raise PluginError("conflict")
        paths.journal.unlink()
