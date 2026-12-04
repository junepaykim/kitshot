"""Human manager actions and read-only verification of the selected FM portrait."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from xml.parsers import expat

from kitshot.core.job_records import Career
from kitshot.core.settings_values import Settings
from kitshot.persistence import portrait_locks, publication
from kitshot.persistence.db import active_career_id
from kitshot.pipeline import manual
from kitshot.pipeline import publish as publisher
from kitshot.pipeline.manual_common import (
    SettingsReader,
    _action_transaction,
    _player,
    require_selection,
)
from kitshot.pipeline.picture_history import _restore_selection
from kitshot.pipeline.reclassification import classify_and_plan


@dataclass(frozen=True, slots=True)
class PortraitPublication:
    state: str
    selection: int | str | None = None
    """AI image ID or the digest of the selected custom upload."""
    relative_path: Path | None = None


_MAX_CONFIG_BYTES = 64 * 1024 * 1024


def _mapped(png: Path, uid: int) -> bool:
    """Read both FM aliases in one bounded pass, including validation of the document tail."""
    targets = {f"graphics/pictures/person/{alias}/portrait" for alias in (str(uid), f"r-{uid}")}
    found: set[str] = set()
    elements: list[tuple[str, str | None]] = []
    parser = expat.ParserCreate()

    def start(name: str, attrs: dict[str, str]) -> None:
        if len(elements) >= 64:
            raise ValueError("unexpected nesting in FM pack")
        if (
            name == "record"
            and len(elements) == 2
            and elements[0][0] == "record"
            and elements[1] == ("list", "maps")
            and attrs.get("to") in targets
        ):
            source = attrs.get("from", "").replace("\\", "/")
            if not source or PureWindowsPath(source).anchor:
                raise ValueError("expected a relative FM portrait name")
            path = publisher.portrait_png(png.parent, source)
            if path.resolve() != png.resolve():
                raise ValueError("conflicting FM portrait mapping")
            found.add(attrs["to"])
        elements.append((name, attrs.get("id")))

    def reject_doctype(*args: object) -> None:
        raise ValueError("unexpected document type")

    parser.StartElementHandler = start
    parser.EndElementHandler = lambda _: elements.pop()
    parser.StartDoctypeDeclHandler = reject_doctype
    try:
        config = png.parent / "config.xml"
        if not config.is_file() or config.stat().st_size > _MAX_CONFIG_BYTES:
            return False
        with config.open("rb") as stream:
            size = 0
            while chunk := stream.read(65536):
                size += len(chunk)
                if size > _MAX_CONFIG_BYTES:
                    return False
                parser.Parse(chunk, False)
            parser.Parse(b"", True)
    except (OSError, expat.ExpatError, ValueError, LookupError, RuntimeError):
        return False
    return found == targets


def publication_state(
    conn: sqlite3.Connection, settings: Settings, career: Career, uid: int
) -> PortraitPublication:
    row = conn.execute(
        "SELECT p.pin, i.id, i.published_path, cp.digest, cp.published FROM players p"
        " LEFT JOIN images i ON i.career_id=p.career_id AND i.unique_id=p.unique_id AND i.is_current=1"
        " LEFT JOIN custom_portraits cp ON cp.career_id=p.career_id AND cp.unique_id=p.unique_id"
        " WHERE p.career_id=? AND p.unique_id=?",
        (career.id, uid),
    ).fetchone()
    selection = (row["digest"] or row["id"]) if row else None
    fm = settings.paths.fm_user_dir
    if fm is None:
        return PortraitPublication("no_folder", selection)
    active = active_career_id(conn) == career.id
    if selection is None:
        return PortraitPublication("nothing" if active else "inactive")
    if row["digest"]:
        folder = publisher.custom_pack_dir(fm)
        name = publisher.custom_name(uid, row["digest"])
    else:
        folder = publisher.pack_dir(fm, career.key)
        name = uid
    png = publisher.portrait_png(folder, name)
    if not active:
        state = "inactive"
    elif row["digest"] is None and row["pin"] == "never":
        state = "never"
    elif not (row["published"] if row["digest"] else row["published_path"]) or (
        row["digest"] is None
        and publication.pending(conn)
        and publisher.publication_needs_reconciliation(
            conn,
            career.id,
            settings.facepacks.ignore_at_my_club,
            selected=(uid,),
            data_dir=settings.paths.data_dir,
        )
    ):
        state = "pending"
    elif row["digest"] is None and Path(row["published_path"]) != png:
        state = "stale"
    elif not png.is_file():
        state = "file_missing"
    elif not _mapped(png, uid):
        state = "mapping_missing"
    else:
        state = "published"
    return PortraitPublication(state, selection, png.relative_to(fm))


@dataclass(frozen=True, slots=True)
class ManagerAction:
    uid: int
    image_id: int | None = None
    version: int | None = None
    publication: publisher.PublishReport | None = None


def generate(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    manual.generate(
        conn,
        career_id,
        [uid],
        settings,
        manager_request=True,
        active_only=active_only,
        read_settings=read_settings,
    )
    return ManagerAction(uid)


def enable(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    manual.set_pin(
        conn,
        career_id,
        [uid],
        None,
        settings,
        enable_manager=True,
        active_only=active_only,
        read_settings=read_settings,
    )
    return ManagerAction(uid)


def keep(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int,
    settings: Settings,
    *,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    version = manual.lock_portrait(
        conn,
        career_id,
        uid,
        image_id,
        settings,
        manager_only=True,
        active_only=active_only,
        read_settings=read_settings,
    )
    return ManagerAction(uid, image_id, version)


def unlock(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        p = _player(conn, career_id, uid, manager_only=True)
        portrait_locks.clear(conn, career_id, uid)
        classify_and_plan(conn, career_id, current, only=(uid,))
        return ManagerAction(uid, p["image_id"])


def choose(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int,
    settings: Settings,
    *,
    expected_current: int | None,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    if image_id == expected_current:
        return keep(
            conn,
            career_id,
            uid,
            image_id,
            settings,
            active_only=active_only,
            read_settings=read_settings,
        )
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        p = _player(conn, career_id, uid, manager_only=True)
        require_selection(p, expected_current)
        version = _restore_selection(conn, career_id, uid, image_id, current, p, lock=True)
        key = conn.execute("SELECT key FROM careers WHERE id=?", (career_id,)).fetchone()[0]
    report = publisher.publish_pack(conn, current, career_id, key, read_settings=read_settings)
    return ManagerAction(uid, image_id, version, report)


def publish(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    expected_image_id: int | str,
    settings: Settings,
    *,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    """Retry the selected export. Always require the active career, including after lock waits."""

    def checked_target() -> tuple[Settings, str]:
        with _action_transaction(conn, career_id, True, settings, read_settings) as current:
            p = _player(conn, career_id, uid, manager_only=True)
            require_selection(p, expected_image_id)
            if p["image_id"] is None and not p["custom_portrait"]:
                raise manual.ManualError(
                    f"{p['name']} has no picture", "no_current", name=p["name"]
                )
            if current.paths.fm_user_dir is None:
                raise publisher.FolderNotSetError()
            key = conn.execute("SELECT key FROM careers WHERE id=?", (career_id,)).fetchone()[0]
            return current, key

    current, key = checked_target()

    def recheck() -> None:
        # A sync or another portrait action may have won while we waited for the publisher.
        _, latest_key = checked_target()
        if latest_key != key:
            raise manual.CareerChanged()

    report = publisher.publish_pack(
        conn, current, career_id, key, read_settings=read_settings, before_publish=recheck
    )
    return ManagerAction(
        uid, expected_image_id if isinstance(expected_image_id, int) else None, publication=report
    )
