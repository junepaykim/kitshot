"""Human manager actions and read-only verification of the selected FM portrait."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from xml.parsers import expat

from kitshot.core.classify import Group
from kitshot.core.job_records import Career
from kitshot.core.manager_studio import (
    GENDERS,
    MAX_CUSTOM_PRESETS,
    StudioSettings,
    normalize_preset_name,
    normalize_prompt,
)
from kitshot.core.settings_values import ASPECTS, Settings
from kitshot.persistence import club_queries, jobs, portrait_locks, publication, studio_presets
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.image_store import manual_encode_lock
from kitshot.persistence.portrait_mutation import portrait_mutation
from kitshot.pipeline import custom_portraits, manual
from kitshot.pipeline import publish as publisher
from kitshot.pipeline.manual_common import (
    SettingsReader,
    _action_transaction,
    _player,
    _refusal,
    _refused,
    _require_ai_portrait,
    _require_idle,
    _set_pin,
    request_rank,
    require_selection,
)
from kitshot.pipeline.picture_history import (
    _pick_checked_candidate,
    _require_checked_master,
    _restore_selection,
)
from kitshot.pipeline.reclassification import classify_and_plan, current_group


@dataclass(frozen=True, slots=True)
class PortraitPublication:
    state: str
    selection: int | str | None = None
    """AI image ID or the digest of the selected custom upload."""
    relative_path: Path | None = None


DRAFT_COUNTS = (1, 2, 4, 8)
DEFAULT_DRAFT_COUNT = 4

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
            ignore_everywhere=settings.facepacks.ignore_everywhere,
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


def _require_enabled(p: sqlite3.Row) -> None:
    if p["pin"] == "never":
        raise manual.ManualError("Enable manager portraits first.", "enable_manager_first")


def studio_person(conn: sqlite3.Connection, career_id: int, uid: int) -> sqlite3.Row:
    return _player(conn, career_id, uid, manager_only=True)


def draw_drafts(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    studio: StudioSettings,
    drafts: int,
    settings: Settings,
    *,
    new_face: bool = False,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    with _action_transaction(conn, career_id, active_only, settings, read_settings) as current:
        p = _player(conn, career_id, uid, manager_only=True)
        if type(drafts) is not int or drafts not in DRAFT_COUNTS:
            raise manual.ManualError("Choose 1, 2, 4, or 8 drafts.", "draft_count")
        if studio.gender not in GENDERS:
            raise manual.ManualError("Choose a gender.", "studio_gender")
        _require_enabled(p)
        _require_idle(p)
        if why := _refusal(p):
            raise _refused(why, name=p["name"])
        has_sheet = conn.execute(
            "SELECT 1 FROM traits WHERE career_id=? AND unique_id=? LIMIT 1", (career_id, uid)
        ).fetchone()
        kind = "initial" if not has_sheet else "reroll" if new_face else "redraw"
        group = current_group(conn, career_id, uid, current) or p["image_group"] or Group.A
        club_queries.store_studio(conn, career_id, uid, studio)
        jobs.queue_manual(
            conn,
            career_id,
            p,
            kind,
            group,
            request_rank(),
            "requested: studio drafts",
            current,
            drafts=drafts,
        )
        classify_and_plan(conn, career_id, current, only=(uid,))
    return ManagerAction(uid)


def _pin_explicit_choice(
    conn: sqlite3.Connection, career_id: int, uid: int, settings: Settings
) -> None:
    reason = publisher.withheld_reason(
        conn,
        career_id,
        uid,
        settings.facepacks.ignore_at_my_club,
        settings.paths.data_dir,
        ignore_everywhere=settings.facepacks.ignore_everywhere,
    )
    if reason in {"game_photo", "facepack", "my_club_manual"}:
        group = _player(conn, career_id, uid)["image_group"]
        _set_pin(conn, career_id, uid, group)
        classify_and_plan(conn, career_id, settings, only=(uid,))


def choose_draft(
    conn: sqlite3.Connection,
    career_id: int,
    career_key: str,
    uid: int,
    image_id: int,
    attempt: int,
    index: int,
    settings: Settings,
    *,
    expected_current: int | None,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    with (
        manual_encode_lock(settings.paths.data_dir, settings.paths.fm_user_dir) as marker,
        _action_transaction(conn, career_id, active_only, settings, read_settings) as current,
        portrait_mutation(conn, career_id, uid) as mutation,
    ):
        p = _player(conn, career_id, uid, manager_only=True)
        require_selection(p, expected_current)
        _require_enabled(p)
        _require_ai_portrait(p)
        _require_idle(p)
        if not conn.execute(
            "SELECT 1 FROM careers WHERE id=? AND key=?", (career_id, career_key)
        ).fetchone():
            raise manual.CareerChanged()
        img = conn.execute(
            "SELECT * FROM images WHERE career_id=? AND unique_id=? AND id=? AND held='studio'"
            " AND storage_state='full' AND (retention_owner IS NULL OR retention_owner=?)",
            (career_id, uid, image_id, mutation.owner),
        ).fetchone()
        if img is None:
            raise manual.ManualError("This studio picture is unavailable.", "picture_changed")
        _require_checked_master(img, current.paths.data_dir)
        _pick_checked_candidate(
            conn,
            current.paths.data_dir,
            marker,
            img,
            attempt,
            index,
            mutation,
            refuse_published=False,
        )
        version = _restore_selection(
            conn, career_id, uid, image_id, current, p, mutation, lock=True, allow_current=True
        )
        _pin_explicit_choice(conn, career_id, uid, current)
        publication.mark_worker_due(conn, career_id)
    report = publisher.publish_pack(
        conn, current, career_id, career_key, read_settings=read_settings
    )
    return ManagerAction(uid, image_id, version, report)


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
        with portrait_mutation(conn, career_id, uid) as mutation:
            if p["locked_image_id"] is not None:
                mutation.include(p["locked_image_id"])
            portrait_locks.clear(conn, career_id, uid)
            classify_and_plan(conn, career_id, current, only=(uid,))
        return ManagerAction(uid, p["image_id"])


def import_portrait(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    data: bytes,
    settings: Settings,
    *,
    expected_current: int | str | None,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    def checked_shape(current: Settings) -> tuple[int, tuple[int, int]]:
        p = _player(conn, career_id, uid, manager_only=True)
        require_selection(p, expected_current)
        if current.paths.fm_user_dir is None:
            raise publisher.FolderNotSetError()
        group = p["group_name"] or p["image_group"] or Group.A
        return current.groups.published_sizes()[group], ASPECTS[current.picture.aspect]

    if active_career_id(conn) != career_id:
        raise manual.CareerChanged()
    shape = checked_shape(settings)
    for _ in range(3):
        # Decode, orient and resize outside the write lock, including after a settings change.
        png = custom_portraits.normalize_picture(data, manager_shape=shape)
        with _action_transaction(conn, career_id, True, settings, read_settings) as current:
            latest_shape = checked_shape(current)
            if latest_shape == shape:
                digest = custom_portraits.select_custom(conn, current, career_id, uid, png)
                break
            shape = latest_shape
    else:
        raise manual.ManualError(
            "The portrait dimensions changed during import.", "picture_changed"
        )
    assert digest is not None
    try:
        return publish(conn, career_id, uid, digest, current, read_settings=read_settings)
    except sqlite3.Error as exc:
        raise custom_portraits.PublicationPendingError(str(exc)) from exc


def choose(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int | str,
    settings: Settings,
    *,
    expected_current: int | str | None,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    if isinstance(image_id, int) and image_id == expected_current:
        return keep(
            conn,
            career_id,
            uid,
            image_id,
            settings,
            active_only=active_only,
            read_settings=read_settings,
        )
    return _choose(
        conn, career_id, uid, image_id, settings, expected_current, active_only, read_settings
    )


def revert(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    settings: Settings,
    *,
    expected_current: int | str | None,
    active_only: bool = True,
    read_settings: SettingsReader | None = None,
) -> ManagerAction:
    return _choose(
        conn, career_id, uid, None, settings, expected_current, active_only, read_settings
    )


def _choose(
    conn: sqlite3.Connection,
    career_id: int,
    uid: int,
    image_id: int | str | None,
    settings: Settings,
    expected_current: int | str | None,
    active_only: bool,
    read_settings: SettingsReader | None,
) -> ManagerAction:
    with (
        _action_transaction(conn, career_id, active_only, settings, read_settings) as current,
        portrait_mutation(conn, career_id, uid) as mutation,
    ):
        p = _player(conn, career_id, uid, manager_only=True)
        require_selection(p, expected_current)
        if image_id is None:
            previous = club_queries.applied_history(
                conn, career_id, uid, current.paths.data_dir, limit=1
            )
            if not previous:
                raise manual.ManualError("There is no previous picture.", "no_previous")
            image_id = previous[0].get("digest") or previous[0]["id"]
        if isinstance(image_id, str):
            saved = club_queries.fetch_manager_import(conn, career_id, uid, image_id)
            if saved is None:
                raise manual.ManualError("This upload is unavailable.", "picture_changed")
            if current.paths.fm_user_dir is None:
                raise publisher.FolderNotSetError()
            custom_portraits.store_custom_selection(conn, current, career_id, uid, saved, mutation)
            version = None
        else:
            had_custom = bool(p["custom_portrait"])
            if had_custom:
                custom_portraits.store_custom_selection(
                    conn, current, career_id, uid, None, mutation, restore_underlying=False
                )
                p = _player(conn, career_id, uid, manager_only=True)
            version = _restore_selection(
                conn,
                career_id,
                uid,
                image_id,
                current,
                p,
                mutation,
                lock=True,
                allow_current=had_custom,
                replacing_upload=had_custom,
            )
            _pin_explicit_choice(conn, career_id, uid, current)
        key = conn.execute("SELECT key FROM careers WHERE id=?", (career_id,)).fetchone()[0]
    report = publisher.publish_pack(conn, current, career_id, key, read_settings=read_settings)
    return ManagerAction(uid, image_id if isinstance(image_id, int) else None, version, report)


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

    def checked_target(expected_key: str | None = None) -> tuple[Settings, str]:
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
            if expected_key is not None:
                if key != expected_key:
                    raise manual.CareerChanged()
                if not p["custom_portrait"]:
                    _pin_explicit_choice(conn, career_id, uid, current)
            return current, key

    current, key = checked_target()

    def recheck() -> None:
        # A sync or another portrait action may have won while we waited for the publisher.
        checked_target(expected_key=key)

    report = publisher.publish_pack(
        conn, current, career_id, key, read_settings=read_settings, before_publish=recheck
    )
    return ManagerAction(
        uid, expected_image_id if isinstance(expected_image_id, int) else None, publication=report
    )


def list_presets(conn: sqlite3.Connection) -> list[dict]:
    return studio_presets.list_custom(conn)


def create_preset(conn: sqlite3.Connection, name: str, prompt: str) -> dict:
    name, prompt = normalize_preset_name(name), normalize_prompt(prompt)
    if not name:
        raise manual.ManualError("Enter a preset name.", "preset_name")
    if not prompt:
        raise manual.ManualError("An empty prompt can't be saved as a preset.", "preset_prompt")
    with transaction(conn):
        saved = list_presets(conn)
        if any(p["name"].casefold() == name.casefold() for p in saved):
            raise manual.ManualError("A preset with this name exists.", "preset_exists")
        if len(saved) >= MAX_CUSTOM_PRESETS:
            raise manual.ManualError("Too many presets.", "preset_limit", count=MAX_CUSTOM_PRESETS)
        return studio_presets.insert(conn, name, prompt)


def delete_preset(conn: sqlite3.Connection, preset_id: int) -> None:
    with transaction(conn):
        if not studio_presets.delete(conn, preset_id):
            raise manual.ManualError("Preset not found.", "preset_missing")
