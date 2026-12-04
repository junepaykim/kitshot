"""Assets routes and their app-local helpers."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from threading import Lock
from uuid import uuid4

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from kitshot.core.card import GUNZO, CardSpec
from kitshot.core.settings_values import ASPECTS, MASKED_BACKGROUNDS
from kitshot.persistence import masks
from kitshot.pipeline.cards import card_kits, card_spec
from kitshot.render.picture import published_size
from kitshot.web.dependencies import AppDependencies

THUMB_SIZES = (96, 192, 384)
_PICTURE_SUFFIXES = (".png", ".webp")
_THUMB_PUBLISH_LOCK = Lock()
_KEEP = "private, max-age=86400"
"""A file addressed by its own path never changes (candidates, references)."""
_REVALIDATE = "private, no-cache"
"""A picture addressed by its image ID can change file (a candidate picked by hand), so the
browser asks again each time; an unchanged one costs a 304."""


def _within(path: Path, folder: Path) -> bool:
    try:
        return path.resolve().is_relative_to(folder.resolve())
    except OSError:
        return False


def _etag(path: Path) -> str:
    st = path.stat()
    key = f"{path.resolve()}|{st.st_mtime_ns}|{st.st_size}"
    return '"' + hashlib.sha1(key.encode()).hexdigest()[:20] + '"'


def _matches(if_none_match: str | None, etag: str) -> bool:
    if not if_none_match:
        return False
    tags = {t.strip().removeprefix("W/") for t in if_none_match.split(",")}
    return etag in tags or "*" in tags


CARD_LONG_EDGE = 1024
"""Height of a 건조폼 card shown at full size, as the Detailed group publishes it."""


def make_thumb(
    source: Path,
    size: int | None,
    cache_dir: Path,
    *,
    mask: Path | None = None,
    card: tuple[CardSpec, str] | None = None,
) -> Path:
    """A cached WebP thumbnail of a picture, `size` pixels on its long edge (3:4 pictures are
    `size` high). Masters never change once written; a picked candidate is another file.

    With `card` (the spec and the picture's shape) it is the 건조폼 card FM27 gets, drawn at
    that size, or CARD_LONG_EDGE high without one; a new name or club makes a new file."""
    identity = f"{_etag(source)}|{_etag(mask) if mask is not None else ''}|{size}"
    if card is not None:
        identity += f"|{card[0].published_background(mask is not None)}|{card[1]}"
    key = hashlib.sha1(identity.encode()).hexdigest()[:20]
    dest = cache_dir / (f"{key}-{size}.webp" if size is not None else f"{key}.png")
    if dest.is_file():
        return dest
    from PIL import Image

    cache_dir.mkdir(parents=True, exist_ok=True)
    if card is not None:
        from kitshot.render.card import card_image

        spec, aspect = card
        shape = published_size(size or CARD_LONG_EDGE, ASPECTS.get(aspect, ASPECTS["3:4"]))
        img = card_image(source, shape, spec, mask=mask)
    else:
        with Image.open(source) as im:
            img = im.convert("RGB")
        if mask is not None:
            with Image.open(mask) as matte:
                if matte.size != img.size:
                    raise ValueError("mask dimensions differ from the master")
                img.putalpha(matte.convert("L"))
        if size is not None:
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
    tmp = dest.with_name(f".{dest.name}.{uuid4().hex}.part")
    try:
        if size is None:
            img.save(tmp, format="PNG")
        else:
            img.save(tmp, format="WEBP", quality=85)
        # Keep the first completed encode so concurrent misses cannot replace a file
        # another request is already serving.
        with _THUMB_PUBLISH_LOCK:
            if not dest.is_file():
                try:
                    tmp.replace(dest)
                except PermissionError:
                    # Another process may have published and opened it on Windows.
                    if not dest.is_file():
                        raise
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    data_dir = deps.data_dir
    masters_dir = deps.masters_dir
    thumbs_dir = deps.thumbs_dir
    Conn = deps.connection

    def send_picture(
        path: Path,
        size: int | None,
        if_none_match: str | None = None,
        *,
        mask: Path | None = None,
        card: tuple[CardSpec, str] | None = None,
    ) -> Response:
        """The picture or its thumbnail. With `if_none_match` (a page asking by image ID) the
        browser revalidates by ETag instead of keeping its copy for a day."""
        if not _within(path, masters_dir) or path.suffix not in _PICTURE_SUFFIXES:
            raise HTTPException(404)
        if not path.is_file():
            raise HTTPException(404, "picture file missing")
        if size is not None and size not in THUMB_SIZES:
            raise HTTPException(400, f"size must be one of {THUMB_SIZES}")
        if size is not None or mask is not None or card is not None:
            path = make_thumb(path, size, thumbs_dir, mask=mask, card=card)
        media_type = "image/webp" if path.suffix == ".webp" else "image/png"
        headers = {"Cache-Control": _KEEP}
        if if_none_match is not None:
            headers = {"Cache-Control": _REVALIDATE, "ETag": _etag(path)}
            if _matches(if_none_match, headers["ETag"]):
                return Response(status_code=304, headers=headers)
        if size is not None:
            # Read the small thumbnail before sending headers so Content-Length and
            # the body come from the same bytes.
            return Response(path.read_bytes(), media_type=media_type, headers=headers)
        return FileResponse(path, media_type=media_type, headers=headers)

    @router.get("/pictures/{image_id}")
    def picture(
        image_id: int,
        request: Request,
        size: int | None = None,
        conn: sqlite3.Connection = Conn,
    ) -> Response:
        row = conn.execute(
            "SELECT master_path, career_id, unique_id, aspect FROM images WHERE id = ?",
            (image_id,),
        ).fetchone()
        if row is None or not row["master_path"]:
            raise HTTPException(404)
        asked = request.headers.get("if-none-match", "")
        background = deps.picture_background(conn)
        mask = None
        card = None
        if background == GUNZO:
            card = (picture_card(conn, row["career_id"], row["unique_id"]), row["aspect"])
        if background in MASKED_BACKGROUNDS:
            selected = conn.execute(
                "SELECT source_sha256, mask_path, source_size, source_mtime_ns FROM image_masks"
                " WHERE image_id=? AND master_path=? AND model=? AND status='done'",
                (image_id, row["master_path"], masks.MODEL),
            ).fetchone()
            if selected is not None:
                mask = masks.verified_mask(data_dir, row["master_path"], *selected)
        return send_picture(data_dir / row["master_path"], size, asked, mask=mask, card=card)

    def picture_card(conn: sqlite3.Connection, career_id: int, unique_id: int) -> CardSpec:
        """The person's card as publication draws it: their name and current club."""
        person = conn.execute(
            "SELECT name, club_id FROM players WHERE career_id=? AND unique_id=?",
            (career_id, unique_id),
        ).fetchone()
        settings = deps.settings_now(conn)
        kits = card_kits(settings.paths.data_dir, settings.paths.fm_install_dir)
        if person is None:
            return card_spec(None, None, kits)
        return card_spec(person["name"], person["club_id"], kits)

    @router.get("/files")
    def files(path: str, size: int | None = None) -> Response:
        """A candidate picture, by its path relative to data/ as stored in check results."""
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts or not path.startswith("masters/"):
            raise HTTPException(404)
        return send_picture(data_dir / rel, size)

    return router
