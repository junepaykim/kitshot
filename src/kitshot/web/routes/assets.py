"""Assets routes and their app-local helpers."""

from __future__ import annotations

import hashlib
import io
import re
import sqlite3
from functools import partial
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response

from kitshot.core.card import GUNZO, CardSpec, CardStyle
from kitshot.core.settings_values import ASPECTS, MASKED_BACKGROUNDS
from kitshot.persistence import masks
from kitshot.pipeline import retention_paths
from kitshot.pipeline.cards import card_kits
from kitshot.render.picture import published_size
from kitshot.web import thumbnail_identity
from kitshot.web.dependencies import AppDependencies

THUMB_SIZES = (96, 192, 384)
_PICTURE_SUFFIXES = (".png", ".webp")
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


def thumb_name(
    source: Path,
    size: int | None,
    *,
    mask: Path | None = None,
    card: tuple[CardSpec, str] | None = None,
) -> str:
    """The cache entry for a derived picture, named by everything that shapes it: the
    source's (and matte's) path, time and size, the size asked for and the card's look. A new
    name or club, a new matte or a picked candidate makes a new entry."""
    identity = f"{_etag(source)}|{_etag(mask) if mask is not None else ''}|{size}"
    if card is not None:
        identity += f"|{card[0].published_background(mask is not None)}|{card[1]}"
    key = hashlib.sha1(identity.encode()).hexdigest()[:20]
    return f"{key}-{size}.webp" if size is not None else f"{key}.png"


def render_thumb(
    source: Path,
    size: int | None,
    *,
    mask: Path | None = None,
    card: tuple[CardSpec, str] | None = None,
) -> bytes:
    """A WebP thumbnail of a picture, `size` pixels on its long edge (3:4 pictures are
    `size` high), or a PNG at full size.

    With `card` (the spec and the picture's shape) it is the 건조폼 card FM27 gets, drawn at
    that size, or CARD_LONG_EDGE high without one."""
    from PIL import Image

    if card is not None:
        from kitshot.render.card import card_image

        spec, aspect = card
        shape = published_size(size or CARD_LONG_EDGE, ASPECTS.get(aspect, ASPECTS["3:4"]))
        img = card_image(
            source, shape, spec, mask=mask if spec.style == CardStyle.LEGACY_BORDERED else None
        )
    else:
        with Image.open(source) as im:
            img = im.convert("RGBA" if "A" in im.getbands() else "RGB")
        if mask is not None:
            with Image.open(mask) as matte:
                if matte.size != img.size:
                    raise ValueError("mask dimensions differ from the master")
                img.putalpha(matte.convert("L"))
        if size is not None:
            img.thumbnail((size, size), Image.Resampling.LANCZOS)
    out = io.BytesIO()
    if size is None:
        img.save(out, format="PNG")
    else:
        img.save(out, format="WEBP", quality=85)
    return out.getvalue()


class _SourceChanged(Exception):
    """An encoder observed a file replacement and must discard its pixels."""


def _render_checked(item: thumbnail_identity.Rendition, size: int) -> bytes:
    try:
        body = render_thumb(item.source, size, mask=item.mask, card=item.card)
    except OSError:
        if not item.files_match():
            raise _SourceChanged from None
        raise
    if not item.files_match():
        raise _SourceChanged
    return body


def create_router(deps: AppDependencies) -> APIRouter:
    router = APIRouter()
    data_dir = deps.data_dir
    masters_dir = deps.masters_dir
    thumbs = deps.thumbs
    Conn = deps.connection

    def send_picture(
        path: Path,
        size: int | None,
        if_none_match: str | None = None,
        *,
        mask: Path | None = None,
        card: tuple[CardSpec, str] | None = None,
        folder: Path = masters_dir,
        filename: str | None = None,
    ) -> Response:
        """The picture or its thumbnail. With `if_none_match` (a page asking by image ID) the
        browser revalidates by ETag instead of keeping its copy for a day."""
        if not _within(path, folder) or path.suffix not in _PICTURE_SUFFIXES:
            raise HTTPException(404)
        if not path.is_file():
            raise HTTPException(404, "picture file missing")
        if size is not None and size not in THUMB_SIZES:
            raise HTTPException(400, f"size must be one of {THUMB_SIZES}")
        if size is not None or mask is not None or card is not None:
            return send_derived(path, size, if_none_match, mask=mask, card=card)
        media_type = "image/webp" if path.suffix == ".webp" else "image/png"
        headers = {"Cache-Control": _KEEP}
        if if_none_match is not None:
            headers = {"Cache-Control": _REVALIDATE, "ETag": _etag(path)}
            if _matches(if_none_match, headers["ETag"]):
                return Response(status_code=304, headers=headers)
        return FileResponse(path, media_type=media_type, headers=headers, filename=filename)

    def send_derived(
        path: Path,
        size: int | None,
        if_none_match: str | None,
        *,
        mask: Path | None,
        card: tuple[CardSpec, str] | None,
    ) -> Response:
        """A thumbnail, cutout or card from the bounded cache. Its name is its ETag: an
        unchanged picture is a 304 without even a cache lookup."""
        name = thumb_name(path, size, mask=mask, card=card)
        headers = {"Cache-Control": _KEEP}
        if if_none_match is not None:
            headers = {"Cache-Control": _REVALIDATE, "ETag": f'"{name.split(".")[0]}"'}
            if _matches(if_none_match, headers["ETag"]):
                return Response(status_code=304, headers=headers)
        body = thumbs.get(name, lambda: render_thumb(path, size, mask=mask, card=card))
        # Content-Length and the body come from the same already-read bytes, even if the
        # entry's generation is retired while the response is sent.
        media_type = "image/webp" if name.endswith(".webp") else "image/png"
        return Response(body, media_type=media_type, headers=headers)

    def send_archive(
        row: sqlite3.Row, request: Request, size: int | None, *, download: bool = False
    ) -> Response:
        try:
            path = retention_paths.archive_file(
                data_dir, row["archive_path"], row["key"], row["retention_owner"], row["id"]
            )
        except (ValueError, OSError):
            raise HTTPException(404) from None
        filename = f"kitshot-{row['unique_id']}-v{row['version']}.webp" if download else None
        return send_picture(
            path,
            size,
            request.headers.get("if-none-match", ""),
            folder=data_dir / "archives",
            filename=filename,
        )

    @router.get("/pictures/{image_id}/download")
    def download_archive(
        image_id: int, request: Request, conn: sqlite3.Connection = Conn
    ) -> Response:
        row = conn.execute(
            "SELECT i.id,i.unique_id,i.version,i.archive_path,i.retention_owner,c.key"
            " FROM images i JOIN careers c ON c.id=i.career_id"
            " WHERE i.id=? AND i.storage_state='archived'",
            (image_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(404)
        return send_archive(row, request, None, download=True)

    @router.get("/pictures/{image_id}")
    def picture(
        image_id: int,
        request: Request,
        size: int | None = None,
        conn: sqlite3.Connection = Conn,
    ) -> Response:
        token = request.query_params.get("v", "")
        if token.startswith(("t1-", "u1-")):
            if size not in THUMB_SIZES:
                raise HTTPException(400, f"size must be one of {THUMB_SIZES}")
            stale = HTTPException(404, "thumbnail changed", headers={"Cache-Control": "no-store"})
            match = re.fullmatch(r"[tu]1-([0-9a-f]{32})\.[0-9a-f]{32}-(\d+)", token)
            if not match or match[2] != str(size):
                raise stale

            # If the source is replaced between lookup and encode, reselect the active
            # record once. Only bytes verified against their own key enter either cache.
            for _attempt in range(2):
                item = thumbnail_identity.renditions(
                    deps, conn, (image_id,), deps.picture_background(conn), verify_mask=True
                ).get(image_id)
                if item is None or match[1] != item.scope or not _within(item.source, masters_dir):
                    raise stale
                if item.mask is not None and not _within(item.mask, data_dir / "masks"):
                    raise stale
                name = f"{item.disk_revision[:20]}-{size}.webp"
                fresh = item.verified and token == item.token(size)
                headers = {
                    "ETag": f'"{token}"' if fresh else f'"{name}"',
                    "Cache-Control": "private, max-age=60" if fresh else _REVALIDATE,
                }
                if _matches(request.headers.get("if-none-match"), headers["ETag"]):
                    return Response(status_code=304, headers=headers)

                try:
                    body = thumbs.get(name, partial(_render_checked, item, size))
                except _SourceChanged:
                    continue
                return Response(body, media_type="image/webp", headers=headers)
            raise stale
        row = conn.execute(
            "SELECT i.id,i.master_path,i.career_id,i.unique_id,i.aspect,i.storage_state,"
            " i.archive_path,i.retention_owner,i.version,c.key,i.published_background,i.render,"
            " i.seed,i.apply_seq,i.check_result,p.name,p.club_id"
            " FROM images i JOIN careers c ON c.id=i.career_id"
            " LEFT JOIN players p ON p.career_id=i.career_id AND p.unique_id=i.unique_id"
            " WHERE i.id=? AND i.storage_state IN ('full','archived')",
            (image_id,),
        ).fetchone()
        if row is None:
            raise HTTPException(404)
        if row["storage_state"] == "archived":
            return send_archive(row, request, size)
        if not row["master_path"]:
            raise HTTPException(404)
        asked = request.headers.get("if-none-match", "")
        background = deps.picture_background(conn)
        mask = None
        card = None
        if background in MASKED_BACKGROUNDS:
            selected = conn.execute(
                "SELECT source_sha256, mask_path, source_size, source_mtime_ns FROM image_masks"
                " WHERE image_id=? AND master_path=? AND model=? AND status='done'",
                (image_id, row["master_path"], masks.MODEL),
            ).fetchone()
            if selected is not None:
                mask = masks.verified_mask(data_dir, row["master_path"], *selected)
        master = data_dir / row["master_path"]
        if background == GUNZO:
            if not _within(master, masters_dir) or master.suffix not in _PICTURE_SUFFIXES:
                raise HTTPException(404)
            try:
                source_stamp = thumbnail_identity._stamp(master)
            except OSError:
                raise HTTPException(404) from None
            mask_stamp = None
            if mask is not None:
                try:
                    mask_stamp = thumbnail_identity._stamp(mask)
                    if not thumbnail_identity.valid_card_mask(
                        master.resolve(), source_stamp, mask, mask_stamp
                    ):
                        mask = None
                        mask_stamp = None
                except OSError:
                    mask = None
            settings = deps.settings_now(conn)
            kits = card_kits(settings.paths.data_dir, settings.paths.fm_install_dir)
            card = (
                thumbnail_identity.picture_card(
                    row, kits, master.resolve(), mask, source_stamp, mask_stamp
                ),
                row["aspect"],
            )
        return send_picture(master, size, asked, mask=mask, card=card)

    @router.get("/files")
    def files(path: str, size: int | None = None) -> Response:
        """A candidate picture, by its path relative to data/ as stored in check results."""
        rel = Path(path)
        if rel.is_absolute() or ".." in rel.parts or not path.startswith("masters/"):
            raise HTTPException(404)
        return send_picture(data_dir / rel, size)

    return router
