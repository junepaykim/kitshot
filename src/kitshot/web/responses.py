"""Local redirect targets and the UI's message-bearing 303 responses."""

from urllib.parse import quote, urlsplit

from fastapi import Request
from fastapi.responses import RedirectResponse
from starlette.datastructures import FormData


def _safe_next(target: str | None, fallback: str) -> str:
    """A local path to go back to; anything else (another site) falls back."""
    if not target:
        return fallback
    parts = urlsplit(target)
    if parts.scheme or parts.netloc or not target.startswith("/") or target.startswith("//"):
        return fallback
    return target


def back_to(form: FormData, default: str) -> str:
    return _safe_next(str(form.get("next") or ""), default)


def wants_json(request: Request) -> bool:
    return "application/json" in request.headers.get("accept", "")


def _with_message(url: str, msg: str | None = None, err: str | None = None) -> str:
    parts = urlsplit(url)
    params = [p for p in parts.query.split("&") if p and not p.startswith(("msg=", "err="))]
    if msg:
        params.append(f"msg={quote(msg)}")
    if err:
        params.append(f"err={quote(err)}")
    return parts._replace(query="&".join(params)).geturl()


def _redirect(url: str, msg: str | None = None, err: str | None = None) -> RedirectResponse:
    return RedirectResponse(_with_message(url, msg, err), status_code=303)
