"""The web app on made-up players for HTTP tests, with a worker driven step by step."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from factories import (
    ABROAD,
    MANUAL_MODE,
    NEWGEN,
    PLAIN_PERSONALITY,
    RIVAL,
    WOMENS,
    player,
    snapshot,
)
from fakes import FakeRenderer, FakeTagger
from fastapi.testclient import TestClient
from httpx import Response

from kitshot.core.records import PlayerRecord
from kitshot.datasource.kits import load_kits
from kitshot.persistence import db
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline.sync import run_sync
from kitshot.runtime.contracts import WorkerStatus
from kitshot.runtime.worker_service import WorkerService
from kitshot.web.app import AppContext, create_app

BASE = "http://127.0.0.1:8765"
KOREAN_WINDOWS = {"Accept-Language": "ko-KR,ko;q=0.9,en-US;q=0.8,en;q=0.7"}


MINE = 1001  # my club: A
STAR = 1002  # pre-existing at another club: hand-picked only
B_NEWGEN = NEWGEN + 2  # rival in my league, CA 90, PA 152: B
WOMAN = NEWGEN + 6  # women's club
ABROAD_KID = NEWGEN + 8  # abroad, CA 120: in no group until B's bar drops


def players_world() -> list[PlayerRecord]:
    return [
        player(MINE, name="Mine Player", age=29),
        player(
            STAR,
            name="Famous Striker",
            ca=185,
            pa=190,
            club_id=ABROAD,
            personality=replace(PLAIN_PERSONALITY, pressure=17, temperament=4),
        ),
        player(B_NEWGEN, name="Rival Kid", ca=90, pa=152, club_id=RIVAL),
        player(WOMAN, name="Womens Player", ca=100, pa=190, club_id=WOMENS),
        player(ABROAD_KID, name="Abroad Kid", ca=120, pa=130, club_id=ABROAD),
    ]


def synced(config_file: Path, world: Sequence[PlayerRecord], *, shares: bool = False) -> Path:
    """The database of a career synced from `world`. My league's cutoffs are numbers set by
    hand (Manual) unless `shares`: the made-up leagues hold too few candidates for shares."""
    conn = db.connect(load_settings(defaults_path=config_file).paths.db_path)
    settings = load_settings(conn, config_file)
    if not shares:
        settings = set_overrides(conn, MANUAL_MODE, config_file)
    run_sync(conn, snapshot(list(world)), settings, save_file="career.fm")
    conn.close()
    return settings.paths.db_path


def fake_worker(config_file: Path, db_path: Path, **kw: Any) -> WorkerService:
    """A worker with fake rendering and FM27 closed unless `fm_check` says otherwise."""
    return WorkerService(
        db_path,
        renderer_factory=FakeRenderer,
        tagger_factory=FakeTagger,
        defaults_path=config_file,
        kits=load_kits(),
        fm_check=kw.pop("fm_check", lambda: False),
        **kw,
    )


def response_form_token(page: Response, *, script: bool = False) -> str:
    """Read the token from the HTML form, or the hidden input used by fetch requests."""
    assert page.status_code == 200, page.text
    field = 'id="csrf"' if script else 'name="csrf_token"'
    match = re.search(rf'{field} value="([^"]+)"', page.text)
    assert match is not None, page.url
    return match[1]


def form_token(client: TestClient, path: str = "/settings") -> str:
    return response_form_token(client.get(path))


def career_form(career_id: int | str, **fields: Any) -> dict[str, Any]:
    """Prepare a form with the caller's captured career and explicit action fields."""
    return {"career_id": career_id, **fields}


def client_for(
    config_file: Path,
    db_path: Path,
    worker: Any = None,
    *,
    token_path: str | None = "/settings",
    follow_redirects: bool = False,
    **ctx_kw: Any,
) -> TestClient:
    """A loopback client; by default it sends the app's form token. The caller closes it."""
    app = create_app(AppContext(db_path, config_file, worker, **ctx_kw))
    client = TestClient(app, base_url=BASE, follow_redirects=follow_redirects)
    if token_path is not None:
        client.headers["X-CSRF-Token"] = form_token(client, token_path)
    return client


def settings_client(config_file: Path, **ctx_kw: Any) -> TestClient:
    world = [player(1001, name="Mine"), player(NEWGEN + 2, ca=90, pa=152, club_id=RIVAL)]
    db_path = synced(config_file, world)
    return client_for(config_file, db_path, fake_worker(config_file, db_path), **ctx_kw)


def autosave(
    client: TestClient, *, headers: dict[str, str] | None = None, **values: str
) -> dict[str, Any]:
    response = client.post("/settings/save", data=values, headers=headers)
    assert response.status_code == 200, response.text
    return response.json()


@dataclass
class StubWorker:
    current_status: WorkerStatus

    def status(self) -> WorkerStatus:
        return self.current_status

    def wake(self) -> None:
        pass


@dataclass
class Opener:
    opened: list[Path] = field(default_factory=list)
    fail: bool = False

    def __call__(self, path: Path) -> None:
        if self.fail:
            raise OSError("no shell")
        self.opened.append(path)


def _career_field(client: TestClient, path: str) -> str:
    field = re.search(r'name="career_id" value="(\d+)"', client.get(path).text)
    assert field is not None, path
    return field[1]


@dataclass
class WebEnv:
    client: TestClient
    db_path: Path

    def conn(self) -> sqlite3.Connection:
        """Open a connection owned by the caller."""
        return db.connect(self.db_path)

    def one(self, sql: str, *args: Any) -> Any:
        with closing(self.conn()) as conn:
            row = conn.execute(sql, args).fetchone()
            return None if row is None else row[0]

    def career_field(self, path: str = "/players") -> str:
        return _career_field(self.client, path)


@dataclass
class WorkerWebEnv(WebEnv):
    worker: WorkerService

    def drain(self, limit: int = 20) -> None:
        for _ in range(limit):
            if self.worker.step() > 0:
                return
        raise AssertionError("worker never went idle")


def post_player_action(
    client: TestClient, path: str, *, data: dict[str, Any] | None = None, **kwargs: Any
) -> Response:
    """Submit the career field from this client's player list, as its forms do."""
    career = _career_field(client, "/players")
    return client.post(path, data={"career_id": career, **(data or {})}, **kwargs)
