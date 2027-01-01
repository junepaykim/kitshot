"""Both dashboard HTTP routes share only committed, app-local roster aggregates."""

from __future__ import annotations

import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from threading import Event

import pytest
from factories import MANUAL, MY_CLUB, NEWGEN, RIVAL, media_person, player, snapshot, staff_member
from support.config import write_config
from support.web import StubWorker, client_for

from kitshot.datasource.photos import PhotoIndex, PhotoScan
from kitshot.persistence import db, photo_index, publication
from kitshot.persistence.settings import load_settings, set_overrides
from kitshot.pipeline import manual, settings_history
from kitshot.pipeline.sync import run_sync
from kitshot.runtime.contracts import WorkerStatus
from kitshot.web.dependencies import AppDependencies
from kitshot.web.queries import dashboard as dashboard_reads


def independent_roster(conn, career):
    present = list(conn.execute("SELECT * FROM players WHERE career_id=? AND present=1", (career,)))
    photos = {r[0] for r in conn.execute("SELECT unique_id FROM photos")}
    status = photo_index.status(conn)
    eligible = [
        r
        for r in present
        if status
        and status.coverage_known
        and r["in_scope"]
        and not (r["is_staff"] or r["is_newgen"] or r["media_role"] is not None)
    ]
    missing = [r for r in eligible if r["unique_id"] not in photos]
    return {
        **{g: sum(r["group_name"] == g for r in present) for g in "abc"},
        "a_my_club": sum(r["at_my_club"] for r in present if r["group_name"] == "a"),
        "a_staff": sum(
            bool(
                r["is_staff"]
                or r["media_role"] in {"player liaison officer", "supporter spokesperson"}
            )
            for r in present
            if r["group_name"] == "a"
        ),
        "tracked": sum(r["tracked"] for r in present),
        "youth": sum(r["youth_team"] for r in present),
        "pinned": sum(r["pin"] is not None for r in present),
        "media": sum(
            r["media_role"] in {"journalist", "press officer", "personal assistant"}
            and r["group_name"] is not None
            for r in present
        ),
        "agents": sum(r["media_role"] == "agent" and r["group_name"] is not None for r in present),
        "intermediaries": sum(
            r["media_role"] == "intermediary" and r["group_name"] is not None for r in present
        ),
        "a_agents": sum(
            r["media_role"] in {"agent", "intermediary"} and r["group_name"] == "a" for r in present
        ),
        "super_agents": sum(
            r["media_role"] == "agent"
            and r["group_name"] is not None
            and r["agent_status"] == 2
            and r["agent_elite_client_count"] >= 3
            for r in present
        ),
        "top_intermediaries": sum(
            r["media_role"] == "intermediary"
            and r["group_name"] is not None
            and r["agent_status"] == 3
            for r in present
        ),
        "with_photo": len(eligible) - len(missing),
        "without_photo": len(missing),
        "without_photo_picked": sum(
            not r["at_my_club"] and r["pin"] is None and r["group_name"] is not None
            for r in missing
        ),
    }


def compare_dashboard(client, reader, career, monkeypatch, *, review=0):
    """Construct the full oracle on an independent connection and render both HTTP contracts."""
    expected = None
    if career is not None:
        expected = independent_roster(reader, career)
        custom = dict(
            reader.execute(
                "SELECT unique_id,published FROM custom_portraits WHERE career_id=?", (career,)
            )
        )
        images = [
            row
            for row in reader.execute(
                "SELECT unique_id,is_current,storage_state,published_path FROM images WHERE career_id=?",
                (career,),
            )
            if row["is_current"]
            and row["storage_state"] != "purged"
            and row["unique_id"] not in custom
        ]
        expected.update(
            pictures=len(custom) + len(images),
            published=sum(custom.values())
            + sum(row["published_path"] is not None for row in images),
            review=review,
        )

    def uncached(conn, cid, *, roster_cache=None):
        assert cid == career and conn.in_transaction
        return dict(expected)

    for url in ("/", "/status"):
        response = client.get(url)
        assert response.status_code == 200 and response.context["counts"] == expected
        if expected is not None:
            assert (
                f"{expected['pictures']:,} current · {expected['published']:,} written to pack"
                in response.text
            )
            assert ("Pack update pending." in response.text) == publication.pending(reader)
            if expected["pictures"] > expected["published"] and not publication.pending(reader):
                outside = expected["pictures"] - expected["published"]
                word = "picture" if outside == 1 else "pictures"
                assert f"{outside:,} {word} outside the pack" in response.text
            assert ("/players?role=agents&amp;group=grouped" in response.text) == bool(
                expected["agents"] or expected["intermediaries"]
            )
            photo = response.context["photo_status"]
            if photo and photo.coverage_known:
                link = "/players?origin=existing&amp;role=players&amp;photo=none"
                row = response.text.split("No photo</th>", 1)[1].split("</tr>", 1)[0]
                assert link in row
                if response.context["settings"].no_photo.enabled:
                    assert f"{expected['without_photo_picked']:,} of them in a group" in row
                else:
                    assert "Off in Settings (" in row
                    assert "of them in a group" not in row
        assert (
            response.context["career"].id if career is not None else response.context["career"]
        ) == career
        with monkeypatch.context() as patch:
            patch.setattr(dashboard_reads, "counts", uncached)
            reference = client.get(url)
        assert reference.status_code == 200 and reference.context["counts"] == expected
        # Compare the whole page/fragment, including the guide, queue and review badge
        # as well as all three group-table bodies. Form tokens are app-scoped.
        assert response.text == reference.text
    return expected


def roster_photo_select(statement):
    # Labels, alias spelling, quote style, join direction and whitespace are incidental.
    words = set(re.findall(r"[a-z_]+", statement.casefold()))
    return {"select", "players", "photos"} <= words


def test_committed_writes_match_uncached_group_and_rendered_counts_on_both_routes(
    config_file, monkeypatch
):
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    with (
        closing(db.connect(path)) as writer,
        client_for(config_file, path, token_path=None) as client,
    ):
        assert compare_dashboard(client, writer, None, monkeypatch) is None
        settings = set_overrides(writer, MANUAL, config_file)
        roster = snapshot(
            [player(19), player(20), player(NEWGEN + 3, club_id=RIVAL, ca=120, pa=125)],
            staff=[staff_member(77)],
        )
        career = run_sync(writer, roster, settings, save_file="test.fm").career.id

        def compare(review=0):
            return compare_dashboard(client, writer, career, monkeypatch, review=review)

        initial = compare()
        # A custom row suppresses this current AI image; a second custom row
        # contributes another current portrait without a corresponding AI image.
        writer.execute(
            """INSERT INTO images(career_id,unique_id,version,reason,group_name,model,
            prompt,negative_prompt,seed,is_current,created_at)
            VALUES(?,19,1,'initial','b','m','','',7,1,'2020-01-01')""",
            (career,),
        )
        writer.execute(
            "UPDATE jobs SET status='done' WHERE career_id=? AND unique_id=19", (career,)
        )
        writer.execute(
            "UPDATE images SET flagged_at='2020-01-01' WHERE career_id=? AND unique_id=19",
            (career,),
        )
        assert compare(review=1)["pictures"] == 1
        writer.executemany(
            "INSERT INTO custom_portraits(career_id,unique_id,digest,published,png) VALUES(?,?,?, ?,x'00')",
            [(career, 19, "custom-a", 1), (career, 20, "custom-b", 0)],
        )
        custom = compare()
        assert custom["pictures"] == 2 and custom["published"] == 1 and custom["review"] == 0
        writer.execute("UPDATE images SET flagged_at=NULL WHERE career_id=?", (career,))
        writer.execute("DELETE FROM custom_portraits WHERE career_id=? AND unique_id=19", (career,))
        assert compare()["published"] == 0
        run_sync(writer, replace(roster, staff=()), settings, save_file="test.fm")
        compare()
        writer.execute("UPDATE players SET media_role='journalist' WHERE unique_id=20")
        manual.set_pin(writer, career, [19], "b", settings)
        assert compare()["pinned"] > initial["pinned"]
        settings_history.save(writer, {"cutoffs.manual.c_ca": 126}, defaults_path=config_file)
        saved = compare()
        settings_history.undo(writer, defaults_path=config_file)
        assert compare()["c"] > saved["c"]
        settings_history.redo(writer, defaults_path=config_file)
        assert compare() == saved
        for ids, partial in (({19}, False), ({12345}, False), ({12345}, True), ({12345}, False)):
            with db.transaction(writer):
                photo_index.store(
                    writer,
                    PhotoScan(
                        {"configs": {}, "facepack_incomplete": partial},
                        PhotoIndex(frozenset(ids), frozenset()),
                    ),
                )
            state = compare()
            assert state["with_photo"] == int(19 in ids and not partial)
        before = compare()
        with db.transaction(writer, rollback=True):
            writer.execute("UPDATE players SET present=0 WHERE unique_id=19")
            writer.execute("DELETE FROM photos")
            assert client.get("/status").context["counts"] == before
        assert compare() == before


def test_worker_progress_and_volatile_rows_do_not_repeat_roster_join(config_file, monkeypatch):
    path = load_settings(defaults_path=config_file).paths.db_path
    stub = StubWorker(WorkerStatus("idle", "", None, False, False, False, False, 0, 0, None, ()))
    statements, calls = [], []
    aggregate_reads = set()
    connect = AppDependencies.connect
    aggregate = photo_index.player_counts

    def traced(self):
        conn = connect(self)
        conn.set_trace_callback(statements.append)
        return conn

    def counted(conn, cid, **kwargs):
        def authorize(action, table, column, *_):
            if action == sqlite3.SQLITE_READ:
                aggregate_reads.add((table, column))
            return sqlite3.SQLITE_OK

        if kwargs.get("include_groups"):
            calls.append(True)
        conn.set_authorizer(authorize)
        try:
            return aggregate(conn, cid, **kwargs)
        finally:
            conn.set_authorizer(None)

    monkeypatch.setattr(AppDependencies, "connect", traced)
    monkeypatch.setattr(photo_index, "player_counts", counted)
    with (
        closing(db.connect(path)) as conn,
        client_for(config_file, path, stub, token_path=None) as client,
    ):
        career = run_sync(
            conn,
            snapshot([player(19), player(20)]),
            load_settings(conn, config_file),
            save_file="test.fm",
        ).career.id
        assert client.get("/").context["counts"]["pictures"] == 0
        assert len(calls) == 1
        assert sum(map(roster_photo_select, statements)) == 1  # prove this detects a real cold fill
        assert {t for t, _ in aggregate_reads} == {"players", "photos", "photo_scan"}
        assert {col for table, col in aggregate_reads if table == "players"} >= {
            "unique_id",
            "in_scope",
            "is_newgen",
            "is_staff",
            "media_role",
            "present",
        }
        assert "photo_id" not in {r["name"] for r in conn.execute("PRAGMA table_info(players)")}
        statements.clear()
        stub.current_status = replace(stub.current_status, done=3)
        conn.execute("UPDATE jobs SET status='done' WHERE unique_id=19")
        conn.execute(
            """INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,negative_prompt,seed,is_current,created_at,flagged_at)
                     VALUES (?,19,1,'initial','b','m','','',7,1,'2020-01-01','2020-01-01')""",
            (career,),
        )
        fragment = client.get("/status")
        assert fragment.context["worker"].done == 3
        assert all(j["unique_id"] != 19 for j in fragment.context["queue"])
        assert fragment.context["counts"]["pictures"] == fragment.context["counts"]["review"] == 1
        conn.execute(
            """INSERT INTO custom_portraits(career_id,unique_id,digest,published,png) VALUES (?,19,'x',1,x'00')""",
            (career,),
        )
        counts = client.get("/").context["counts"]
        assert counts["pictures"] == counts["published"] == 1 and counts["review"] == 0
        enabled = load_settings(conn, config_file).no_photo.enabled
        assert (
            set_overrides(conn, {"no_photo.enabled": not enabled}, config_file).no_photo.enabled
            != enabled
        )
        assert client.get("/status").context["counts"] == counts
        assert calls == [True]
        assert not any(map(roster_photo_select, statements))


@pytest.mark.parametrize(("old_route", "new_route"), [("/", "/status"), ("/status", "/")])
def test_delayed_http_fill_keeps_newer_snapshot_and_closes_connections(
    config_file, monkeypatch, old_route, new_route
):
    path = load_settings(defaults_path=config_file).paths.db_path
    aggregate, connect = photo_index.player_counts, AppDependencies.connect
    started, release = Event(), Event()
    connections, calls = [], []

    revision = photo_index.dashboard_revision

    def transactional_revision(conn, cid):
        assert conn.in_transaction
        return revision(conn, cid)

    monkeypatch.setattr(photo_index, "dashboard_revision", transactional_revision)

    def timed(*args, **kwargs):
        assert args[0].in_transaction
        if kwargs.get("include_groups"):
            calls.append(1)
            if len(calls) == 1:
                started.set()
                assert release.wait(10)
        return aggregate(*args, **kwargs)

    def record(self):
        conn = connect(self)
        connections.append(conn)
        return conn

    monkeypatch.setattr(photo_index, "player_counts", timed)
    monkeypatch.setattr(AppDependencies, "connect", record)
    with (
        closing(db.connect(path)) as writer,
        client_for(config_file, path, token_path=None) as client,
        ThreadPoolExecutor(1) as pool,
    ):
        run_sync(
            writer, snapshot([player(19)]), load_settings(writer, config_file), save_file="test.fm"
        )
        old = pool.submit(client.get, old_route)
        try:
            assert started.wait(5)
            writer.execute("UPDATE players SET youth_team=1 WHERE unique_id=19")
            new = client.get(new_route).context["counts"]
        finally:
            release.set()
        assert old.result().context["counts"]["youth"] == new["youth"] - 1
        assert client.get("/status").context["counts"] == new and len(calls) == 2
        writer.execute("UPDATE players SET youth_team=0 WHERE unique_id=19")

        def fail(*args, **kwargs):
            raise RuntimeError("aggregate failed")

        with monkeypatch.context() as patch:
            patch.setattr(photo_index, "player_counts", fail)
            with pytest.raises(RuntimeError, match="aggregate failed"):
                client.get("/status")
        assert client.get("/status").context["counts"]["youth"] == new["youth"] - 1
    for conn in connections:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            conn.execute("SELECT 1")


def test_app_local_bounded_cache_survives_career_switches(tmp_path, monkeypatch):
    calls = []
    aggregate = photo_index.player_counts

    def count(conn, cid, **kwargs):
        if kwargs.get("include_groups"):
            calls.append(cid)
        return aggregate(conn, cid, **kwargs)

    monkeypatch.setattr(photo_index, "player_counts", count)
    for edition in (1, 2):
        folder = tmp_path / str(edition)
        folder.mkdir()
        config = write_config(folder)
        settings = load_settings(defaults_path=config)
        with (
            closing(db.connect(settings.paths.db_path)) as writer,
            client_for(config, settings.paths.db_path, token_path=None) as client,
        ):
            for i in range(5):
                run_sync(
                    writer,
                    snapshot([player(19 + j) for j in range(i + 1)], career=str(i)),
                    settings,
                    save_file=f"{i}.fm",
                    save_mtime=i + 1,
                )
            if edition == 1:
                writer.execute("UPDATE players SET tracked=1-tracked WHERE unique_id=19")
            else:
                writer.execute("UPDATE players SET youth_team=1 WHERE unique_id=19")

            writer.execute(
                "INSERT INTO custom_portraits(career_id,unique_id,digest,published,png) VALUES(2,19,'override',1,x'00')"
            )
            with db.transaction(writer):
                photo_index.store(
                    writer, PhotoScan({"configs": {}}, PhotoIndex(frozenset({19}), frozenset()))
                )

            def select(cid):
                writer.execute(
                    "UPDATE careers SET last_save_mtime=coalesce((SELECT max(last_save_mtime) FROM careers),0)+1 WHERE id=?",
                    (cid,),
                )
                return compare_dashboard(client, writer, cid, monkeypatch)

            start = len(calls)
            for cid in (1, 2, 1, 3, 4, 5, 2):
                counts = select(cid)
                assert counts["youth"] == edition - 1
                assert counts["pictures"] == counts["published"] == int(cid == 2)
                assert counts["with_photo"] == 1
            assert calls[start:] == [1, 2, 3, 4, 5, 2]


def test_photo_join_identity_is_derived_from_committed_player_columns(config_file, monkeypatch):
    settings = load_settings(defaults_path=config_file)
    with (
        closing(db.connect(settings.paths.db_path)) as writer,
        client_for(config_file, settings.paths.db_path, token_path=None) as client,
    ):
        career = run_sync(
            writer, snapshot([player(19, club_id=RIVAL)]), settings, save_file="test.fm"
        ).career.id
        writer.execute(
            "UPDATE players SET group_name='b', at_my_club=0, is_staff=0, media_role=NULL, is_newgen=0, in_scope=1, pin=NULL WHERE unique_id=19"
        )
        with db.transaction(writer):
            photo_index.store(
                writer, PhotoScan({"configs": {}}, PhotoIndex(frozenset({19}), frozenset()))
            )

        def counts():
            return compare_dashboard(client, writer, career, monkeypatch)

        assert counts()["with_photo"] == 1
        for column, excluded, restored in (
            ("present", 0, 1),
            ("in_scope", 0, 1),
            ("is_newgen", 1, 0),
            ("is_staff", 1, 0),
            ("media_role", "journalist", None),
        ):
            writer.execute(
                f"UPDATE players SET {column}=? WHERE career_id=? AND unique_id=19",
                (excluded, career),
            )
            assert counts()["with_photo"] == 0
            writer.execute(
                f"UPDATE players SET {column}=? WHERE career_id=? AND unique_id=19",
                (restored, career),
            )
            assert counts()["with_photo"] == 1
        writer.execute(
            "UPDATE players SET unique_id=21 WHERE career_id=? AND unique_id=19", (career,)
        )
        assert counts()["with_photo"] == 0
        writer.execute(
            "UPDATE players SET unique_id=19 WHERE career_id=? AND unique_id=21", (career,)
        )
        assert counts()["with_photo"] == 1
        writer.execute("UPDATE photos SET unique_id=9999 WHERE unique_id=19")
        missing = counts()
        assert missing["with_photo"] == 0 and missing["without_photo_picked"] == 1
        writer.execute("UPDATE players SET pin='b' WHERE unique_id=19")
        pinned = counts()
        assert (
            pinned["without_photo"] == missing["without_photo"]
            and pinned["without_photo_picked"] == 0
        )


def test_dashboard_oracle_distinguishes_agents_from_assistant_and_other_media(
    config_file, monkeypatch
):
    settings = load_settings(defaults_path=config_file)
    path = settings.paths.db_path
    roster = replace(
        snapshot(
            media=[
                media_person(2000400010, role="personal assistant", club_id=MY_CLUB),
                media_person(2000400011, role="press officer", club_id=MY_CLUB),
                media_person(2000400012, role="journalist"),
                replace(
                    media_person(2000400013, role="agent"),
                    agent_status=2,
                    agent_clients=((MY_CLUB, None, 150), (MY_CLUB, None, 160), (RIVAL, None, 170)),
                ),
                replace(media_person(2000400014, role="intermediary"), agent_status=3),
                media_person(2000400015, role="player liaison officer", club_id=MY_CLUB),
            ]
        ),
        agents_read=True,
    )
    with (
        closing(db.connect(path)) as writer,
        client_for(config_file, path, token_path=None) as client,
    ):
        career = run_sync(writer, roster, settings, save_file="mixed.fm").career.id
        counts = compare_dashboard(client, writer, career, monkeypatch)
        assert counts["media"] == 3
        assert counts["agents"] == 1 and counts["intermediaries"] == 1
        assert counts["a_agents"] == 2
        assert counts["super_agents"] == 1 and counts["top_intermediaries"] == 1
        assert counts["a_staff"] == 1
        for path in ("/", "/status"):
            for headers, heading, staff in (
                ({}, "Overview", "1 staff</a> among all Detailed targets"),
                (
                    {"Accept-Language": "ko-KR"},
                    "대상 현황",
                    '전체 정밀 대상 중 <a href="/players?role=staff">스태프 1명</a>',
                ),
            ):
                html = client.get(path, headers=headers).text
                assert f"<h2>{heading}</h2>" in html
                card = html.split('<table class="kv kv-groups">', 1)[1].split("</table>", 1)[0]
                detail = card.split("<tr>", 1)[1].split("</tr>", 1)[0]
                standard = card.split("<tr>", 2)[2].split("</tr>", 1)[0]
                assert staff in detail
                assert "/players?role=agents&amp;group=grouped" in standard
