"""FEAT-011. Replay conference evidence from local FM27 snapshot copies, in argument order.

From the repo root: .venv/bin/python scripts/spikes/conference_attendance.py COPY.fm [COPY.fm ...]
Use --details for numeric item and reporter IDs. Writes only to a temporary SQLite database.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import struct
import tempfile
import warnings
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import fmsave
from fmsave.readers.managed import find_managed_club_layouts

from kitshot.datasource import people


class Unsupported(ValueError):
    """The snapshot cannot be attributed using the checked layouts."""


@dataclass
class Context:
    human: int
    team: int
    outlets: dict[int, int]
    reporter_ids: dict[int, int]


def read_context(save) -> Context:
    info = save.info
    schemas = info.section_schemas
    if info.build not in {"27.1.0+2505117", "27.1.1+2511875"} or any(
        schemas.get(k) != v
        for k, v in {"humans": 24, "news": 2964, "press_conference_manager": 10}.items()
    ):
        raise Unsupported("build or section schema outside the replay corpus")
    ctx = save._context
    layout = find_managed_club_layouts(schemas, info.build).humans
    with ctx.section("humans") as data:
        if struct.unpack_from("<H", data, layout.human_count_offset)[0] != 1:
            raise Unsupported("requires one human manager")
        human = struct.unpack_from("<I", data, layout.first_selector_offset)[0]
    managed = list(save.managed_clubs())
    if not human or len(managed) != 1:
        raise Unsupported("cannot resolve the managed club")
    club = ctx.club_index().club_by_uid[managed[0].club_uid]
    teams = [t.team_id for t in club.teams if t.slot == 0 and not t.is_affiliate]
    if len(teams) != 1:
        raise Unsupported("cannot resolve the first team")

    pools = ctx.name_pools()
    with ctx.section("game_db") as db:
        found = people.journalists(
            db,
            start=pools.end_offset,
            first_names=pools.first_names.entry_count,
            surnames=pools.surnames.entry_count,
            latest_year=info.game_date.year,
        )
        rows = people.media_sources(db, found)
    if rows is None:
        raise Unsupported("cannot read the reciprocal media table")
    employers = {j.local_id + 1: j.outlet_ref for j in found if j.outlet_ref}
    refs = [(ref, row.index + 1) for row in rows for ref in row.reporter_refs]
    reporter_ids = {j.local_id + 1: j.game_unique_id for j in found}
    if len(reporter_ids) != len(found) or len(refs) != len(employers) or dict(refs) != employers:
        raise Unsupported("journalist and outlet references disagree")
    return Context(human, teams[0], employers, reporter_ids)


def event_rows(invitations, recaps, context, cutoff):
    """Group independent sources only after rejecting conflicting item IDs and clocks."""
    items = {}
    conflicts = set()
    disputed_slots = set()
    diagnostics = Counter()
    for source, entries in (("invitation", invitations), ("recap", recaps)):
        for item in entries:
            if source == "invitation":
                human, day, slot = item.manager_ref, item.scheduled_date, item.scheduled_slot
                subject = item.subject
                article_in_future = (item.date, item.posted_slot) > cutoff
            else:
                human, day, slot = item.human_ref, item.date, item.slot
                subject = item.subject_ref
                article_in_future = (item.article_date, item.article_slot) > cutoff
            if (human, item.team_id) != (context.human, context.team):
                diagnostics["other manager or team"] += 1
                continue
            if article_in_future or (day, slot) > cutoff:
                diagnostics["after snapshot clock"] += 1
                continue
            key = (
                human,
                item.team_id,
                day.isoformat(),
                slot,
                item.kind,
                subject,
                item.fixture_descriptor.hex(),
            )
            evidence = (key, tuple(context.reporter_ids[r] for r in item.reporters))
            identity = (source, item.item_id)
            if identity in items and evidence != items[identity]:
                conflicts.add(identity)
                disputed_slots.update((items[identity][0][:4], key[:4]))
            elif identity in items:
                diagnostics["duplicate feed copies"] += 1
            items[identity] = evidence

    grouped = {}
    for identity, (key, refs) in items.items():
        if identity in conflicts:
            continue
        source, item_id = identity
        grouped.setdefault(key, {}).setdefault(source, []).append((item_id, refs))
    diagnostics["conflicting item IDs"] += len(conflicts)
    # Competing descriptions at one manager/team/slot cannot each earn an appearance.
    slot_counts = Counter(key[:4] for key in grouped)
    events = {}
    for key, sources in grouped.items():
        if slot_counts[key[:4]] != 1 or key[:4] in disputed_slots:
            diagnostics["conflicting descriptions in one slot"] += 1
            continue
        if any(len(rows) > 1 for rows in sources.values()):
            diagnostics["ambiguous conference keys"] += 1
            continue
        record = {}
        if "invitation" in sources:
            record["invitation"], record["invitees"] = sources["invitation"][0]
        if "recap" in sources:
            record["recap"], questions = sources["recap"][0]
            record["questions"] = len(questions)
            record["speakers"] = sorted(set(questions))
        events[json.dumps(key, separators=(",", ":"))] = json.dumps(record, sort_keys=True)
    return events, +diagnostics


def replay(path, conn, details=False):
    from conference_invitations import read_invitations
    from conference_recaps import read_recaps

    start = perf_counter()
    # Use copies only. This also catches the standard FM "games" folder and symlinks into it.
    if "games" in {part.casefold() for part in path.resolve().parts}:
        raise Unsupported("supply a save copy outside the games directory")
    with fmsave.open(path) as save:
        context = read_context(save)
        ready = perf_counter()
        info = save.info
        with (
            save._context.section("news") as news,
            save._context.section("press_conference_manager") as pcm,
        ):
            invitations, bad_inv = read_invitations(news, context.outlets)
            recaps, bad_rec = read_recaps(news, context.outlets, context.human, context.team, pcm)
        rows, counts = event_rows(invitations, recaps, context, (info.game_date, info.time_slot))
        day, slot, build = str(info.game_date), info.time_slot, info.build

    decoded = perf_counter()
    # Only this snapshot can supply evidence. Replacing the projection handles branches
    # at the same date/time too. The principal trade-off is losing items the save pruned.
    with conn:
        conn.execute("DELETE FROM current_events")
        conn.executemany("INSERT INTO current_events VALUES (?, ?)", rows.items())
    records = list(conn.execute("SELECT event_key, payload FROM current_events ORDER BY event_key"))
    if dict(records) != rows:
        raise RuntimeError("persisted projection differs from decoded evidence")
    done = perf_counter()
    events = [json.loads(payload) for _, payload in records]
    result = {
        "build": build,
        "day": day,
        "slot": slot,
        "invitations": sum("invitation" in e for e in events),
        "recaps": sum("recap" in e for e in events),
        "linked": sum("recap" in e and "invitation" in e for e in events),
        "questions": sum(e.get("questions", 0) for e in events),
        "rejected_invitations": dict(bad_inv),
        "rejected_recaps": dict(bad_rec),
        "diagnostics": dict(counts),
        "fingerprint": hashlib.sha256(json.dumps(records).encode()).hexdigest(),
        "ms": {
            k: round(1000 * v, 2)
            for k, v in {
                "open_and_identity": ready - start,
                "read_and_decode": decoded - ready,
                "persist_and_verify": done - decoded,
                "total": done - start,
            }.items()
        },
    }
    if details:
        result["events"] = [dict(key=json.loads(key), **json.loads(val)) for key, val in records]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("copies", nargs="+", type=Path)
    parser.add_argument(
        "--details", action="store_true", help="include event and game-facing reporter IDs"
    )
    args = parser.parse_args()
    errors = False
    with (
        tempfile.TemporaryDirectory() as folder,
        closing(sqlite3.connect(Path(folder) / "replay.db")) as conn,
    ):
        conn.execute(
            "CREATE TABLE current_events(event_key TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        for index, path in enumerate(args.copies, 1):
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", fmsave.FmsaveWarning)
                    warnings.simplefilter("ignore", fmsave.UnknownBuildWarning)
                    result = replay(path, conn, args.details)
            except (
                OSError,
                Unsupported,
                fmsave.FmsaveError,
                fmsave.FmsaveWarning,
                struct.error,
                IndexError,
                KeyError,
            ) as exc:
                # Save-reader diagnostics can contain people's or file names.
                result = {
                    "unavailable": str(exc) if isinstance(exc, Unsupported) else type(exc).__name__
                }
                errors = True
            print(json.dumps({"snapshot": index, **result}, ensure_ascii=False), flush=True)
    return int(errors)


if __name__ == "__main__":
    raise SystemExit(main())
