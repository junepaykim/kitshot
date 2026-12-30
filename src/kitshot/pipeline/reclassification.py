"""Reclassify stored people, plan their jobs and report group and queue changes."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from collections.abc import Collection, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import date
from functools import lru_cache
from typing import Any

from kitshot.core.age import age_wording
from kitshot.core.classify import (
    Classification,
    Group,
    PlayerFacts,
    Rules,
    Why,
    classified,
    classify,
    portrait_protection,
    whys_to_json,
)
from kitshot.core.cutoffs import TIERS, Cutoffs, effective_cutoffs
from kitshot.core.outfits import outfit_period, period_order
from kitshot.core.planner import ImageState, JobState, Plan, PlayerPlanState, plan, plan_player
from kitshot.core.records import AGENT_ROLES, HUMAN_MANAGER_JOB
from kitshot.core.settings_values import CUTOFF_SCOPES, Settings
from kitshot.persistence import league_stats, photo_index, publication, retention_owners
from kitshot.persistence.db import active_career_id, transaction
from kitshot.persistence.jobs import apply_plan
from kitshot.persistence.retention import current_job_sql
from kitshot.pipeline.publish import publication_needs_reconciliation
from kitshot.pipeline.sync_ingest import legacy_agent_exposure_sync


def _date(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


@dataclass(frozen=True, slots=True)
class Move:
    """A player whose group or tracking a classification changes, from the stored values."""

    unique_id: int
    group_before: str | None
    tracked_before: bool
    group_after: str | None
    tracked_after: bool


@dataclass(frozen=True, slots=True)
class PlanResult:
    plan: Plan
    classifications: dict[int, Classification]
    moved: tuple[Move, ...] = ()


def _job_state(r: sqlite3.Row) -> JobState:
    return JobState(
        job_id=r["id"],
        kind=r["kind"],
        group=Group(r["group_name"]),
        status=r["status"],
        manual=bool(r["manual"]),
        tier=r["tier"],
        rank=r["rank"],
        target_club_id=r["target_club_id"],
        target_band=r["target_band"],
        target_outfit=r["target_outfit"],
        reason=r["reason"],
    )


def image_state(r: sqlite3.Row) -> ImageState:
    """What a current picture stands for, to the planner.

    A drawn picture shows the group, club and age band it was drawn for. A picture restored
    from history or explicitly reapplied stands for the player when it was selected (manual.py),
    so it is re-drawn only after a later change. Only history restores set restored_at.
    """
    if r["restored_group"] is not None or r["restored_at"]:
        return ImageState(
            Group(r["restored_group"] or r["group_name"]),
            r["restored_club_id"],
            r["restored_band"],
            r["outfit_period"],
        )
    return ImageState(Group(r["group_name"]), r["club_id"], r["age_band"], r["outfit_period"])


def cutoffs_for(conn: sqlite3.Connection, career_id: int | None, settings: Settings) -> Cutoffs:
    """The numbers in force for a career: the settings over its last sync's candidates."""
    stats = (
        league_stats.load_for_cutoffs(conn, career_id, settings) if career_id is not None else {}
    )
    return effective_cutoffs(settings.cutoffs, stats, no_photo=settings.existing_candidates)


def _selection(only: Collection[int] | None, column: str) -> tuple[str, tuple[Any, ...]]:
    """A WHERE clause narrowing `column` to `only` (none: every player), and its argument."""
    if only is None:
        return "", ()
    return f" AND {column} IN (SELECT value FROM json_each(?))", (json.dumps(sorted(only)),)


def photo_coverage(conn: sqlite3.Connection) -> tuple[bool, bool]:
    """Whether external coverage is complete and a missing ID means no known portrait."""
    status = photo_index.status(conn)
    return status is None or status.facepack_complete, status is not None and status.coverage_known


def _legacy_agent_groups(conn: sqlite3.Connection, career_id: int) -> dict[int, Group]:
    """Established automatic groups of v41 rows awaiting usable exposure facts.

    Use their latest automatic jobs if a settings edit or manual pin temporarily
    replaced the stored automatic group. New agents do not inherit this fallback.
    """
    legacy_through = legacy_agent_exposure_sync(conn, career_id)
    if legacy_through is None:
        return {}
    return {
        uid: Group(group)
        for uid, group in conn.execute(
            "SELECT p.unique_id, CASE WHEN p.pin IS NULL AND p.group_name IN ('a','b')"
            " THEN p.group_name ELSE (SELECT j.group_name FROM jobs j"
            " WHERE j.career_id=p.career_id AND j.unique_id=p.unique_id"
            " AND j.manual=0 ORDER BY j.id DESC LIMIT 1) END"
            " FROM players p WHERE p.career_id=?"
            " AND p.media_role IN ('agent','intermediary')"
            " AND (p.first_seen_sync IS NULL OR p.first_seen_sync <= ?)",
            (career_id, legacy_through),
        )
        if group in ("a", "b")
    }


def _stored_people(
    conn: sqlite3.Connection, career_id: int, where: str, args: tuple[Any, ...]
) -> Iterator[tuple[sqlite3.Row, PlayerFacts]]:
    """Yield the stored facts used by both the queue planner and scope previews."""
    # Who FM27 shows a photo for is known only once a sync has read its photo list.
    facepacks_complete, photos_known = photo_coverage(conn)

    managed = conn.execute(
        "SELECT managed_club_id FROM careers WHERE id = ?", (career_id,)
    ).fetchone()
    my_club = managed[0] if managed is not None else None
    agents: dict[int, dict[str, Any]] | None = None
    for r in conn.execute(
        "SELECT p.unique_id, p.is_staff, p.is_newgen, p.ca, p.pa, p.in_scope, p.at_my_club,"
        " p.in_my_league, p.in_continental, p.academy, p.pin, p.staff_job, p.youth_coach_only,"
        " p.youth_team, p.media_role, p.local_media, p.regular_journalist, p.loan_parent_club_id,"
        " p.club_id, p.age, p.present, p.group_name, p.tracked, p.reasons, p.why,"
        " p.outfit_cadence, p.club_since, ph.unique_id IS NOT NULL AS has_photo,"
        " ph.facepack AS has_facepack,"
        " custom.unique_id IS NOT NULL AS custom_portrait,"
        " pl.image_id IS NOT NULL AS portrait_locked,"
        " c.league_offset FROM players p"
        " LEFT JOIN portrait_locks pl ON pl.career_id=p.career_id AND pl.unique_id=p.unique_id"
        " LEFT JOIN custom_portraits custom ON custom.career_id = p.career_id"
        " AND custom.unique_id = p.unique_id"
        " LEFT JOIN photos ph ON ph.unique_id = p.unique_id"
        " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
        " WHERE p.career_id = ?" + where,
        (career_id, *args),
    ):
        uid = r["unique_id"]
        staff = bool(r["is_staff"])
        facepack = True if r["has_facepack"] else (False if facepacks_complete else None)
        agent_facts = {}
        if r["media_role"] in AGENT_ROLES:
            if agents is None:
                # Only agents need the extra client columns. Read them once when an agent
                # is part of the selection, preserving the compact common roster projection.
                agents = {}
                legacy_groups = _legacy_agent_groups(conn, career_id)
                for entry in conn.execute(
                    "SELECT unique_id, agent_status, agent_client_count, agent_elite_client_count,"
                    " agent_priority_client_count, agent_max_client_ca,"
                    " agent_my_club_client_count, agent_my_league_client_count,"
                    " agent_adjacent_client_count, agent_continental_client_count,"
                    " agent_in_my_continent"
                    " FROM players WHERE career_id = ? AND media_role IN ('agent','intermediary')",
                    (career_id,),
                ):
                    values = dict(entry)
                    agent_uid = values.pop("unique_id")
                    if agent_uid in legacy_groups:
                        values["agent_pending_group"] = legacy_groups[agent_uid]
                    agents[agent_uid] = values
            agent_facts = agents[uid]
        facts = PlayerFacts(
            unique_id=uid,
            is_newgen=bool(r["is_newgen"]),
            ca=r["ca"],
            pa=r["pa"],
            in_scope=bool(r["in_scope"]),
            at_my_club=bool(r["at_my_club"]),
            in_my_league=bool(r["in_my_league"]),
            in_continental=bool(r["in_continental"]),
            academy=bool(r["academy"]),
            pin=r["pin"],
            is_staff=staff,
            staff_job=r["staff_job"],
            youth_coach_only=bool(r["youth_coach_only"]),
            photo=True if r["has_photo"] else (False if photos_known else None),
            youth=bool(r["youth_team"]),
            media=r["media_role"],
            local_media=bool(r["local_media"]),
            regular_journalist=bool(r["regular_journalist"]),
            league_offset=r["league_offset"],
            loaned_out=(
                my_club is not None
                and r["loan_parent_club_id"] == my_club
                and r["club_id"] != my_club
            ),
            # A facepack's mapping is known from a scan that read it, whether or not
            # FM27's own photo list could be read.
            facepack=facepack,
            age=r["age"],
            **agent_facts,
        )
        yield r, facts


def current_group(
    conn: sqlite3.Connection, career_id: int, uid: int, settings: Settings
) -> Group | None:
    """Classify a present person's stored facts with the settings held by a manual action."""
    row, facts = next(_stored_people(conn, career_id, " AND p.unique_id = ?", (uid,)))
    if not row["present"]:
        return None
    return classify(facts, cutoffs_for(conn, career_id, settings), Rules.of(settings)).group


def scope_tier_counts(
    conn: sqlite3.Connection, career_id: int, settings: Settings
) -> dict[str, dict[str, int]]:
    """Preview each automatic scope with the active career's saved settings and classifications."""
    current = settings.cutoffs.scope
    counts = {scope: dict.fromkeys(TIERS, 0) for scope in CUTOFF_SCOPES}
    cuts = cutoffs_for(conn, career_id, settings)
    alternatives = [replace(cuts, scope=scope) for scope in CUTOFF_SCOPES if scope != current]
    rules = Rules.of(settings)
    if current == "all":
        # Narrower scopes can only remove a group or lower its tier.
        where = " AND p.present = 1 AND p.group_name IS NOT NULL"
        args = ()
    else:
        # Shortlist anyone a wider scope could pick. The global cuts can reach people at any
        # club; the other routes require a club/competition, academy, media or pin relationship.
        # classify() decides the tier, including photo protection and overlapping rules.
        def lowest_global(attribute: str) -> int | None:
            return min(
                (
                    cut.value
                    for cell, cut in cuts.everywhere.items()
                    if cell.endswith("_" + attribute) and cut.value is not None
                ),
                default=None,
            )

        where = (
            " AND p.present = 1 AND (p.group_name IS NOT NULL OR p.pin IN ('a','b','c')"
            " OR p.at_my_club OR p.local_media OR (p.in_my_league AND p.is_staff)"
            " OR p.media_role IN ('agent','intermediary')"
            " OR ((p.is_newgen OR ? OR (? AND ph.unique_id IS NULL)) AND (p.academy"
            " OR p.in_my_league OR p.in_continental OR c.league_offset IN (-1,1) OR p.ca >= ?"
            " OR p.pa >= ?)))"
        )
        args = (
            rules.ignore_photos_everywhere,
            rules.no_photo,
            lowest_global("ca"),
            lowest_global("pa"),
        )
    for row, facts in _stored_people(conn, career_id, where, args):
        if group := row["group_name"]:
            counts[current][group] += 1
        for alternative in alternatives:
            if group := classify(facts, alternative, rules).group:
                counts[alternative.scope][group.value] += 1
    return counts


type _JobAndImageStates = tuple[dict[int, ImageState], dict[int, JobState], dict[int, JobState]]


def job_and_image_states(
    conn: sqlite3.Connection,
    career_id: int,
    only: Collection[int] | None = None,
) -> _JobAndImageStates:
    """The current image, active job and latest failed job that the planner uses per person."""
    where, args = _selection(only, "unique_id")
    images = {
        r["unique_id"]: image_state(r)
        for r in conn.execute(
            "SELECT unique_id, group_name, club_id, age_band, restored_at, restored_group,"
            " restored_club_id, restored_band, outfit_period FROM images"
            " WHERE career_id = ? AND is_current = 1" + where,
            (career_id, *args),
        )
    }
    job_columns = (
        "unique_id, id, kind, group_name, status, manual, tier, rank, target_club_id,"
        " target_band, target_outfit, reason"
    )
    active = {
        r["unique_id"]: _job_state(r)
        for r in conn.execute(
            f"SELECT {job_columns} FROM jobs INDEXED BY jobs_one_active WHERE career_id = ?"
            " AND status IN ('queued', 'running')" + where,
            (career_id, *args),
        )
    }
    # With no UID filter, read failed jobs from the status index instead of every historical job.
    failed_index = " INDEXED BY jobs_queue" if only is None else ""
    failed = {
        r["unique_id"]: _job_state(r)
        for r in conn.execute(
            f"SELECT {job_columns} FROM jobs{failed_index} WHERE career_id = ? AND status = 'failed'"
            f" AND {current_job_sql('jobs')}" + where + " ORDER BY id",
            (career_id, *args),
        )
    }
    return images, active, failed


@lru_cache(maxsize=256)
def _stored_reasons(c: Classification) -> tuple[str, str]:
    """People sharing the same outcome store byte-identical JSON."""
    return json.dumps(list(c.reasons)), whys_to_json(c.why)


def _classify(
    conn: sqlite3.Connection,
    career_id: int,
    settings: Settings,
    only: Collection[int] | None = None,
    *,
    cuts: Cutoffs | None = None,
    states_before: _JobAndImageStates | None = None,
    candidate_ids: set[int] | None = None,
    full_roster_order: bool = False,
    start_outfits: bool = False,
) -> tuple[PlanResult, list[tuple[Any, ...]], list[tuple[str, int, int]]]:
    """Classify the stored players (`only` these, if given) and plan their jobs, reading only.

    Returns the plan and the player rows whose group, tracking or reasons (as text or as
    records, `players.why`) would change, and period stamps for current images. During
    candidate collection, record only the IDs to revisit under the sync write lock.
    """
    images, active, failed = (
        job_and_image_states(conn, career_id, only) if states_before is None else states_before
    )
    rules = Rules.of(settings)
    if cuts is None:
        cuts = cutoffs_for(conn, career_id, settings)
    classifications: dict[int, Classification] = {}
    changed: list[tuple[Any, ...]] = []
    moved: list[Move] = []
    states: list[PlayerPlanState] = []
    stamps: list[tuple[str, int, int]] = []
    periods: dict[int, str | None] = {}
    if settings.outfits.seasonal:
        day, first = conn.execute(
            "SELECT last_game_date, season_first FROM careers WHERE id = ?",
            (career_id,),
        ).fetchone()
        game_date, season_first = _date(day), _date(first)
        start_month = season_first.month if season_first else None
        periods = {n: outfit_period(game_date, start_month, n) for n in (2, 3)}
    player_where, player_args = _selection(only, "p.unique_id")
    # A full sync visits the players_by_group index (rowid breaks ties). Preserve
    # that order for job IDs even when the sync now visits just a handful of people.
    if only is None and candidate_ids is None:
        player_where += " ORDER BY p.group_name, p.rowid"
    elif full_roster_order:
        # Sort the matching IDs. An unadorned group_name makes SQLite scan the entire
        # group index to obtain the same ordering even for a single changed player.
        player_where += " ORDER BY +p.group_name, p.rowid"
    for r, facts in _stored_people(conn, career_id, player_where, player_args):
        uid, staff = facts.unique_id, facts.is_staff
        if r["present"]:
            c = classify(facts, cuts, rules)
        else:
            c = classified(None, False, [Why("left_staff" if staff else "gone")])
        if candidate_ids is None:
            classifications[uid] = c
        elif settings.outfits.seasonal and r["outfit_cadence"] > 0:
            # The incoming game date and season start can move without any roster change.
            candidate_ids.add(uid)
        group = c.group.value if c.group else None
        reasons, why = _stored_reasons(c)
        stored = (r["group_name"], r["tracked"], r["reasons"], r["why"])
        if (group, int(c.tracked), reasons, why) != stored:
            if candidate_ids is not None:
                candidate_ids.add(uid)
            else:
                changed.append((group, int(c.tracked), reasons, why, career_id, uid))
                if (group, c.tracked) != (r["group_name"], bool(r["tracked"])):
                    moved.append(Move(uid, r["group_name"], bool(r["tracked"]), group, c.tracked))
        period = periods.get(r["outfit_cadence"]) if r["present"] else None
        image = images.get(uid)
        if (
            period
            and image
            and (
                image.outfit_period is None
                or (start_outfits and period_order(image.outfit_period) < period_order(period))
            )
        ):
            if candidate_ids is None:
                stamps.append((period, career_id, uid))
            image = replace(image, outfit_period=period)
        if c.group is None and uid not in active:
            continue
        who = {"staff": staff, "media": r["media_role"] is not None}
        state = PlayerPlanState(
            unique_id=uid,
            classification=c,
            club_id=r["club_id"],
            age_band=age_wording(r["age"], c.group, bool(r["at_my_club"]), settings.age, **who),
            at_my_club=bool(r["at_my_club"]),
            club_since=_date(r["club_since"]),
            pa=r["pa"],
            image=image,
            outfit_period=period,
            active_job=active.get(uid),
            portrait_locked=bool(r["portrait_locked"]),
            custom_portrait=bool(r["custom_portrait"]),
            last_failed_job=failed.get(uid),
            manual_allowed=bool(r["present"] and r["in_scope"] and r["pin"] != "never"),
            manual_band=(
                age_wording(r["age"], active[uid].group, bool(r["at_my_club"]), settings.age, **who)
                if uid in active
                else None
            ),
            media=who["media"],
            media_role=facts.media,
            agent_elite_client_count=facts.agent_elite_client_count,
            agent_priority_client_count=facts.agent_priority_client_count,
            agent_max_client_ca=facts.agent_max_client_ca,
            automatic_photo_protection=portrait_protection(
                pin=r["pin"],
                at_my_club=bool(r["present"] and r["at_my_club"]),
                ignore_at_my_club=rules.ignore_facepacks,
                facepack=facts.facepack,
                photo=bool(r["has_photo"]),
                ignore_everywhere=rules.ignore_photos_everywhere,
            )
            is not None,
        )
        if candidate_ids is None:
            states.append(state)
        elif plan_player(state) is not None:
            candidate_ids.add(uid)
    return PlanResult(plan(states), classifications, tuple(moved)), changed, stamps


@dataclass(frozen=True, slots=True)
class SyncCandidates:
    cutoffs: Cutoffs
    people: set[int]
    photo_coverage: tuple[bool, bool]
    images: dict[int, ImageState]
    active: dict[int, JobState]
    failed: dict[int, JobState]

    def changed_job_or_image_ids(self, conn: sqlite3.Connection, career_id: int) -> set[int]:
        current = job_and_image_states(conn, career_id)
        return {
            uid
            for before, after in zip((self.images, self.active, self.failed), current, strict=True)
            for uid in before.keys() | after.keys()
            if before.get(uid) != after.get(uid)
        }


def sync_candidates(conn: sqlite3.Connection, career_id: int, settings: Settings) -> SyncCandidates:
    """People whose existing classification or jobs already need a write before ingest.

    A sync adds changed people and members of changed clubs, then replans that set under
    the write lock. Keep the worker state that produced this shortlist so a job or image
    change during preparation can be reconciled for just that person.
    """
    cutoffs = cutoffs_for(conn, career_id, settings)
    states = job_and_image_states(conn, career_id)
    people: set[int] = set()
    _classify(conn, career_id, settings, cuts=cutoffs, states_before=states, candidate_ids=people)
    return SyncCandidates(cutoffs, people, photo_coverage(conn), *states)


def classify_and_plan(
    conn: sqlite3.Connection,
    career_id: int,
    settings: Settings,
    *,
    only: Collection[int] | None = None,
    full_roster_order: bool = False,
    start_outfits: bool = False,
) -> PlanResult:
    """Classify every stored player of a career, or `only` these, and bring the queue in line.

    Uses stored facts and applies the plan inside the caller's transaction. One player's group
    and jobs never depend on another's (the cutoffs come from the last sync's stored
    candidates), so a manual request, which changes only its own players, re-plans just them.
    """
    if only is not None and not only:
        return PlanResult(Plan(), {})
    retention_owners.observe_stored_roles(conn, career_id, only=only)
    result, changed, stamps = _classify(
        conn,
        career_id,
        settings,
        only,
        full_roster_order=full_roster_order,
        start_outfits=start_outfits,
    )
    conn.executemany(
        "UPDATE images SET outfit_period = ? WHERE career_id = ? AND unique_id = ? AND is_current = 1",
        stamps,
    )
    with photo_index.revision_batch(conn, career_id, bulk=len(changed) > 1):
        conn.executemany(
            "UPDATE players SET group_name = ?, tracked = ?, reasons = ?, why = ?"
            " WHERE career_id = ? AND unique_id = ?",
            changed,
        )
    apply_plan(conn, career_id, result.plan)
    return result


def reconcile_human_managers(conn: sqlite3.Connection, settings: Settings) -> None:
    """Bring existing saves' manager classifications and queued jobs up to date at startup.

    Older versions included the human manager in automatic staff selection. The caller holds
    the write transaction so a concurrent settings edit cannot be overwritten.
    """
    for career_id, ids in conn.execute(
        "SELECT career_id, json_group_array(unique_id) FROM players"
        " WHERE is_staff = 1 AND staff_job = ? GROUP BY career_id",
        (HUMAN_MANAGER_JOB,),
    ).fetchall():
        classify_and_plan(conn, career_id, settings, only=json.loads(ids))


def reconcile_facepacks(conn: sqlite3.Connection, settings: Settings) -> bool:
    """Repair older selections and detect a stale published copy even if nobody changes group.

    An incomplete external scan also invalidates automatic jobs whose coverage is unknown.
    Only the active career's pack is mapped in FM. The caller holds the write transaction.
    """
    status = photo_index.status(conn)
    incomplete = status is not None and not status.facepack_complete
    active = active_career_id(conn)
    facepacks = settings.facepacks
    for (career_id,) in conn.execute("SELECT id FROM careers").fetchall():
        stats_changed = league_stats.refresh_photo_candidates(conn, career_id, facepacks)
        if incomplete or stats_changed:
            classify_and_plan(conn, career_id, settings)
            continue
        ids = [
            r[0]
            for r in conn.execute(
                "SELECT p.unique_id FROM players p LEFT JOIN photos ph ON ph.unique_id = p.unique_id"
                " WHERE p.career_id = ? AND (ph.unique_id IS NOT NULL OR p.pin = 'never'"
                " OR p.why LIKE '%\"facepack\"%' OR p.why LIKE '%\"game_photo\"%'"
                " OR p.why LIKE '%\"facepack_unknown\"%')",
                (career_id,),
            )
        ]
        if ids:
            classify_and_plan(conn, career_id, settings, only=ids)
    if active is not None and (
        publication.first_portrait_policy_check(conn, active)
        or publication_needs_reconciliation(
            conn,
            active,
            facepacks.ignore_at_my_club,
            data_dir=settings.paths.data_dir,
            ignore_everywhere=facepacks.ignore_everywhere,
        )
    ):
        publication.mark_pending(conn)
        return True
    return False


def reconcile_stored_selections(conn: sqlite3.Connection, settings: Settings) -> None:
    """Repair stored manager selections, then reconcile photo coverage and pack intent.

    The caller owns the write transaction and supplies its current settings.
    """
    reconcile_human_managers(conn, settings)
    reconcile_facepacks(conn, settings)


def reclassify(
    conn: sqlite3.Connection, career_id: int, settings: Settings, *, dry_run: bool = False
) -> PlanResult:
    """Re-classify from the stored snapshot after a settings change (spec section 7)."""
    with transaction(conn, rollback=dry_run):
        return classify_and_plan(conn, career_id, settings)


@dataclass(frozen=True, slots=True)
class GroupChange:
    unique_id: int
    name: str
    club: str | None
    ca: int
    pa: int | None
    before: str | None
    after: str | None
    tracked_before: bool
    tracked_after: bool
    reasons: tuple[str, ...]


GROUP_COUNT_KEYS = ("a", "b", "c", "tracked")


@dataclass
class ChangeReport:
    """What re-classifying after a settings change did to the groups and the queue."""

    before: dict[str, int]
    after: dict[str, int]
    enqueue: Counter[tuple[str, str]]
    updated: int
    cancelled: int
    changes: list[GroupChange]
    """Players whose group or tracking changed, highest PA first, at most `limit`."""
    changed_total: int

    @property
    def empty(self) -> bool:
        return not (self.changed_total or self.enqueue or self.updated or self.cancelled)

    @property
    def age_queued(self) -> int:
        """Pictures queued to re-draw people whose age look changed (an age table's edit)."""
        return sum(n for (kind, _), n in self.enqueue.items() if kind == "age")

    def summary(self) -> str:
        """One line: the group counts that changed and what happened to the queue."""
        parts = []
        counts = ", ".join(
            f"{'tracked' if k == 'tracked' else k.upper()} {self.before[k]} → {self.after[k]}"
            for k in GROUP_COUNT_KEYS
            if self.before[k] != self.after[k]
        )
        if counts:
            parts.append(counts)
        queue = [
            f"{n} {what}"
            for n, what in (
                (sum(self.enqueue.values()), "queued"),
                (self.updated, "updated"),
                (self.cancelled, "cancelled"),
            )
            if n
        ]
        if queue:
            parts.append("queue: " + ", ".join(queue))
        return "; ".join(parts) or "no player moved; the queue is unchanged"

    def to_json(self) -> dict[str, Any]:
        return {
            "before": self.before,
            "after": self.after,
            "enqueue": [[kind, group, n] for (kind, group), n in sorted(self.enqueue.items())],
            "updated": self.updated,
            "cancelled": self.cancelled,
            "changes": [{**asdict(c), "reasons": list(c.reasons)} for c in self.changes],
            "changed_total": self.changed_total,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> ChangeReport:
        return cls(
            before=data["before"],
            after=data["after"],
            enqueue=Counter({(kind, group): n for kind, group, n in data["enqueue"]}),
            updated=data["updated"],
            cancelled=data["cancelled"],
            changes=[GroupChange(**{**c, "reasons": tuple(c["reasons"])}) for c in data["changes"]],
            changed_total=data["changed_total"],
        )


def _group_counts(classifications: dict[int, Classification]) -> dict[str, int]:
    counts = Counter(c.group.value for c in classifications.values() if c.group is not None)
    return {
        "a": counts["a"],
        "b": counts["b"],
        "c": counts["c"],
        "tracked": sum(1 for c in classifications.values() if c.tracked),
    }


def reclassify_with_report(
    conn: sqlite3.Connection,
    career_id: int,
    settings: Settings,
    *,
    limit: int = 50,
    start_outfits: bool = False,
) -> ChangeReport:
    """Re-classify and re-plan inside the caller's transaction, and report what moved.

    "Before" is the groups as stored, so one classification is enough: the counts before are
    the counts after with each move taken back.
    """
    result = classify_and_plan(conn, career_id, settings, start_outfits=start_outfits)
    after = _group_counts(result.classifications)
    before = dict(after)
    for m in result.moved:
        if m.group_after:
            before[m.group_after] -= 1
        if m.group_before:
            before[m.group_before] += 1
        before["tracked"] += int(m.tracked_before) - int(m.tracked_after)

    moves = {m.unique_id: m for m in result.moved}
    rows: dict[int, sqlite3.Row] = {}
    uids = list(moves)
    for i in range(0, len(uids), 500):
        chunk = uids[i : i + 500]
        rows.update(
            (r["unique_id"], r)
            for r in conn.execute(
                "SELECT p.unique_id, p.name, p.ca, p.pa, c.name AS club FROM players p"
                " LEFT JOIN clubs c ON c.career_id = p.career_id AND c.club_id = p.club_id"
                f" WHERE p.career_id = ? AND p.unique_id IN ({', '.join('?' * len(chunk))})",
                (career_id, *chunk),
            )
        )

    def sort_key(uid: int) -> tuple[int, int, int]:
        r = rows[uid]
        return -(r["pa"] or 0), -r["ca"], uid

    changes = []
    for uid in sorted(moves, key=sort_key)[:limit]:
        m, r = moves[uid], rows[uid]
        changes.append(
            GroupChange(
                unique_id=uid,
                name=r["name"],
                club=r["club"],
                ca=r["ca"],
                pa=r["pa"],
                before=m.group_before,
                after=m.group_after,
                tracked_before=m.tracked_before,
                tracked_after=m.tracked_after,
                reasons=result.classifications[uid].reasons,
            )
        )
    p = result.plan
    return ChangeReport(
        before=before,
        after=after,
        enqueue=Counter((e.job.kind, e.job.group.value) for e in p.enqueue),
        updated=len(p.update),
        cancelled=len(p.cancel),
        changes=changes,
        changed_total=len(moves),
    )
