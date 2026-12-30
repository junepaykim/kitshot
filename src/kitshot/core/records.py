"""Plain records a DataSource returns. Nothing here depends on fmsave."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import InitVar, dataclass, field
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kitshot.core.leagues import DomesticMembership


class Gender(StrEnum):
    MEN = "men"
    WOMEN = "women"
    UNKNOWN = "unknown"


CLUB_CHANGE_NUMBERS = ("signings", "loan_arrivals", "loan_returns", "departures", "new_players")
"""Counts of managed-club player movement, in the order reports show them."""


HUMAN_MANAGER_JOB = "manager (you)"
"""Stored job title for a staff record flagged as the human manager by the save."""


PLAYER_LIAISON_OFFICER = "player liaison officer"
SUPPORTER_SPOKESPERSON = "supporter spokesperson"
CLUB_SUPPORT_ROLES = (PLAYER_LIAISON_OFFICER, SUPPORTER_SPOKESPERSON)
CLUB_MEDIA_ROLES = ("press officer", "personal assistant", *CLUB_SUPPORT_ROLES)
"""Club contacts read as media records but drawn with the Staff model."""


AGENT = "agent"
INTERMEDIARY = "intermediary"
AGENT_ROLES = (AGENT, INTERMEDIARY)
"""Off-club, one-time media portraits."""


def is_first_team_manager(job: str | None) -> bool:
    """Manager title, excluding assistants; the adapter also checks the team's slot."""
    return (job or "").strip().lower() in {"manager", HUMAN_MANAGER_JOB, "head coach"}


@dataclass(frozen=True, slots=True)
class ClubRecord:
    club_id: int
    """The game's unique ID for the club: stable across saves."""
    name: str
    gender: Gender
    nation_id: int | None
    """Save-local ID of the nation whose league the club plays in."""
    reputation: int | None = None
    """Club reputation from 1 to 10000 (fmsave's verified field); None where it cannot be read.
    The Cutoffs tab names a league by its best-known clubs (persistence/league_stats.py)."""
    nation: int | None = None
    """The editor database ID for the nation whose league the club plays in."""


@dataclass(frozen=True, slots=True)
class Personality:
    """A player's eight personality attributes, each on the 1 to 20 scale."""

    adaptability: int
    ambition: int
    loyalty: int
    pressure: int
    professionalism: int
    sportsmanship: int
    temperament: int
    controversy: int


@dataclass(frozen=True, slots=True)
class PlayerRecord:
    unique_id: int
    """The game's unique ID for the person; what FM27's config.xml maps."""
    name: str
    birth_date: date | None
    age: int | None
    height_cm: int | None
    ca: int
    pa: int | None
    club_id: int | None
    """The club the player plays for (the loan club while on loan); None for a free agent."""
    loan_parent_club_id: int | None
    """The club holding the contract while on loan, else None."""
    home_grown_club_ids: tuple[int, ...]
    club_join_date: date | None
    """When the player arrived at the club they play for: the loan start while on loan.

    The save can hold a date after the in-game date; callers clamp it.
    """
    is_goalkeeper: bool
    strength: int | None
    """Strength on the 1 to 20 display scale."""
    personality: Personality | None = None
    """None when the save holds none for the player."""
    team_slot: int | None = None
    """The player's team at their club: 0 the first team, higher the club's other teams
    (reserves, under-23s, under-18s); None for a free agent or an unknown team."""
    nation: int | None = None
    """The game's editor database ID of the person's nation (core/nations.py names it); None
    where the save does not give it."""
    female: bool | None = None
    """For players without a gendered club, the save's unambiguous first-name flag."""
    fm_skin_tone: int | None = None
    """The FM27 person block's raw skin tone, 0 (Skin Tone 1) through 19 (Skin Tone 20)."""
    fm_hair_colour: int | None = None
    """The FM27 person block's raw match-engine hair colour, 1 through 18."""
    recovered_database_id: bool = False
    """The reader recovered a database ID that earlier versions could not resolve."""


@dataclass(frozen=True, slots=True)
class Appointment:
    job: str | None
    team_slot: int | None
    team_type: int | None = None
    """FM's team type from the appointed team's record, when verified."""


@dataclass(frozen=True, slots=True)
class StaffRecord:
    """A non-player on my club's staff or a first-team manager at another club in my league."""

    unique_id: int
    """The game's unique ID for the person; what FM27's config.xml maps, as for players."""
    name: str
    birth_date: date | None
    age: int | None
    club_id: int
    job: str | None
    """The job in lower-case words ("assistant manager"), or None where the save does not say."""
    ca: int | None
    pa: int | None
    """Staff ability on the players' 1 to 200 scale; None for the human manager."""
    club_join_date: date | None
    """When the contract at the club started; None for a role with no contract."""
    is_human_manager: bool = False
    personality: Personality | None = None
    female: bool | None = None
    """A woman, by her first name's entry in the game database (datasource/people.py); None
    where the save does not tell."""
    nation: int | None = None
    """The game's editor database ID of the person's nation (core/nations.py names it); None
    where the save does not give it."""
    team_slot: int | None = None
    """Team slot of the first selected appointment, the row that supplies `job`."""
    appointments: tuple[Appointment, ...] = ()
    """All appointments at the managed club, in save order."""
    recovered_database_id: bool = False
    """The reader recovered a database ID that earlier versions could not resolve."""


@dataclass(frozen=True, slots=True)
class MediaRecord:
    """A journalist, a contact attached to the managed club, or an agent or intermediary."""

    unique_id: int
    """The game's unique ID for the person; what FM27's config.xml maps, as for players."""
    name: str
    birth_date: date | None
    age: int | None
    role: str
    """"journalist" or one of CLUB_MEDIA_ROLES or AGENT_ROLES."""
    nation_id: int | None
    """Save-local ID of the person's nation, as ClubRecord.nation_id."""
    club_id: int | None
    """The managed club for a club contact; None for off-club media."""
    female: bool | None = None
    nation: int | None = None
    """The game's editor database ID of the person's nation (core/nations.py names it); None
    where the save does not give it."""

    agent_status: int | None = None
    """The save agent record’s status byte, None for other media."""
    agent_client_count: int = 0
    agent_elite_client_count: int = 0
    """Clients with current ability of at least 150."""
    agent_priority_client_count: int = 0
    """Clients in the managed nation’s top two divisions, Big 5 top divisions or my league."""
    agent_max_client_ca: int = 0
    agent_my_club_client_count: int = 0
    agent_my_league_client_count: int = 0
    agent_adjacent_client_count: int = 0
    """Clients in my league, the league above or the league below."""
    agent_continental_client_count: int = 0
    """Clients in continental competitions my club plays in."""
    agent_in_my_continent: bool = False
    agent_clients: tuple[tuple[int | None, int | None, int], ...] | None = None
    """Transient client facts, each (club ID, loan parent club ID, CA).
    None means only the legacy aggregate facts are available."""


@dataclass(frozen=True, slots=True)
class OutletRecord:
    """Media outlet coverage in Kitshot competition keys, club and nation IDs, and journalist game IDs."""

    unique_id: int
    competitions: tuple[int, ...]
    clubs: tuple[int, ...]
    reporters: tuple[int, ...]
    attends_press_conferences: bool
    nations: tuple[int, ...] = ()
    scope: int | None = None
    unresolved_coverage: bool = False
    """Whether explicit coverage links were lost during ID resolution."""


@dataclass(frozen=True, slots=True)
class MatchConference:
    """A completed first-team match conference attributable to the current spell and league."""

    day: date
    slot: int
    speakers: frozenset[int]
    """Game-facing journalist IDs, counted once per conference."""


@dataclass(frozen=True, slots=True)
class LeagueTableRecord:
    competition_id: int | None
    club_ids: tuple[int, ...]
    """First-team rows only."""


@dataclass(frozen=True, slots=True)
class DivisionList:
    """A nation's league divisions as the save's own competition rules order them."""

    nation: int | None
    """The nation's editor database ID (765 England); None where the record does not say."""
    women: bool | None
    """True for a women's pyramid; None where the record does not say."""
    divisions: tuple[int, ...]
    """Competition editor IDs from the top division down; a regional parent stands for its
    groups (CompetitionRules.children)."""


@dataclass(frozen=True, slots=True)
class CompetitionRules:
    """What the save's competition rules say about league levels.

    See docs/research/fm-save-and-data.md#embedded-save-league-rules-england-spain-italy-germany--app-reader-2026-11-21--2026-11-22.
    """

    division_lists: tuple[DivisionList, ...] = ()
    levels: Mapping[int, int] = field(default_factory=dict)
    """Competition editor ID to its zero-based level (`levl`), where the rules agree."""
    children: Mapping[int, tuple[int, ...]] = field(default_factory=dict)
    """A regional parent's editor ID to its groups' (National League North and South)."""
    unknown: frozenset[int] = frozenset()
    """Competitions whose copies in the rules disagree on their level or groups."""


@dataclass(frozen=True, slots=True)
class SaveMeta:
    game: str
    build: str
    known_build: bool
    game_date: date | None
    save_name: str
    file_name: str
    warnings: tuple[str, ...] = ()
    skipped_players: int = 0
    """Player records dropped because they had no unique ID or repeated one."""


@dataclass(frozen=True, slots=True)
class Snapshot:
    """Everything the tool reads from one save."""

    meta: SaveMeta
    managed_club_id: int | None
    clubs: Mapping[int, ClubRecord]
    players: tuple[PlayerRecord, ...]
    league_tables: tuple[LeagueTableRecord, ...] = ()
    fixture_counts: Mapping[int, Mapping[int, int]] = field(default_factory=dict)
    """Competition ID to club ID to first-team fixtures in the competition's latest season.
    The men's UEFA club competitions use the edition current on the save date.

    Competition IDs are the game's editor database IDs where the save links one (stable
    across saves, what the continental settings list), else minus one minus the save-local ID.
    """
    fixture_seasons: Mapping[int, int] = field(default_factory=dict)
    """Competition ID to the season (its start year) `fixture_counts` counts, where known."""
    competition_rules: CompetitionRules | None = None
    """The save's own division lists and competition levels; None where they could not be read
    (there is then no league above or below mine)."""
    staff: tuple[StaffRecord, ...] = ()
    """My club's staff and first-team managers at clubs in my current league."""
    staff_read: bool = True
    """False when the staff reader failed: the staff stored before are then left as they were,
    rather than counted as gone from my club."""
    media: tuple[MediaRecord, ...] = ()
    """Journalists, contacts attached to the managed club, agents and intermediaries."""
    media_read: bool = True
    """False when the media reader failed: the media people stored before are left as they
    were."""
    competitions_read: bool = True
    """False when the competitions or their fixtures could not be read: then there are no
    league tables or fixtures here, and the sync keeps my league, the leagues around it, the
    continental clubs and the other clubs' managers as the last sync stored them, rather than
    counting them as gone."""
    read_domestic: InitVar[DomesticMembership | None] = None
    fixture_bounds: Mapping[int, tuple[date, date]] = field(default_factory=dict)
    """First and last dated fixture of the managed first team in each selected season."""
    domestic: DomesticMembership = field(init=False, compare=False, repr=False)
    """The managed club's resolved division and pyramid for these competition records."""
    outlets: tuple[OutletRecord, ...] = ()
    outlets_read: bool = False
    """Whether outlet coverage can replace the career's stored regular journalists."""

    match_conferences: tuple[MatchConference, ...] = ()
    """Eligible conferences from this snapshot, including enough history to resolve ties."""

    support_contacts_read: bool = True
    """Whether this snapshot can replace both stored managed-club support contacts."""

    agents_read: bool = False
    """Whether the agent reader completed and can replace the stored agents and intermediaries."""

    def __post_init__(self, read_domestic: DomesticMembership | None) -> None:
        from kitshot.core.leagues import domestic_membership

        # The save reader already needed this to select managers. Other snapshot producers
        # (including dataclasses.replace with changed fixtures) resolve their own inputs.
        if read_domestic is None:
            read_domestic = domestic_membership(
                self.managed_club_id,
                self.clubs,
                self.league_tables,
                self.fixture_counts,
                self.fixture_seasons,
                self.competition_rules,
            )
        object.__setattr__(self, "domestic", read_domestic)
