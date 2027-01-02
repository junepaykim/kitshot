"""URL filters and pagination for the Players, Gallery, and My Club pages."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, fields, replace
from typing import Any
from urllib.parse import urlencode

from kitshot.persistence import club_queries, player_queries
from kitshot.persistence.player_queries import SORTS

LEAGUES = {
    "any": "any league",
    "mine": "my league",
    "continental": "continental competition",
    "other": "elsewhere",
}
ORIGINS = {"any": "newgen or pre-existing", "newgen": "newgens", "existing": "pre-existing"}
ROLES = {
    "any": "everyone",
    "players": "players",
    "youth": "my club's youth teams",
    "staff": "my club's staff",
    "media": "journalists and press officers",
    "agents": "agents and intermediaries",
    "agent": "player agents",
    "intermediary": "intermediaries",
}


def role_options(selected: str) -> tuple[str, ...]:
    """Keep legacy role choices visible only while that filter is active."""
    return tuple(
        role for role in ROLES if role not in ("agent", "intermediary") or role == selected
    )


GROUP_FILTERS = {
    "any": "any group",
    "grouped": "in a group",
    "a": "group A",
    "b": "group B",
    "c": "group C",
    "none": "no group",
    "pinned": "pinned",
    "tracked": "auto-update",
}
PICTURE_FILTERS = {
    "any": "any picture state",
    "yes": "has a picture",
    "no": "no picture",
    "queued": "queued or drawing",
    "review": "in review",
    "old_kit": "drawn with older kit info",
}
# Whether FM27 shows a photo other than ours: its own, or a facepack's (photos.py).
PHOTO_FILTERS = {
    "any": "any photo",
    "game": "FM27 photo",
    "facepack": "facepack picture",
    "none": "no photo or facepack",
}
SCOPES = {"mens": "the chosen football", "all": "all players"}
# Who the list shows (Phase 17h): the people this app draws, or everyone in the save.
SHOWN = {"targets": "picture targets", "everyone": "everyone in the save"}
FOLDED_FILTERS = ("league", "origin", "role", "scope", "shown")
"""The Players filters kept under "More filters" besides the CA and PA ranges (Phase 17g)."""


def _int(value: str | None, low: int = 0, high: int = 10**12) -> int | None:
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return n if low <= n <= high else None


def _choice(value: str | None, options: Mapping[str, Any], default: str) -> str:
    return value if value in options else default


MAX_PAGE = 100_000


def _page(value: str | None) -> int:
    """The page asked for: below 1, or not a number, is the first; a page past the last is
    clamped by `one_page` once the number of pages is known (Phase 17b)."""
    try:
        n = int(str(value).strip())
    except (TypeError, ValueError):
        return 1
    return min(max(n, 1), MAX_PAGE)


def page_count(total: int, per_page: int) -> int:
    """How many pages `total` rows fill; an empty list still has its one page."""
    return max(1, -(-total // per_page))


class _FilterParamsMixin:
    __slots__ = ()
    _omit_values = (None, "")
    _keep_on_clear = ("sort",)

    def params(self, **changes: Any) -> dict[str, Any]:
        """Non-default fields for query strings and pager inputs, in dataclass order."""
        values = asdict(replace(self, **changes))
        default = type(self)()
        return {
            key: value
            for key, value in values.items()
            if value != getattr(default, key) and value not in self._omit_values
        }

    def query(self, **changes: Any) -> str:
        return urlencode(self.params(**changes))

    def cleared(self) -> str:
        """The Clear link retains the sort and, for My Club, the current tab."""
        keep = {key: getattr(self, key) for key in self._keep_on_clear}
        return type(self)(**keep).query()


@dataclass(frozen=True, slots=True)
class PlayerPageFilter(player_queries.PlayerFilter, _FilterParamsMixin):
    """Roster filters with request parsing and URL generation for the Players page."""

    shown: str = "targets"
    """The page lists the picture targets unless asked for everyone (Phase 17h, spec 7)."""

    @classmethod
    def from_query(
        cls, params: Mapping[str, str], *, hide_abilities: bool = False
    ) -> PlayerPageFilter:
        """From the page's query string; anything malformed falls back to its default. While
        CA and PA are hidden (display.hide_abilities) their ranges are ignored and only
        `player_queries.PLAIN_SORTS` sort, by name unless asked."""
        f = cls._parse(params)
        if not hide_abilities:
            return f
        sort = _choice(params.get("sort"), player_queries.PLAIN_SORTS, "name")
        return replace(f, ca_min=None, ca_max=None, pa_min=None, pa_max=None, sort=sort)

    @classmethod
    def _parse(cls, params: Mapping[str, str]) -> PlayerPageFilter:
        get = params.get
        return cls(
            q=(get("q") or "").strip()[:100],
            club=(get("club") or "").strip()[:100],
            club_id=_int(get("club_id")),
            league=_choice(get("league"), LEAGUES, "any"),
            ca_min=_int(get("ca_min"), 0, 200),
            ca_max=_int(get("ca_max"), 0, 200),
            pa_min=_int(get("pa_min"), 0, 200),
            pa_max=_int(get("pa_max"), 0, 200),
            origin=_choice(get("origin"), ORIGINS, "any"),
            role=_choice(get("role"), ROLES, "any"),
            group=_choice(get("group"), GROUP_FILTERS, "any"),
            picture=_choice(get("picture"), PICTURE_FILTERS, "any"),
            photo=_choice(get("photo"), PHOTO_FILTERS, "any"),
            scope=_choice(get("scope"), SCOPES, "mens"),
            shown=_choice(get("shown"), SHOWN, "targets"),
            sort=_choice(get("sort"), SORTS, "ca"),
            page=_page(get("page")),
        )

    @property
    def active(self) -> bool:
        """Whether any filter other than the page and sort is set."""
        default = PlayerPageFilter()
        return any(
            getattr(self, f.name) != getattr(default, f.name)
            for f in fields(self)
            if f.name not in ("page", "sort")
        )

    @property
    def folded(self) -> int:
        """How many of the filters folded under "More filters" are set (Phase 17g): the
        badge on its button; any at all opens it. A min–max range counts once."""
        default = PlayerPageFilter()
        lists = sum(getattr(self, name) != getattr(default, name) for name in FOLDED_FILTERS)
        ranges = (self.ca_min, self.ca_max), (self.pa_min, self.pa_max)
        return lists + sum(low is not None or high is not None for low, high in ranges)


WHERE_FILTERS = {
    "any": "anywhere",
    "mine": "my club",
    "league": "my league",
    "other": "elsewhere",
}
GALLERY_SORTS = {
    "new": "i.created_at DESC, i.id DESC, i.unique_id",
    "name": "p.name COLLATE NOCASE, i.id DESC, i.unique_id",
    "ca": "p.ca DESC, p.pa DESC, i.id DESC, i.unique_id",
}
GALLERY_PLAIN_SORTS = {k: v for k, v in GALLERY_SORTS.items() if k != "ca"}
"""The wall's sorts while CA and PA are hidden (display.hide_abilities)."""
GALLERY_GROUPS = ("any", "a", "b", "c")


@dataclass(frozen=True, slots=True)
class GalleryFilter(_FilterParamsMixin):
    """The picture wall's filters (Phase 12h): everyone's current picture."""

    _omit_values = ()  # Gallery links omit only defaults.

    q: str = ""
    where: str = "any"
    group: str = "any"
    role: str = "any"
    sort: str = "new"
    page: int = 1

    @classmethod
    def from_query(
        cls, params: Mapping[str, str], *, hide_abilities: bool = False
    ) -> GalleryFilter:
        """From the page's query string; anything malformed falls back to its default. No
        sort by CA while it is hidden (display.hide_abilities)."""
        get = params.get
        group = get("group")
        sorts = GALLERY_PLAIN_SORTS if hide_abilities else GALLERY_SORTS
        return cls(
            q=(get("q") or "").strip()[:100],
            where=_choice(get("where"), WHERE_FILTERS, "any"),
            group=group if group in GALLERY_GROUPS else "any",
            role=_choice(get("role"), ROLES, "any"),
            sort=_choice(get("sort"), sorts, "new"),
            page=_page(get("page")),
        )

    @property
    def active(self) -> bool:
        """Whether any filter other than the page and sort is set."""
        return replace(self, page=1, sort="new") != GalleryFilter()


def one_page[PageFilter: (PlayerPageFilter, GalleryFilter, QueueFilter)](
    fetch: Callable[[PageFilter], tuple[list[dict[str, Any]], int]],
    f: PageFilter,
    per_page: int,
) -> tuple[PageFilter, list[dict[str, Any]], int, int]:
    """The filter's page of rows from `fetch(f)` (rows, total), as (filter, rows, total,
    pages). A page past the last one (typed into the pager, or the list has shrunk since)
    gives the last page, and the filter returned says so (Phase 17b)."""
    rows, total = fetch(f)
    pages = page_count(total, per_page)
    if f.page > pages:
        f = replace(f, page=pages)
        rows, total = fetch(f)
        pages = page_count(total, per_page)
    return f, rows, total, pages


@dataclass(frozen=True, slots=True)
class ClubPageFilter(club_queries.ClubFilter, _FilterParamsMixin):
    """My Club workspace filters with request parsing and URL generation."""

    _keep_on_clear = ("tab", "sort")

    @classmethod
    def from_query(
        cls, params: Mapping[str, str], *, hide_abilities: bool = False
    ) -> ClubPageFilter:
        """While CA and PA are hidden (display.hide_abilities), only `PLAIN_SORTS` sort."""
        get = params.get
        tab = get("tab")
        status = get("status")
        origin = get("origin")
        sort = get("sort")
        sorts, default = (
            (club_queries.PLAIN_SORTS, club_queries.PLAIN_DEFAULT_SORT)
            if hide_abilities
            else (club_queries.SORTS, club_queries.DEFAULT_SORT)
        )
        return cls(
            tab=tab if tab in club_queries.TABS else "first_team",
            status=status if status in club_queries.STATUS_FILTERS else "all",
            origin=origin if origin in club_queries.ORIGIN_FILTERS else "all",
            q=(get("q") or "").strip()[:100],
            sort=sort if sort in sorts else default,
        )

    @property
    def active(self) -> bool:
        return bool(self.q) or self.status != "all" or self.origin != "all"


@dataclass(frozen=True, slots=True)
class QueueFilter(_FilterParamsMixin):
    """Filters for the active queue; search and pagination retain the selected scope."""

    _keep_on_clear = ("scope",)
    scope: str = "all"
    group: str = "any"
    q: str = ""
    page: int = 1

    @classmethod
    def from_query(cls, params: Mapping[str, str]) -> QueueFilter:
        scope, group = params.get("scope"), params.get("group")
        return cls(
            scope=scope if scope in ("all", "manual", "auto") else "all",
            group=group if group in ("a", "b", "c") else "any",
            q=(params.get("q") or "").strip()[:100],
            page=_page(params.get("page")),
        )

    @property
    def active(self) -> bool:
        return replace(self, page=1) != QueueFilter()
