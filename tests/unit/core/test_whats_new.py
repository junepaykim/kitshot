"""Which notes the What's new window shows, and when it opens by itself."""

from __future__ import annotations

from kitshot.core.whats_new import Plan, Release, parse_version, plan, recent


def rel(version: str, *lines: str, ko: tuple[str, ...] = ()) -> Release:
    notes = {"en": {"new": tuple(lines)}} if lines else {"en": {"new": ()}}
    if ko:
        notes["ko"] = {"fixed": ko}
    return Release(version, None, notes)


NOTES = (
    rel("0.11.0", "eleven"),
    rel("0.10.1"),  # a patch with nothing to tell
    rel("0.10.0", "ten"),
    rel("0.9.0", "nine"),
    rel("0.8.1", "eight one"),
    rel("0.8.0", "eight"),
)


def versions(p: Plan) -> list[str]:
    return [r.version for r in p.releases]


def test_versions_compare_as_numbers() -> None:
    assert parse_version("0.10.0") > parse_version("0.9.0")  # type: ignore[operator]
    assert parse_version("v1.2.3") == (1, 2, 3)
    assert parse_version("1.2") is None and parse_version("1.2.3rc1") is None
    assert parse_version(None) is None


def test_a_first_install_is_recorded_quietly() -> None:
    assert plan(None, "0.11.0", NOTES) == Plan("record")
    assert plan("not a version", "0.11.0", NOTES) == Plan("record")


def test_an_upgrade_shows_the_new_releases_newest_first() -> None:
    p = plan("0.10.0", "0.11.0", NOTES)
    assert p.action == "show" and versions(p) == ["0.11.0"] and not p.more


def test_a_jump_keeps_skipped_releases_up_to_the_limit() -> None:
    p = plan("0.8.0", "0.11.0", NOTES)
    assert versions(p) == ["0.11.0", "0.10.0", "0.9.0"] and p.more
    assert versions(plan("0.8.0", "0.11.0", NOTES, limit=5)) == [
        "0.11.0",
        "0.10.0",
        "0.9.0",
        "0.8.1",
    ]


def test_a_downgrade_or_the_same_version_shows_nothing() -> None:
    assert plan("0.11.0", "0.11.0", NOTES) == Plan("none")
    assert plan("0.11.0", "0.9.0", NOTES) == Plan("none")
    assert plan("0.9.0", "dev", NOTES) == Plan("none")


def test_a_patch_without_notes_is_recorded_quietly() -> None:
    assert plan("0.10.0", "0.10.1", NOTES) == Plan("record")


def test_releases_beyond_this_version_are_not_shown() -> None:
    p = plan("0.8.1", "0.9.0", NOTES)
    assert versions(p) == ["0.9.0"]


def test_recent_lists_the_newest_notes_up_to_this_version() -> None:
    assert versions(recent("0.10.1", NOTES)) == ["0.10.0", "0.9.0", "0.8.1"]
    assert recent("0.1.0", NOTES) == Plan("none")


def test_lines_fall_back_to_english_and_keep_category_order() -> None:
    r = Release(
        "1.0.0",
        "2026-11-29",
        {"en": {"fixed": ("f",), "new": ("n",), "improved": ()}, "ko": {"fixed": ("고침",)}},
    )
    assert r.lines("en") == (("new", ("n",)), ("fixed", ("f",)))
    assert r.lines("ko") == (("fixed", ("고침",)),)
    assert r.lines("de") == r.lines("en")
