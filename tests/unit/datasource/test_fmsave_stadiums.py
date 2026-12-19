"""Synthetic stadium tables for the pinned fmsave calendar reader."""

from collections.abc import Iterator
from contextlib import contextmanager
from struct import pack_into
from types import SimpleNamespace

import fmsave
import pytest
from fmsave._context import SaveContext
from fmsave._layouts import known_builds
from fmsave.readers.stadiums import find_stadium_layout, read_stadium_index

BUILD = "27.2.1+2536568"
PREVIOUS_BUILD = "27.2.0+2531741"
OLDER_BUILD = "27.1.1+2511875"
KNOWN_BUILD = "27.0.0+2486695"
STADIUM_IDS = (101, 702, 107, 419, 112, 131, 162, 173, 189, 209, 330, 341, 370, 583)


def _stadium_bytes(row_bytes: int, *, duplicate: bool = False, terminated: bool = True) -> bytes:
    shift = {181: 0, 184: 3}[row_bytes]
    name = b"Club Ground"
    rows = []
    for ordinal in range(len(STADIUM_IDS)):
        inline = ordinal == 12
        row = bytearray(row_bytes + (4 + len(name) if inline else 0))
        # A row's opening words carry the preceding ground's ID.
        uid = STADIUM_IDS[ordinal - 1] if ordinal else 100
        if duplicate and ordinal == 13:
            uid = STADIUM_IDS[11]
        pack_into("<III", row, 0, ordinal, uid, uid)
        pack_into("<HH", row, 38, 1050, 680)
        pack_into("<HHHH", row, 67 + shift, 1000, 640, 1150, 750)
        if row_bytes == 184:
            row[79] = 1  # Full row, including the optional 66-byte block.
        if inline:
            row[156 + shift] = 16
            pack_into("<I", row, 158 + shift, len(name))
            row[162 + shift : 162 + shift + len(name)] = name
        rows.append(row)
    table = b"header" + b"".join(rows)
    if not terminated:
        return table
    # The closing header confirms the last ground's ID with three copies.
    end = bytearray(21)
    uid = STADIUM_IDS[-1]
    pack_into("<III", end, 0, len(rows), uid, uid)
    end[16] = 1
    pack_into("<I", end, 17, uid)
    return table + end + b"next table"


def _save(build: str, schema: int = 4000) -> fmsave.Save:
    info = SimpleNamespace(
        game="FM27",
        build=build,
        section_schemas={"game_db": schema},
        file_name="synthetic.fm",
        known_build=build in known_builds(),
    )
    return fmsave.Save(None, info, strict=True)


@pytest.mark.parametrize(
    ("build", "row_bytes"),
    [(BUILD, 184), (PREVIOUS_BUILD, 184), (OLDER_BUILD, 181), (KNOWN_BUILD, 181)],
)
def test_layout_reads_named_and_unnamed_rows_to_the_terminator(
    build: str, row_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def borrowed(_context: SaveContext, section: str) -> Iterator[bytes]:
        assert section == "game_db"
        yield _stadium_bytes(row_bytes)

    monkeypatch.setattr(SaveContext, "section", borrowed)
    with _save(build) as save:
        assert save._stadium_layout().row_bytes == row_bytes
        assert save.info.known_build == (build == KNOWN_BUILD)
        assert save._strict
        index = save._context.stadium_index()
        assert index is save._context.stadium_index()
        assert index.reached_table_end
        assert dict(index.uid_by_ordinal) == dict(enumerate(STADIUM_IDS))
        assert index.rows[11].name is None
        named = index.rows[12]
        assert named.name == "Club Ground"
        assert (named.pitch_length, named.pitch_width) == (1050, 680)
        assert (named.pitch_min_length, named.pitch_min_width) == (1000, 640)
        assert (named.pitch_max_length, named.pitch_max_width) == (1150, 750)
    assert save.closed


@pytest.mark.parametrize(
    ("db", "error"),
    [
        pytest.param(_stadium_bytes(184, duplicate=True), "stadium uid", id="duplicate"),
        pytest.param(_stadium_bytes(184)[: 12 * 184], "no stadium table", id="truncated"),
    ],
)
def test_malformed_stadium_data_remains_an_error(
    db: bytes, error: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    @contextmanager
    def borrowed(_context: SaveContext, _section: str) -> Iterator[bytes]:
        yield db

    monkeypatch.setattr(SaveContext, "section", borrowed)
    with _save(BUILD) as save, pytest.raises(fmsave.ReaderCheckError, match=error):
        save._context.stadium_index()


def test_missing_closing_header_leaves_the_stadium_table_incomplete() -> None:
    db = _stadium_bytes(184, terminated=False)
    index = read_stadium_index(db, find_stadium_layout(4000, BUILD).layout, "synthetic.fm")
    assert dict(index.uid_by_ordinal) == dict(enumerate(STADIUM_IDS[:-1]))
    assert not index.reached_table_end


def test_mismatched_closing_uid_leaves_the_last_ground_unconfirmed() -> None:
    db = bytearray(_stadium_bytes(184))
    pack_into("<I", db, db.index(b"next table") - 4, 500)
    index = read_stadium_index(bytes(db), find_stadium_layout(4000, BUILD).layout, "synthetic.fm")
    assert dict(index.uid_by_ordinal) == dict(enumerate(STADIUM_IDS[:-1]))
    assert not index.reached_table_end


@pytest.mark.parametrize(("word_offset", "value"), [(0, 14), (8, 999)])
def test_invalid_following_boundary_ends_the_stadium_walk(word_offset: int, value: int) -> None:
    db = bytearray(_stadium_bytes(184))
    # Corrupt the boundary after the inline name, past the locator's required prefix.
    next_row = len(b"header") + 13 * 184 + 4 + len(b"Club Ground")
    pack_into("<I", db, next_row + word_offset, value)
    index = read_stadium_index(bytes(db), find_stadium_layout(4000, BUILD).layout, "synthetic.fm")
    assert dict(index.uid_by_ordinal) == dict(enumerate(STADIUM_IDS[:12]))
    assert not index.reached_table_end


def test_stadium_layout_reuses_only_matching_minor_hotfixes() -> None:
    exact = find_stadium_layout(4000, BUILD)
    assert exact.exact and exact.layout.row_bytes == 184
    for build in ("27.2.1+2536569", "27.2.0+2531742"):
        match = find_stadium_layout(4000, build)
        assert match.same_minor_hotfix and match.layout.row_bytes == 184
    assert find_stadium_layout(4000, "27.3.0+2536570").layout.row_bytes == 181


def test_another_schema_still_raises_the_unverified_layout_notice() -> None:
    with _save(BUILD, 3999) as save:
        with pytest.warns(fmsave.UnknownBuildWarning, match="3999"):
            layout = save._stadium_layout()
        assert layout.row_bytes == 184
        assert not save.info.known_build
