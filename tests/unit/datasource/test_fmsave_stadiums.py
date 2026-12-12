"""Synthetic stadium tables for the pinned fmsave calendar reader."""

from collections.abc import Iterator
from contextlib import contextmanager
from struct import pack_into
from types import SimpleNamespace

import fmsave
import pytest
from fmsave._context import SaveContext
from fmsave.readers.stadiums import find_stadium_layout, read_stadium_index

BUILD = "27.2.0+2531741"
OLDER_BUILD = "27.1.1+2511875"


def _stadium_bytes(row_bytes: int, *, duplicate: bool = False, terminated: bool = True) -> bytes:
    shift = {181: 0, 184: 3}[row_bytes]
    name = b"Club Ground"
    rows = []
    for ordinal in range(14):
        inline = ordinal == 12
        row = bytearray(row_bytes + (4 + len(name) if inline else 0))
        uid = 100 + ordinal - (1 if duplicate and inline else 0)
        pack_into("<III", row, 0, ordinal, uid, uid)
        pack_into("<HH", row, 38, 1050, 680)
        pack_into("<HHHH", row, 67 + shift, 1000, 640, 1150, 750)
        if inline:
            row[156 + shift] = 16
            pack_into("<I", row, 158 + shift, len(name))
            row[162 + shift : 162 + shift + len(name)] = name
        rows.append(row)
    table = b"header" + b"".join(rows)
    if not terminated:
        return table
    # The closing header is metadata and its allocation UID is not a stadium.
    end = bytearray(21)
    pack_into("<III", end, 0, len(rows), 500, 500)
    end[16] = 1
    pack_into("<I", end, 17, 500)
    return table + end + b"next table"


def _save(build: str, schema: int = 4000) -> fmsave.Save:
    info = SimpleNamespace(
        game="FM27",
        build=build,
        section_schemas={"game_db": schema},
        file_name="synthetic.fm",
        known_build=build == OLDER_BUILD,
    )
    return fmsave.Save(None, info, strict=True)


@pytest.mark.parametrize(("build", "row_bytes"), [(BUILD, 184), (OLDER_BUILD, 181)])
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
        assert save.info.known_build == (build == OLDER_BUILD)
        assert save._strict
        index = save._context.stadium_index()
        assert index is save._context.stadium_index()
        assert index.reached_table_end
        assert dict(index.uid_by_ordinal) == {i: 101 + i for i in range(14)}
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
    index = read_stadium_index(db, find_stadium_layout(4000, BUILD), "synthetic.fm")
    assert len(index.rows) == 14
    assert not index.reached_table_end


def test_new_stadium_layout_does_not_change_the_shared_schema_fallback() -> None:
    assert find_stadium_layout(4000, BUILD).row_bytes == 184
    assert find_stadium_layout(4000, "27.2.0+2531742").row_bytes == 181


def test_another_schema_still_raises_the_unverified_layout_notice() -> None:
    with _save(BUILD, 3999) as save:
        with pytest.warns(fmsave.UnknownBuildWarning, match="3999"):
            layout = save._stadium_layout()
        assert layout.row_bytes == 184
        assert not save.info.known_build
