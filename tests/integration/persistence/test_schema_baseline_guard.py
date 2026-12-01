"""W0 freezes the schema shared by fresh databases and upgrades from v18."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from fixtures.db.schema_v20 import GOLDEN_SCHEMA
from fixtures.db.v18 import install_v18, populate_v18

from kitshot.persistence import db

# W1-L2 promotes the existing tables to v21. Bump this and retain the W0 golden DDL.
EXPECTED_USER_VERSION = 20

_SQL_TOKEN = re.compile(r"""--[^\n]*|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|\w+|\S""", re.DOTALL)


def _normalized_sql(sql: str) -> str:
    # ALTER TABLE ... RENAME TO quotes the table name in sqlite_schema.
    sql = re.sub(r'^CREATE TABLE "(\w+)"', r"CREATE TABLE \1", sql)
    return " ".join(
        token if token.startswith(("'", '"')) else token.lower()
        for token in _SQL_TOKEN.findall(sql)
        if not token.startswith(("--", "/*"))
    )


def _schema(conn: sqlite3.Connection) -> dict[tuple[str, str], dict[str, object]]:
    objects = {}
    for kind, name, sql in conn.execute("SELECT type, name, sql FROM sqlite_schema"):
        # Includes CHECK clauses, partial index predicates and entire trigger bodies.
        details: dict[str, object] = {"sql": _normalized_sql(sql) if sql is not None else None}
        if kind == "table":
            columns = conn.execute(
                'SELECT name, type, "notnull", dflt_value, pk FROM pragma_table_info(?) ORDER BY cid',
                (name,),
            )
            details["columns"] = list(map(tuple, columns))
            keys = conn.execute(
                "SELECT * FROM pragma_foreign_key_list(?) ORDER BY id, seq", (name,)
            )
            details["foreign_keys"] = list(map(tuple, keys))
            # Includes implicit UNIQUE and PRIMARY KEY indexes, even on WITHOUT ROWID tables.
            indexes = conn.execute(
                'SELECT i.name, i."unique", i.origin, i.partial, x.name, x.desc, x.coll, x.key'
                " FROM pragma_index_list(?) AS i, pragma_index_xinfo(i.name) AS x"
                " ORDER BY i.name, x.seqno",
                (name,),
            )
            details["indexes"] = list(map(tuple, indexes))
        objects[kind, name] = details
    return objects


def test_fresh_database_matches_golden_schema(conn: sqlite3.Connection) -> None:
    assert conn.execute("PRAGMA user_version").fetchone()[0] == EXPECTED_USER_VERSION
    with closing(sqlite3.connect(":memory:")) as golden:
        golden.executescript(GOLDEN_SCHEMA)
        assert _schema(conn) == _schema(golden)


def test_v18_upgrade_matches_fresh_schema_and_preserves_rows(
    tmp_path: Path, conn: sqlite3.Connection
) -> None:
    path = tmp_path / "synthetic-v18.db"
    with closing(sqlite3.connect(path)) as legacy:
        legacy.row_factory = sqlite3.Row
        legacy.execute("PRAGMA foreign_keys = ON")
        install_v18(legacy)
        populate_v18(legacy)
        assert legacy.execute("PRAGMA user_version").fetchone()[0] == 18
        before = {}
        for table in (
            "careers",
            "players",
            "traits",
            "images",
            "jobs",
            "settings",
            "settings_history",
        ):
            (row,) = legacy.execute(f"SELECT * FROM {table}")
            before[table] = dict(row)

    with closing(db.connect(path)) as upgraded:
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == EXPECTED_USER_VERSION
        assert _schema(upgraded) == _schema(conn)
        assert upgraded.execute("PRAGMA foreign_key_check").fetchall() == []
        for table, expected in before.items():
            # Compare every v18 column by name so newly added columns are allowed.
            columns = ", ".join(expected)
            (row,) = upgraded.execute(f"SELECT {columns} FROM {table}")
            assert dict(row) == expected, table
