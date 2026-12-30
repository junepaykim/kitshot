"""Build a v0.1.8 database from frozen SQL for migration tests."""

import sqlite3
from pathlib import Path


def install_v18(conn: sqlite3.Connection) -> None:
    """Install the historical schema on an empty test connection."""
    conn.executescript(Path(__file__).with_suffix(".sql").read_text(encoding="utf-8"))


def install_interrupted_v18(conn: sqlite3.Connection) -> None:
    """The previously committed first step of a fresh installation before v19."""
    install_v18(conn)
    conn.executescript("""
        CREATE TABLE model_onboarding (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            origin TEXT NOT NULL CHECK (origin IN ('new', 'upgrade')),
            decision TEXT NOT NULL CHECK (decision IN ('pending', 'accepted', 'dismissed'))
        );
        INSERT INTO model_onboarding VALUES (1, 'new', 'pending');
    """)
