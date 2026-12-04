"""Global custom manager wardrobe presets."""

import sqlite3

from kitshot.persistence.jobs import now


def list_custom(conn: sqlite3.Connection) -> list[dict]:
    return [
        dict(row)
        for row in conn.execute(
            "SELECT id, name, prompt FROM studio_presets ORDER BY created_at, id"
        )
    ]


def insert(conn: sqlite3.Connection, name: str, prompt: str) -> dict:
    row = conn.execute(
        "INSERT INTO studio_presets (name,prompt,created_at) VALUES (?,?,?)"
        " RETURNING id,name,prompt",
        (name, prompt, now()),
    ).fetchone()
    return dict(row)


def delete(conn: sqlite3.Connection, preset_id: int) -> bool:
    return 0 < preset_id < 2**63 and bool(
        conn.execute("DELETE FROM studio_presets WHERE id=?", (preset_id,)).rowcount
    )
