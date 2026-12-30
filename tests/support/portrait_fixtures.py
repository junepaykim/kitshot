"""Current-schema synthetic portraits, without publication or retention transitions."""

import sqlite3
from pathlib import Path

from PIL import Image


def insert_portrait(
    conn: sqlite3.Connection, root: Path, row: dict[str, str | int | None], image: Image.Image
) -> int:
    """Insert a portrait with the standard history metadata unless supplied by the caller."""
    master = root / str(row["master_path"])
    master.parent.mkdir(parents=True, exist_ok=True)
    image.save(master)
    metadata: dict[str, str | int | None] = {"model": "m", "prompt": "p", "negative_prompt": "n"}
    metadata.update(seed=7, created_at="2025-01-01")
    flags = {"check_result": '{"passed":true}', "held": None, "applied_at": None}
    return conn.execute(
        "INSERT INTO images(career_id,unique_id,version,reason,group_name,model,prompt,"
        " negative_prompt,seed,created_at,master_path,is_current,check_result,held,applied_at)"
        " VALUES(:career_id,:unique_id,:version,'redraw','a',:model,:prompt,:negative_prompt,"
        " :seed,:created_at,:master_path,:is_current,:check_result,:held,:applied_at) RETURNING id",
        metadata | flags | row,
    ).fetchone()[0]
