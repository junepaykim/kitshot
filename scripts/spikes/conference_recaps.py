"""Present the production recap reader's diagnostics as counts for the FEAT-011 probe."""

from collections import Counter
from collections.abc import Mapping

from kitshot.datasource.conference_recaps import Recap
from kitshot.datasource.conference_recaps import read_recaps as _read_recaps


def read_recaps(
    news: bytes,
    reporter_outlets: Mapping[int, int],
    human_ref: int,
    team_id: int,
    press_manager: bytes,
) -> tuple[list[Recap], Counter[str]]:
    rows, failures = _read_recaps(news, reporter_outlets, human_ref, team_id, press_manager)
    return rows, Counter(failure.reason for failure in failures)
