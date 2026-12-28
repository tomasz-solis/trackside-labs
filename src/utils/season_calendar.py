"""The season's calendar: FastF1's own, or the committed one while FastF1 has none.

FastF1 lists a new season late, and its calendar can be unreachable. Without dates the hourly run
does nothing. ``data/calendars/YEAR.json`` holds the official dates and local start times, used only
until FastF1 lists every race with a start time. A season without such a file is FastF1's alone.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock
from functools import lru_cache
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

CALENDARS = Path(__file__).resolve().parents[2] / "data" / "calendars"
# How many days before the race each of the five sessions runs.
_DAYS_BEFORE = (2, 2, 1, 1, 0)
_SESSIONS = {
    "conventional": ("Practice 1", "Practice 2", "Practice 3", "Qualifying", "Race"),
    "sprint_qualifying": ("Practice 1", "Sprint Qualifying", "Sprint", "Qualifying", "Race"),
}
_RETRY_AFTER_S = 3600.0
_missing_since: dict[int, float] = {}


def _row(entry: dict[str, Any], *, number: int, form: str, sessions: list[Any]) -> dict[str, Any]:
    """Return one FastF1 schedule row. ``sessions`` holds ``(name, local start)`` pairs."""
    import pandas as pd

    row: dict[str, Any] = {
        "RoundNumber": number,
        "Country": entry["country"],
        "Location": entry["location"],
        "OfficialEventName": entry["race"],
        "EventDate": pd.Timestamp(sessions[-1][1].date()),
        "EventName": entry["race"],
        "EventFormat": form,
        "F1ApiSupport": True,
    }
    for index in range(1, 6):
        name, start = sessions[index - 1] if index <= len(sessions) else ("None", pd.NaT)
        row[f"Session{index}"] = name
        row[f"Session{index}Date"] = pd.Timestamp(start)
        row[f"Session{index}DateUtc"] = (
            pd.Timestamp(start.astimezone(UTC).replace(tzinfo=None))
            if isinstance(start, datetime) and index <= len(sessions)
            else pd.NaT
        )
    return row


@lru_cache(maxsize=4)
def committed_schedule(year: int) -> Any | None:
    """Return the committed calendar as a FastF1 ``EventSchedule``, or None without a file."""
    path = CALENDARS / f"{year}.json"
    if not path.exists():
        return None
    import pandas as pd
    from fastf1.events import EventSchedule

    content = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for test in content["testing"]:
        first = date.fromisoformat(test["first_day"])
        starts = [
            datetime.combine(
                first + timedelta(days=day),
                clock.fromisoformat(test["start"]),
                ZoneInfo(test["timezone"]),
            )
            for day in range(test["days"])
        ]
        named = [(f"Practice {day}", start) for day, start in enumerate(starts, 1)]
        rows.append(_row(test, number=0, form="testing", sessions=named))
    for number, race in enumerate(content["races"], 1):
        form = "sprint_qualifying" if race["sprint"] else "conventional"
        day = date.fromisoformat(race["day"])
        starts = [
            datetime.combine(
                day - timedelta(days=before),
                clock.fromisoformat(start),
                ZoneInfo(race["timezone"]),
            )
            for before, start in zip(_DAYS_BEFORE, race["times"], strict=True)
        ]
        named = list(zip(_SESSIONS[form], starts, strict=True))
        rows.append(_row(race, number=number, form=form, sessions=named))
    return EventSchedule(pd.DataFrame(rows), year=year, _force_default_cols=True)


def _load(year: int, load: Callable[[], Any], is_dated: Callable[[Any], bool]) -> Any | None:
    """Return FastF1's answer when it is dated, else None. After a miss, ask again in an hour."""
    if time.monotonic() - _missing_since.get(year, -_RETRY_AFTER_S) < _RETRY_AFTER_S:
        return None
    try:
        given = load()
        if is_dated(given):
            _missing_since.pop(year, None)
            return given
        reason = "it has no race with a start time"
    except Exception as exc:  # noqa: BLE001 - any failure means the committed calendar is better
        reason = str(exc)
    logger.warning("Using the committed %s calendar instead of FastF1's: %s", year, reason)
    _missing_since[year] = time.monotonic()
    return None


def season_schedule(year: int, load: Callable[..., Any], *, include_testing: bool = True) -> Any:
    """Return the season's schedule. ``load`` is ``fastf1.get_event_schedule``."""
    import pandas as pd

    options: dict[str, Any] = {} if include_testing else {"include_testing": False}
    committed = committed_schedule(int(year))
    if committed is None:
        return load(year, **options)

    def _is_dated(schedule: Any) -> bool:
        races = schedule[schedule["EventFormat"].astype(str).str.lower() != "testing"]
        return len(races) > 0 and bool(pd.notna(races["Session5DateUtc"]).all())

    given = _load(int(year), lambda: load(year, **options), _is_dated)
    if given is not None:
        return given
    return committed.copy() if include_testing else committed[~committed.is_testing()]


def season_event(year: int, race: str | int, load: Callable[..., Any]) -> Any:
    """Return one race of the season. ``load`` is ``fastf1.get_event``."""
    import pandas as pd

    committed = committed_schedule(int(year))
    if committed is None:
        return load(year, race)
    given = _load(
        int(year), lambda: load(year, race), lambda event: pd.notna(event["Session5DateUtc"])
    )
    if given is not None:
        return given
    races = committed[~committed.is_testing()]
    if isinstance(race, str):
        return races.get_event_by_name(race)
    return races.get_event_by_round(int(race))
