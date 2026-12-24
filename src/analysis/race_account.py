"""Where a race was won or lost: each car's gap to the winner, split by part of the race.

The split is measured from line-crossing times, so it says where time went, never why.
"Racing laps" mix car, driver, tyres and traffic; the text must not call them pace.

Laps and results are FastF1-shaped frames. Nothing here feeds a forecast.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pandas as pd

# Safety car, red flag, virtual safety car and its ending. A local yellow (2) is racing.
_NEUTRALISED = "[4567]"
_MAX_MISS_S = 0.25
_MAX_RACING_JUMP_S = 20.0
_HEADLINE_MIN_S = 3.0
_PARTS = ("opening", "stops_s", "racing")


def _added_time(miss: float) -> float | None:
    """Return the seconds the official result adds after the line, or None if unexplained.

    Line times match the official gaps to 0.2 s, and time penalties come in steps of 5 s, so
    a miss is a penalty when it is a multiple of 5 s and bad timing data otherwise.
    """
    step = 5.0 * round(miss / 5.0)
    return step if abs(miss - step) <= _MAX_MISS_S else None


def _split(gap_change: pd.Series, neutral: pd.Series) -> dict[str, float]:
    opening = gap_change.index == 1
    stops = neutral.to_numpy() & ~opening
    return {
        "opening": float(gap_change[opening].sum()),
        "stops_s": float(gap_change[stops].sum()),
        "racing": float(gap_change[~opening & ~stops].sum()),
    }


def _headline(split: Mapping[str, float]) -> str | None:
    """Return the one part that cost at least 3 s and half of everything gained and lost."""
    part = max(_PARTS, key=lambda name: split[name])
    total = sum(abs(split[name]) for name in _PARTS)
    return part if split[part] >= max(_HEADLINE_MIN_S, total / 2) else None


def _stops(laps: pd.DataFrame) -> int:
    return int(laps["PitInTime"].notna().sum())


def _number(value: Any) -> int | None:
    return None if value is None or pd.isna(value) else int(value)


def race_account(laps: pd.DataFrame, results: pd.DataFrame) -> dict[str, Any]:
    """Split every lead-lap car's gap to the winner into opening lap, stops and racing laps.

    Args:
        laps: ``Driver, LapNumber, Time, TrackStatus, PitInTime, PitOutTime`` per lap.
        results: ``Abbreviation, LastName, Position, GridPosition, Laps, Time``; ``Time``
            is the official gap to the winner.

    Returns:
        ``winner``, ``laps`` and one entry per car. ``status`` is ``winner``, ``split``,
        ``places`` (lapped or retired) or ``withheld`` with a ``reason``. Positive seconds
        are time lost to the winner.
    """
    table = results.set_index("Abbreviation").sort_values("Position")
    if laps.empty or table.empty or pd.isna(table["Position"].iloc[0]):
        return {"winner": None, "laps": 0, "cars": [], "reason": "no laps or no result"}
    winner = str(table.index[0])
    # The official lap count, because OpenF1 adds an empty lap after the flag.
    total = _number(table["Laps"].iloc[0]) or 0
    frames = {
        str(driver): rows.drop_duplicates("LapNumber").set_index("LapNumber").sort_index()
        for driver, rows in laps[laps["LapNumber"] <= total].groupby("Driver")
    }
    first_lap = {driver: rows["Time"].get(1) for driver, rows in frames.items() if 1 in rows.index}
    after_lap_1 = pd.Series(first_lap, dtype="timedelta64[ns]").dropna().rank(method="first")
    lead = frames.get(winner)
    lead_complete = lead is not None and len(lead) == total and bool(lead["Time"].notna().all())

    cars: list[dict[str, Any]] = []
    misses: list[float] = []
    for driver, result in table.iterrows():
        code = str(driver)
        own = frames.get(code, laps.iloc[0:0].set_index("LapNumber"))
        car: dict[str, Any] = {
            "driver": code,
            "name": str(result.get("LastName") or code),
            "position": _number(result["Position"]),
            "grid": _number(result.get("GridPosition")),
            "after_lap_1": _number(after_lap_1.get(code)),
            "stops": _stops(own),
        }
        cars.append(car)
        if code == winner:
            car["status"] = "winner"
            continue
        if (_number(result["Laps"]) or 0) < total:
            car["status"] = "places"
            continue
        if not lead_complete or len(own) != total or own["Time"].isna().any():
            car.update(status="withheld", reason="lap times are missing")
            continue
        if pd.isna(result.get("Time")):
            car.update(status="withheld", reason="no official gap")
            continue
        assert lead is not None
        gap = (own["Time"] - lead["Time"]).dt.total_seconds()
        change = gap.diff().fillna(gap)
        exact = own["TrackStatus"].astype(str).str.contains(_NEUTRALISED) | lead[
            "TrackStatus"
        ].astype(str).str.contains(_NEUTRALISED)
        # One lap each side: the field slows and restarts across the flagged laps.
        wide = exact | exact.shift(1, fill_value=False) | exact.shift(-1, fill_value=False)
        pits = pd.concat(
            [frame[column].notna() for frame in (own, lead) for column in _PIT_COLUMNS], axis=1
        ).any(axis=1)
        split = _split(change, wide | pits)
        official = float(result["Time"].total_seconds())
        miss = official - float(gap.iloc[-1])
        misses.append(miss)
        added = _added_time(miss)
        if added is None:
            car.update(status="withheld", reason="the laps do not add up to the official gap")
            continue
        racing = change[~(wide | pits) & (change.index != 1)]
        steady = float(racing.median() * len(racing)) if len(racing) else 0.0
        if abs(split["racing"] - steady) > _MAX_RACING_JUMP_S:
            car.update(status="withheld", reason="one or more racing laps are far off the rest")
            continue
        headline = _headline(split)
        car.update(
            status="split",
            gap=round(official, 3),
            added=added,
            headline=headline if headline == _headline(_split(change, exact | pits)) else None,
            **{name: round(split[name], 3) for name in _PARTS},
        )
    if misses and sum(abs(miss) <= _MAX_MISS_S for miss in misses) < len(misses) / 2:
        # One car off by a penalty is normal; most cars off means a broken feed (Mexico 2026).
        for car in cars:
            if car["status"] == "split":
                for key in ("gap", "added", "headline", *_PARTS):
                    del car[key]
                car.update(status="withheld", reason="this race's timing data is unreliable")
    red_flag = lead is not None and bool(lead["TrackStatus"].astype(str).str.contains("5").any())
    return {"winner": winner, "laps": total, "red_flag": red_flag, "cars": cars}


_PIT_COLUMNS = ("PitInTime", "PitOutTime")
_WHERE = {
    "opening": "on the opening lap",
    "stops_s": "on laps with a stop or safety car",
    "racing": "over the racing laps",
}


def _listed(parts: list[tuple[str, float]], red_flag: bool) -> str:
    where = dict(_WHERE)
    if red_flag:
        where["stops_s"] = "on laps with a stop, safety car or red flag"
    items = [f"{abs(seconds):.1f} s {where[name]}" for name, seconds in parts]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def account_line(car: Mapping[str, Any], winner_name: str, *, red_flag: bool = False) -> str:
    """Return the one fixed sentence shown under a car's chart. Measured facts only."""
    name = car["name"]
    if car["status"] == "withheld":
        return f"No split for {name}: {car['reason']}."
    if car["status"] != "split":
        return ""
    parts = [(part, float(car[part])) for part in _PARTS if abs(car[part]) >= 0.05]
    lost = [item for item in parts if item[1] > 0]
    gained = [item for item in parts if item[1] < 0]
    pieces = []
    if gained:
        pieces.append(f"gained {_listed(gained, red_flag)}")
    if lost:
        pieces.append(f"lost {_listed(lost, red_flag)}")
    text = f"{name} " + (", but ".join(pieces) if pieces else "matched the winner throughout")
    if car["added"]:
        verb = "adds" if car["added"] > 0 else "takes off"
        text += f". The official result {verb} {abs(car['added']):.0f} s"
    return f"{text}. {winner_name} won by {car['gap']:.1f} s."
