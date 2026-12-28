"""Where a race was won or lost: each car's gap to the winner, split by part of the race.

The split is measured from line-crossing times, so it says where time went, never why.
"Racing laps" mix car, driver, tyres and traffic; the text must not call them pace.

Laps and results are FastF1-shaped frames. Nothing here feeds a forecast.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import combinations
from typing import Any

import pandas as pd

from src.extractors.matched_laps import MatchedLapConfig, _prepare_laps, _valid_race_laps

# Safety car, red flag, virtual safety car and its ending. A local yellow (2) is racing.
_NEUTRALISED = "[4567]"
_MAX_MISS_S = 0.25
_MAX_RACING_JUMP_S = 20.0
_HEADLINE_MIN_S = 3.0
_PARTS = ("opening", "stops_s", "racing")
# The feeds also write "None", "nan" and "UNKNOWN".
_COMPOUNDS = ("SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET")
_BAD_RACE = "this race's timing data is unreliable"
_JUMPY = "one or more racing laps are far off the rest"
# The sport's own limit for a real qualifying lap, against the fastest of that part.
_REAL_LAP = 1.07
_PAIR_LAPS = 8
_PAIR_TYRE_AGE = 5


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


def completed_laps(laps: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """Drop laps past each car's official count.

    The feed adds the lap a car retired on. For a car out on lap 1 it even carries a time, which
    put the car second after a lap it never finished (Monaco 2026).
    """
    official = laps["Driver"].map(results.set_index("Abbreviation")["Laps"])
    return laps[official.isna() | (laps["LapNumber"] <= official)]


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
            car.update(status="withheld", reason=_JUMPY)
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
                car.update(status="withheld", reason=_BAD_RACE)
    red_flag = lead is not None and bool(lead["TrackStatus"].astype(str).str.contains("5").any())
    return {"winner": winner, "laps": total, "red_flag": red_flag, "cars": cars}


def _tyres(own: pd.DataFrame, pit_laps: list[int]) -> list[dict[str, Any]]:
    """Return each set of tyres with its first and last lap.

    The feeds can start a stint one lap away from the stop; the stop's lap decides.
    """
    if "Compound" not in own or "Stint" not in own:
        return []
    sets: list[dict[str, Any]] = []
    for _, stint in own.dropna(subset=["Stint"]).groupby("Stint"):
        named = stint["Compound"].astype(str).str.upper()
        named = named[named.isin(_COMPOUNDS)]
        first = int(stint.index.min())
        after = sets[-1]["from_lap"] if sets else 0
        near = [lap + 1 for lap in pit_laps if abs(lap + 1 - first) <= 1 and lap + 1 > after]
        first = min(near, key=lambda lap: abs(lap - first), default=first)
        sets.append(
            {
                "compound": named.mode().iloc[0] if len(named) else None,
                "from_lap": first if sets else 1,
                "to_lap": int(own.index.max()),
            }
        )
        if len(sets) > 1:
            sets[-2]["to_lap"] = first - 1
    return sets


def team_pace(laps: pd.DataFrame) -> dict[str, float]:
    """Return each team's median green-flag lap, in seconds behind the fastest team.

    Same method as the model's ``team_race_pace.measure_race`` with one stricter rule: a
    driver needs half as many green laps as the busiest car. In Qatar 2026 a car that
    retired after 11 of them, all on heavy fuel, moved its team by over a second.
    """
    green = laps[
        (laps["TrackStatus"].astype(str) == "1")
        & laps["LapTime"].notna()
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
    ]
    if green.empty:
        return {}
    drivers = green.groupby("Driver").agg(
        team=("Team", "first"), laps=("LapTime", "size"), median=("LapTime", "median")
    )
    drivers = drivers[drivers["laps"] >= drivers["laps"].max() / 2]
    teams = drivers.groupby("team")["median"].median().dt.total_seconds()
    return {str(team): round(float(gap), 3) for team, gap in (teams - teams.min()).items()}


def qualifying_pace(results: pd.DataFrame) -> dict[str, float]:
    """Return each team's best official qualifying lap, in seconds behind the fastest team.

    Uses the classified times, so deleted laps never count. A team knocked out early set its
    best lap on a slower track than the front teams, which makes its gap look a little larger.
    """
    best = results[["Q1", "Q2", "Q3"]].min(axis=1).dt.total_seconds()
    teams = best.groupby(results["TeamName"]).min().dropna()
    return {str(team): round(float(gap), 3) for team, gap in (teams - teams.min()).items()}


def real_times(results: pd.DataFrame) -> pd.DataFrame:
    """Return official qualifying times by driver, last part first, without laps never pushed."""
    times = results.set_index("Abbreviation")[["Q3", "Q2", "Q1"]]
    return times.where(times <= times.min() * _REAL_LAP)


def qualifying_events(laps: pd.DataFrame, results: pd.DataFrame) -> dict[str, Any]:
    """Return what disturbed qualifying: a red flag, wet tyres, and who set no time when it counted.

    ``no_time`` holds drivers without a time in the last part they took part in. Ten cars reach
    the last part, and half of the others drop out before the second.
    """
    last_part = {
        driver: "Q3" if place <= 10 else "Q2" if place <= 10 + (len(results) - 10) // 2 else "Q1"
        for driver, place in zip(results["Abbreviation"], results["Position"], strict=True)
    }
    times = results.set_index("Abbreviation")
    wet = laps["Compound"].isin(_COMPOUNDS[3:])
    return {
        "red_flag": bool(laps["TrackStatus"].astype(str).str.contains("5").any()),
        "wet_cars": int(laps.loc[wet, "Driver"].nunique()),
        "no_time": [
            driver for driver, part in last_part.items() if pd.isna(times.loc[driver, part])
        ],
    }


def top_speed(laps: pd.DataFrame, results: pd.DataFrame) -> dict[str, float]:
    """Return each team's best speed trap reading in qualifying, in km/h above the middle car.

    The mean of its cars. A car without a real qualifying lap is left out.
    """
    timed = real_times(results).dropna(how="all").index
    cars = laps[laps["Driver"].isin(timed)].groupby("Driver")
    best = cars.agg(team=("Team", "first"), speed=("SpeedST", "max")).dropna()
    teams = (best["speed"] - best["speed"].median()).groupby(best["team"]).mean()
    return {str(team): round(float(speed), 1) for team, speed in teams.items()}


def _clean_laps(laps: pd.DataFrame, weather: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return each driver's green race laps, without stops and laps far off the rest."""
    prepared = _prepare_laps(laps, weather_data=weather, session_status=pd.DataFrame())
    clean = _valid_race_laps(prepared, weather_mode="mixed", config=MatchedLapConfig())
    return {str(driver): own for driver, own in clean.groupby("Driver")}


def _race_gap(
    clean: Mapping[str, pd.DataFrame], first: str, second: str
) -> tuple[float | None, int]:
    """Return the median gap over laps two drivers drove alike, and how many there were."""
    if first not in clean or second not in clean:
        return None, 0
    both = clean[first].merge(clean[second], on=["LapNumber", "Compound"])
    both = both[(both["TyreLife_x"] - both["TyreLife_y"]).abs() <= _PAIR_TYRE_AGE]
    if len(both) < _PAIR_LAPS:
        return None, len(both)
    return round(float((both["lap_time_s_x"] - both["lap_time_s_y"]).median()), 3), len(both)


def _qualifying_gap(times: pd.DataFrame, first: str, second: str) -> float | None:
    if not {first, second} <= set(times.index):
        return None
    shared = (times.loc[first] - times.loc[second]).dropna()
    return None if shared.empty else round(shared.iloc[0].total_seconds(), 3)


def teammate_gaps(
    laps: pd.DataFrame,
    weather: pd.DataFrame,
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Return each pair of teammates with the first driver's gap to the second, in seconds.

    Minus means the first was faster. The race counts laps both drove on the same race lap and
    compound, on tyres within five laps of age, so fuel and track are equal. Traffic is not
    removed. Qualifying is the last part in which both set a real lap.
    """
    times = real_times(qualifying)
    clean = _clean_laps(laps, weather)
    pairs = []
    for team, cars in results.groupby("TeamName"):
        drivers = sorted(cars["Abbreviation"])
        if len(drivers) != 2:
            continue
        first, second = drivers
        race, count = _race_gap(clean, first, second)
        pairs.append(
            {
                "team": str(team),
                "first": first,
                "second": second,
                "race": race,
                "race_laps": count,
                "qualifying": _qualifying_gap(times, first, second),
            }
        )
    return pairs


def driver_gaps(laps: pd.DataFrame, weather: pd.DataFrame) -> dict[str, float]:
    """Return the race gap between any two drivers, as ``{"HAM-LEC": seconds a lap}``.

    The rule of ``teammate_gaps``, for every pair with enough laps driven alike. Between two teams
    it is car and driver together. Over 2026 one half of the season gives the other at 0.95.
    """
    clean = _clean_laps(laps, weather)
    pairs = combinations(sorted(clean), 2)
    gaps = {f"{first}-{second}": _race_gap(clean, first, second)[0] for first, second in pairs}
    return {pair: gap for pair, gap in gaps.items() if gap is not None}


def _neutral_laps(own: pd.DataFrame) -> list[int]:
    """Return a car's laps under a (virtual) safety car or red flag. A slower car meets it on another lap."""
    flagged = own["TrackStatus"].astype(str).str.contains(_NEUTRALISED)
    return [int(lap) for lap in own.index[flagged]]


def race_trace(laps: pd.DataFrame, account: Mapping[str, Any]) -> dict[str, Any]:
    """Return what the gap chart draws: gap per lap, stops and tyres for every car.

    Gaps are seconds to the winner at the line, never a lap time. A car whose laps do not
    match its official gap gets ``None`` instead of a line that would be wrong.
    """
    total = int(account["laps"])
    frames = {
        str(driver): rows.drop_duplicates("LapNumber").set_index("LapNumber").sort_index()
        for driver, rows in laps[laps["LapNumber"] <= total].groupby("Driver")
    }
    lead = frames.get(str(account["winner"]))
    cars = account["cars"]
    lead_complete = lead is not None and len(lead) == total and bool(lead["Time"].notna().all())
    bad_race = not lead_complete or any(car.get("reason") == _BAD_RACE for car in cars)
    traces: dict[str, dict[str, Any]] = {}
    for car in cars:
        own = frames.get(car["driver"])
        if own is None:
            traces[car["driver"]] = {
                "gaps": None,
                "neutral_laps": [],
                "pit_laps": [],
                "tyres": [],
            }
            continue
        pit_laps = [int(lap) for lap in own.index[own["PitInTime"].notna()]]
        drawn = car["status"] in ("split", "places") or car.get("reason") == _JUMPY
        gaps = None
        if drawn and not bad_race and lead is not None:
            seconds = (own["Time"] - lead["Time"]).dt.total_seconds().reindex(range(1, total + 1))
            if seconds.notna().any():
                gaps = [None if pd.isna(value) else round(float(value), 2) for value in seconds]
        traces[car["driver"]] = {
            "gaps": gaps,
            "neutral_laps": _neutral_laps(own),
            "pit_laps": pit_laps,
            "tyres": _tyres(own, pit_laps),
        }
    return {"neutral_laps": [] if lead is None else _neutral_laps(lead), "cars": traces}


_PIT_COLUMNS = ("PitInTime", "PitOutTime")
_WHERE = {
    "opening": "on the opening lap",
    "stops_s": "on laps with a stop or a (virtual) safety car",
    "racing": "over the racing laps",
}


def _listed(parts: list[tuple[str, float]], red_flag: bool) -> str:
    where = dict(_WHERE)
    if red_flag:
        where["stops_s"] = "on laps with a stop, a (virtual) safety car or a red flag"
    items = [f"{abs(seconds):.1f} s {where[name]}" for name, seconds in parts]
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def account_line(car: Mapping[str, Any], *, red_flag: bool = False) -> str:
    """Return one fixed sentence: where a car gained and lost to the winner. Measured facts only."""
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
    return f"{text}."
