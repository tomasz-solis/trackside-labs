"""What pre-season testing shows about the cars: how they are driven, never how quick a lap was.

Teams hide their pace in testing with fuel and engine modes, so lap times mislead. The speed a car
carries through a corner hides less. Each finished testing day is measured once, one car at a time
(a whole day of car data does not fit in the hourly job), after taking out the tyre, its age, the
time of day and the fuel a car must still carry to finish its run.

No forecast reads this. It is a rough order of the pack with a range for every team: over the
tests of 2023 to 2026 it matched the first four races at 0.64, last season's standings at 0.72.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from src.data import openf1
from src.data.openf1_session import build_laps_frame, lap_track_status
from src.extractors.car_track_traits import (
    _APEX_WINDOW_M,
    _FULL_THROTTLE,
    _MAX_APEX_GAP_KPH,
    _corner_class,
    _match_corner,
    speed_dips,
)
from src.utils.json_io import json_safe

logger = logging.getLogger(__name__)

ARTIFACT_TYPE = "testing_traits"
# Top speed is left out: in testing it changes from day to day with the engine mode. Fast corners
# are too: Bahrain has one or two.
SIGNS = ("slow", "medium", "full_throttle", "throttle_pickup")
# Chosen on 39 practice sessions of 2026. The 2026 tests had been read by then, so only the tests
# of 2023 to 2025 check it cleanly.
ORDER_SIGN = "medium"
_DRY = ("SOFT", "MEDIUM", "HARD")
_MIN_SPEED_KPH = 40  # leaves out the garage, which is most of a testing day
_MIN_SAMPLES = 200
_SLOWEST_LAP = 1.12  # of the day's best
_MIN_TEAM_LAPS = 10
_MIN_TEAMS = 5
_PUBLISHED_AFTER = timedelta(hours=1)
# How much more a team moves from testing to the first races than from day to day. At 2, the ranges
# held 37 of 41 places in 2023 to 2026; at 1, 29.
_TO_THE_RACES = 2.0
_DRAWS = 4000

Trace = dict[str, np.ndarray]


def _car(session_key: Any, number: int, t0: pd.Timestamp) -> Trace | None:
    """Return one car's time, speed and throttle over the day, without the time in the garage."""
    rows = openf1._get(
        "car_data",
        cache=False,
        session_key=session_key,
        driver_number=number,
        **{"speed>": _MIN_SPEED_KPH},
    )
    if not rows:
        return None
    frame = pd.DataFrame(rows, columns=["date", "speed", "throttle"])
    at = pd.to_datetime(frame["date"], format="ISO8601", utc=True).dt.tz_localize(None) - t0
    frame["at"] = at.dt.total_seconds()
    frame = frame.drop_duplicates("at").sort_values("at")
    throttle = frame["throttle"].astype(float)
    return {
        "at": frame["at"].to_numpy(dtype=float),
        "speed": frame["speed"].to_numpy(dtype=float),
        # 104 means no reading.
        "throttle": throttle.where(throttle <= 100).to_numpy(),
    }


def _trace(car: Trace, lap: Any) -> Trace | None:
    """Return one lap of a car's data with the distance driven, or None when too little is there."""
    first, last = np.searchsorted(
        car["at"], [lap.LapStartTime.total_seconds(), lap.Time.total_seconds()]
    )
    if last - first < _MIN_SAMPLES:
        return None
    part = {name: values[first:last] for name, values in car.items()}
    steps = np.diff(part["at"]) * part["speed"][1:] / 3.6
    return part | {"dist": np.r_[0.0, np.cumsum(steps)]}


def _lap_signs(trace: Trace, reference: Trace, corners: np.ndarray) -> dict[str, float]:
    """Return a lap's lowest speed and metres to full throttle per corner, and its share at full throttle."""
    dist, speed, throttle = trace["dist"], trace["speed"], trace["throttle"]
    flat = throttle >= _FULL_THROTTLE
    row = {"full_throttle": 100 * float(np.diff(dist)[flat[1:]].sum() / dist[-1])}
    ends = np.r_[corners[1:], reference["dist"][-1]]
    for number, (corner, end) in enumerate(zip(corners, ends, strict=True)):
        at = _match_corner((reference["dist"], reference["speed"]), dist, speed, corner)
        near = np.flatnonzero(np.abs(dist - at) <= _APEX_WINDOW_M)
        if not near.size:
            continue
        apex = near[np.argmin(speed[near])]
        row[f"apex{number}"] = float(speed[apex])
        after = np.flatnonzero(flat[apex:])
        if after.size and (metres := dist[apex + after[0]] - dist[apex]) < end - corner:
            row[f"pickup{number}"] = float(metres)
    return row


def _by_kind(laps: pd.DataFrame) -> pd.DataFrame:
    """Turn the corner columns into one value per kind of corner, against the field's usual lap."""
    apex = laps.filter(regex=r"^apex\d+$")
    pickup = laps.filter(regex=r"^pickup\d+$")
    usual = apex.median()
    gap = (apex - usual).where((apex - usual).abs() <= _MAX_APEX_GAP_KPH)
    kinds = usual.map(_corner_class)
    signs = laps.drop(columns=[*apex.columns, *pickup.columns])
    for kind in ("slow", "medium"):
        signs[kind] = gap[kinds.index[kinds == kind]].mean(axis=1)
    signs["throttle_pickup"] = (pickup - pickup.median()).mean(axis=1)
    return signs


def _team_values(laps: pd.DataFrame, sign: str) -> pd.Series:
    """Return each team's value of one sign against the middle team, like for like."""
    laps = laps.dropna(subset=[sign, "life"])
    counts = laps["team"].value_counts()
    laps = laps[laps["team"].map(counts) >= _MIN_TEAM_LAPS]
    teams = pd.get_dummies(laps["team"], dtype=float)
    if teams.shape[1] < _MIN_TEAMS:
        return pd.Series(dtype=float)
    hour = laps["start"] / 3600 - 4.5
    known = pd.concat(
        [
            teams,
            pd.get_dummies(laps["compound"], dtype=float).iloc[:, 1:],
            laps["life"].clip(upper=30),
            # A car cannot refuel during a run, so the laps still to come set its least fuel.
            laps["laps_to_come"].clip(upper=25),
            hour.rename("hour"),
            (hour**2).rename("hour2"),
            (hour**3).rename("hour3"),
        ],
        axis=1,
    )
    # A run of many laps says less per lap than many short runs.
    weight = laps.groupby(["driver", "stint"])[sign].transform("size").to_numpy() ** -0.25
    fitted, *_ = np.linalg.lstsq(
        known.to_numpy(dtype=float) * weight[:, None], laps[sign].to_numpy() * weight, rcond=None
    )
    values = pd.Series(fitted[: teams.shape[1]], index=teams.columns)
    return values - values.median()


def measure_day(session_key: Any, start: Any) -> dict[str, Any] | None:
    """Return each team's signs and laps for one finished testing day, or None without enough laps.

    Speeds are km/h, ``full_throttle`` is % of the lap and ``throttle_pickup`` is metres from a
    corner's slowest point to full throttle, all against the middle team of that day.
    """
    t0 = pd.Timestamp(start).tz_convert("UTC").tz_localize(None)
    drivers = openf1._driver_table(session_key)
    lap_rows = openf1._get("laps", cache=False, session_key=session_key)
    stints = openf1._get("stints", session_key=session_key)
    laps = build_laps_frame(lap_rows, stints, drivers, t0, last_lap_is_in_lap=True)
    if laps.empty:
        return None
    laps["TrackStatus"] = lap_track_status(
        laps, openf1._get("race_control", session_key=session_key), t0
    )
    run = laps.groupby(["Driver", "Stint"])["LapNumber"]
    laps["laps_to_come"] = run.transform("max") - laps["LapNumber"]
    laps = laps[laps["IsAccurate"] & laps["TrackStatus"].eq("1") & laps["Compound"].isin(_DRY)]
    laps = laps[laps["LapTime"] <= laps["LapTime"].min() * _SLOWEST_LAP].sort_values("LapTime")

    reference: Trace | None = None
    corners = np.array([])
    rows = []
    # The driver of the day's best lap comes first: that lap says where the corners are.
    for number, own in laps.groupby("DriverNumber", sort=False):
        car = _car(session_key, int(str(number)), t0)
        if car is None:
            continue
        for lap in own.itertuples():
            trace = _trace(car, lap)
            if trace is None:
                continue
            if reference is None:
                reference, corners = trace, speed_dips(trace["dist"], trace["speed"])
            rows.append(
                {
                    "team": lap.Team,
                    "driver": lap.Driver,
                    "stint": lap.Stint,
                    "compound": lap.Compound,
                    "life": lap.TyreLife,
                    "laps_to_come": lap.laps_to_come,
                    "start": lap.LapStartTime.total_seconds(),
                    **_lap_signs(trace, reference, corners),
                }
            )
    if not rows:
        return None
    signs = _by_kind(pd.DataFrame(rows))
    values = pd.DataFrame({sign: _team_values(signs, sign) for sign in SIGNS})
    if values.empty:
        return None
    counts = signs["team"].value_counts()
    return {
        str(team): {"laps": int(counts[team])}
        | {sign: round(float(value), 2) for sign, value in row.items()}
        for team, row in values.iterrows()
    }


def pack_order(days: dict[str, dict[str, Any]], sign: str = ORDER_SIGN) -> list[dict[str, Any]]:
    """Return the teams from the quickest in medium corners, each with the places it could hold.

    ``behind_kph`` is the gap to the first team. ``best_place`` and ``worst_place`` should
    hold its race pace over the first four races 9 times in 10; one day alone has no range.
    """
    table = pd.DataFrame(
        {day: {team: row.get(sign) for team, row in teams.items()} for day, teams in days.items()},
        dtype=float,
    ).dropna(how="all")
    if table.empty:
        return []
    mean = table.mean(axis=1).sort_values(ascending=False)
    seen = table.notna().sum(axis=1)[mean.index]
    left = table.sub(table.mean(axis=1), axis=0).to_numpy()
    spare = int(np.isfinite(left).sum()) - len(table)
    ranges: list[tuple[int, int]] | None = None
    if spare > 0:
        error = _TO_THE_RACES * np.sqrt(np.nansum(left**2) / spare / seen.to_numpy())
        draws = np.random.default_rng(0).normal(mean.to_numpy(), error, (_DRAWS, len(mean)))
        places = (-draws).argsort(axis=1).argsort(axis=1) + 1
        low, high = np.quantile(places, [0.05, 0.95], axis=0, method="nearest")
        ranges = list(zip(low.astype(int).tolist(), high.astype(int).tolist(), strict=True))
    return [
        {
            "team": str(team),
            "place": place,
            "behind_kph": round(float(mean.iloc[0] - value), 1),
            "best_place": ranges[place - 1][0] if ranges else None,
            "worst_place": ranges[place - 1][1] if ranges else None,
            "days": int(seen[team]),
            "laps": sum(int(teams[team]["laps"]) for teams in days.values() if team in teams),
        }
        for place, (team, value) in enumerate(mean.items(), 1)
    ]


def _finished_days(year: int, now: datetime) -> list[tuple[str, Any, Any]]:
    """Return date, session key and start of each testing day that has ended and been published."""
    days = []
    for meeting in openf1._get("meetings", year=int(year)):
        if "testing" not in str(meeting.get("meeting_name", "")).lower():
            continue
        for session in openf1._get("sessions", meeting_key=meeting["meeting_key"]):
            end = openf1._parse_time(session.get("date_end"))
            if not session.get("is_cancelled") and end and end + _PUBLISHED_AFTER <= now:
                start = session["date_start"]
                days.append((str(start)[:10], session["session_key"], start))
    return sorted(days)


def refresh_testing_traits(
    year: int, *, store: Any = None, now: datetime | None = None
) -> dict[str, Any]:
    """Measure each finished testing day the store lacks, save after every day, return it all.

    A day that fails is asked for again on the next run; the days before it are kept.
    """
    if store is None:
        from src.persistence.artifact_store import ArtifactStore

        store = ArtifactStore()
    key = f"{int(year)}::{ARTIFACT_TYPE}"
    saved = store.load_artifact(ARTIFACT_TYPE, key, strict=True) or {"year": int(year), "days": {}}
    moment = now or datetime.now(UTC)
    for day, session_key, start in _finished_days(year, moment):
        if day in saved["days"]:
            continue
        measured = measure_day(session_key, start)
        if measured is None:
            logger.warning("Testing day %s has too few laps to measure", day)
            continue
        days = dict(sorted({**saved["days"], day: json_safe(measured)[0]}.items()))
        saved = {"year": int(year), "days": days, "order": pack_order(days)}
        store.save_artifact(ARTIFACT_TYPE, key, saved | {"last_updated": moment.isoformat()})
        logger.info("Measured testing day %s: %d teams", day, len(measured))
    return saved
