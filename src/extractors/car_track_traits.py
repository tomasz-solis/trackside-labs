"""Measure car traits per team and the matching composition of each track.

Car traits, per team, relative to the field median of the same session:

- ``top_speed``: max speed on each driver's fastest qualifying lap (km/h).
- ``slow``, ``medium``, ``fast``: apex speed at each circuit corner, by the field
  median apex speed of that corner (< 140, 140 to 210, > 210 km/h). Each lap is matched
  to one sound reference lap around every corner, because its own distance can be off
  by hundreds of metres.
- ``slow_pct``, ``medium_pct``, ``fast_pct``: the same in percent of the field's apex speed,
  so the classes compare. For the public site; no forecast reads them.
- ``braking``: time from brake onset to apex into heavy-braking corners (seconds;
  negative is better).
- ``deg``: race lap-time loss per lap of tyre age, after removing the field's
  per-lap trend (fuel burn, track evolution); seconds per lap, negative is better.

Track composition, from one reference lap: share of lap time at full throttle, in
each corner class, and braking; plus the field's median degradation. Over every
driver's fastest lap: median top speed and the median clipping share (2026 cars run
out of deployable energy on long straights and slow down at full throttle).

All functions take loaded FastF1 sessions, so callers control caching and leakage.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Collection, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.utils.json_io import json_safe

logger = logging.getLogger(__name__)

SLOW_MAX_KPH = 140.0
FAST_MIN_KPH = 210.0
_APEX_WINDOW_M = 75.0
# The speed signal can stick, for 24 s on Japan's 2026 pole lap. A sound lap repeats one
# speed for at most 9 samples or so, about 2 s.
_STUCK_SAMPLES = 12
# Matching a lap to the reference around a corner: speed over 200 m either side, moved by
# up to 300 m. Matches left more than 10 km/h apart are wrong over half the time against
# GPS. Results do not depend on the exact values (MODEL_LEDGER 2026-12-25).
_MATCH_AROUND_M = np.arange(-200.0, 201.0, 5.0)
_MATCH_SHIFTS_M = np.arange(-300.0, 301.0, 5.0)
_MAX_MISFIT_KPH = 10.0
# About 1 reading in 300 is further from the field at a corner: a mistake or a fault, not the car.
_MAX_APEX_GAP_KPH = 25.0
_BRAKE_LOOKBACK_M = 400.0
_HEAVY_BRAKING_DROP_KPH = 60.0
_FULL_THROTTLE = 98.0
# Clipping: at full throttle, no brake, above 200 km/h, slowing faster than 2 km/h per
# second. 2026 Q: Baku 19%, Montreal 18%, Monza 8%, Monaco and Hungaroring 4%.
CLIP_MIN_KPH = 200.0
CLIP_DECEL_KPH_PER_S = 2.0
_MIN_STINT_LAPS = 6


def _corner_class(apex_kph: float) -> str:
    """Return the corner class for a field-median apex speed."""
    if apex_kph < SLOW_MAX_KPH:
        return "slow"
    if apex_kph > FAST_MIN_KPH:
        return "fast"
    return "medium"


def _fastest_laps(session: Any) -> dict[str, Any]:
    """Return each driver's fastest timed lap."""
    laps = session.laps
    out = {}
    for driver in laps["Driver"].dropna().unique():
        lap = laps.pick_drivers(driver).pick_fastest()
        if lap is not None and not pd.isna(lap.get("LapTime")):
            out[str(driver)] = lap
    return out


def is_stuck(speed: pd.Series) -> bool:
    """Return whether a lap's speed signal repeats one value for longer than a car can hold it."""
    return int(speed.groupby(speed.ne(speed.shift()).cumsum()).size().max()) >= _STUCK_SAMPLES


def reference_lap(session: Any) -> tuple[Any, pd.DataFrame]:
    """Return the quickest driver's best lap with a sound speed signal, with its car data.

    OpenF1 sessions can lack car data for one driver, and the speed signal can stick.
    Distance is summed from speed, so a stuck lap misplaces every later corner. The next
    quickest lap stands in; when all of them stick, the quickest is still used.
    """
    stuck = None
    for lap in sorted(_fastest_laps(session).values(), key=lambda lap: lap["LapTime"]):
        try:
            tel = lap.get_car_data()
        except Exception:  # no car data for this driver
            continue
        if len(tel) < 3:
            continue
        if not is_stuck(tel["Speed"]):
            return lap, tel
        stuck = stuck or (lap, tel)
    if stuck is None:
        raise ValueError("no fastest lap has car data")
    return stuck


def mapped_corners(session: Any) -> np.ndarray | None:
    """Return the apex distance of every numbered corner, or None for a circuit without a map."""
    try:
        corners = session.get_circuit_info().corners
        return corners.drop_duplicates("Number")["Distance"].to_numpy(dtype=float)
    except Exception:  # FastF1 has no circuit info for this event
        return None


def corner_distances(session: Any) -> np.ndarray:
    """Return corner apex distances from FastF1 circuit info, or from the speed trace.

    New circuits have no circuit info; then ``speed_dips`` finds them on the reference lap.
    """
    if (corners := mapped_corners(session)) is not None:
        return corners
    _, tel = reference_lap(session)
    tel = tel.add_distance()
    return speed_dips(tel["Distance"].to_numpy(dtype=float), tel["Speed"].to_numpy(dtype=float))


def speed_dips(dist: np.ndarray, speed: np.ndarray) -> np.ndarray:
    """Return where a lap slows by 20 km/h or more within 150 m: its corners.

    A car is faster both before and after a corner. The start line of Madrid 2026 has only the
    second half of that: the lap starts at 248 km/h out of the last corner and speeds up.
    """
    apexes: list[float] = []
    for i in range(len(speed)):
        near = np.abs(dist - dist[i]) <= 150.0
        sides = near & (dist < dist[i]), near & (dist > dist[i])
        if (
            speed[i] == speed[near].min()
            and speed[near].max() - speed[i] >= 20.0
            and all(speed[side].max(initial=0.0) > speed[i] for side in sides)
        ):
            if not apexes or dist[i] - apexes[-1] > 150.0:
                apexes.append(float(dist[i]))
    return np.array(apexes)


def _match_corner(
    reference: tuple[np.ndarray, np.ndarray], dist: np.ndarray, speed: np.ndarray, corner: float
) -> float:
    """Return where a reference corner lies on another lap's own distance, NaN if unclear.

    Slides the lap along the reference lap's speed trace. The mean difference is taken out,
    so a slower car is not a worse match.
    """
    target = np.interp(corner + _MATCH_AROUND_M, *reference)
    tries = np.interp(corner + _MATCH_SHIFTS_M[:, None] + _MATCH_AROUND_M, dist, speed)
    gaps = (tries - tries.mean(axis=1, keepdims=True)) - (target - target.mean())
    misfit = np.abs(gaps).mean(axis=1)
    best = int(misfit.argmin())
    if misfit[best] > _MAX_MISFIT_KPH:
        return float("nan")
    return float(corner + _MATCH_SHIFTS_M[best])


def _lap_corner_metrics(
    lap: Any, corner_distances: np.ndarray, reference: tuple[np.ndarray, np.ndarray]
) -> dict[str, Any] | None:
    """Return top speed, apex speed per corner and braking time per corner for one lap.

    ``corner_distances`` lie on the ``reference`` lap, given as its distance and speed.
    """
    try:
        tel = lap.get_car_data().add_distance()
    except Exception:  # missing telemetry for one lap must not stop the session
        return None
    if tel.empty:
        return None
    dist = tel["Distance"].to_numpy()
    speed = tel["Speed"].to_numpy(dtype=float)
    brake = tel["Brake"].to_numpy(dtype=bool)
    secs = tel["Time"].dt.total_seconds().to_numpy()
    apex, braking = [], []
    for corner in corner_distances:
        d = _match_corner(reference, dist, speed, corner)
        window = np.abs(dist - d) <= _APEX_WINDOW_M
        if not window.any():
            apex.append(np.nan)
            braking.append(np.nan)
            continue
        i_apex = np.flatnonzero(window)[np.argmin(speed[window])]
        apex.append(speed[i_apex])
        approach = np.flatnonzero((dist >= d - _BRAKE_LOOKBACK_M) & (dist <= dist[i_apex]))
        if approach.size and speed[approach].max() - speed[i_apex] >= _HEAVY_BRAKING_DROP_KPH:
            braking_idx = approach[brake[approach]]
            braking.append(secs[i_apex] - secs[braking_idx[0]] if braking_idx.size else np.nan)
        else:
            braking.append(np.nan)
    return {"top_speed": float(np.nanmax(speed)), "apex": apex, "braking": braking}


def team_traits_from_qualifying(session: Any, team_of: dict[str, str]) -> pd.DataFrame:
    """Return per-team top speed, corner-class apex speed and braking, relative to the field.

    ``team_of`` maps driver code to team name. Rows are teams; values are team means of
    driver differences from the field median, per corner then averaged per class.
    """
    corner_d = corner_distances(session)
    _, tel = reference_lap(session)
    tel = tel.add_distance()
    reference = (tel["Distance"].to_numpy(dtype=float), tel["Speed"].to_numpy(dtype=float))
    per_driver = {
        drv: m
        for drv, lap in _fastest_laps(session).items()
        if drv in team_of and (m := _lap_corner_metrics(lap, corner_d, reference)) is not None
    }
    if len(per_driver) < 6:
        return pd.DataFrame()

    drivers = list(per_driver)
    apex = np.array([per_driver[d]["apex"] for d in drivers], dtype=float)
    braking = np.array([per_driver[d]["braking"] for d in drivers], dtype=float)
    top = np.array([per_driver[d]["top_speed"] for d in drivers], dtype=float)
    field_apex = np.nanmedian(apex, axis=0)
    apex[np.abs(apex - field_apex) > _MAX_APEX_GAP_KPH] = np.nan
    classes = np.array([_corner_class(v) for v in field_apex])

    rows = {}
    for i, drv in enumerate(drivers):
        row = {"top_speed": top[i] - np.nanmedian(top)}
        for cls in ("slow", "medium", "fast"):
            cols = classes == cls
            gap = apex[i, cols] - field_apex[cols]
            row[cls] = float(np.nanmean(gap)) if cols.any() else np.nan
            row[f"{cls}_pct"] = (
                float(np.nanmean(gap / field_apex[cols]) * 100) if cols.any() else np.nan
            )
        row["braking"] = float(np.nanmean(braking[i] - np.nanmedian(braking, axis=0)))
        rows[drv] = row
    frame = pd.DataFrame(rows).T
    frame["team"] = [team_of[d] for d in frame.index]
    return frame.groupby("team").mean()


def team_deg_from_race(session: Any, team_of: dict[str, str]) -> pd.Series:
    """Return per-team tyre degradation (s/lap per lap of tyre age) relative to the field."""
    laps = session.laps
    green = laps[
        (laps["TrackStatus"] == "1")
        & laps["LapTime"].notna()
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
    ].copy()
    if green.empty:
        return pd.Series(dtype=float)
    green["t"] = green["LapTime"].dt.total_seconds()
    # Remove what every car shares lap by lap: fuel burn and track evolution.
    green["t"] -= green.groupby("LapNumber")["t"].transform("median")
    slopes: dict[str, list[float]] = {}
    for (drv, _stint), stint in green.groupby(["Driver", "Stint"]):
        stint = stint[stint["TyreLife"] >= 2]
        if len(stint) < _MIN_STINT_LAPS or drv not in team_of:
            continue
        x = stint["TyreLife"].to_numpy(dtype=float)
        y = stint["t"].to_numpy(dtype=float)
        keep = np.abs(y - np.median(y)) < 3.0  # drop traffic and mistakes
        if keep.sum() >= _MIN_STINT_LAPS:
            slopes.setdefault(team_of[str(drv)], []).append(
                float(np.polyfit(x[keep], y[keep], 1)[0])
            )
    team = pd.Series({t: float(np.median(v)) for t, v in slopes.items()})
    return team - team.median()


def team_quali_gaps(session: Any, team_of: dict[str, str]) -> dict[str, float]:
    """Return each team's best qualifying lap minus the fastest team's, in seconds."""
    laps = session.laps.dropna(subset=["LapTime", "Driver"])
    best: dict[str, float] = {}
    for drv, lap_time in zip(laps["Driver"], laps["LapTime"].dt.total_seconds(), strict=False):
        team = team_of.get(str(drv))
        if team is not None:
            best[team] = min(best.get(team, float("inf")), float(lap_time))
    if not best:
        return {}
    fastest = min(best.values())
    return {team: round(value - fastest, 4) for team, value in best.items()}


def track_profile(session: Any) -> dict[str, float]:
    """Return a track's lap composition from the session's reference lap."""
    laps = _fastest_laps(session)
    _, tel = reference_lap(session)
    dt = tel["Time"].dt.total_seconds().diff().fillna(0.0).to_numpy()
    speed = tel["Speed"].to_numpy(dtype=float)
    full = tel["Throttle"].to_numpy(dtype=float) >= _FULL_THROTTLE
    brake = tel["Brake"].to_numpy(dtype=bool)
    total = dt.sum()
    return {
        "full_throttle": float(dt[full].sum() / total),
        "slow": float(dt[~full & (speed < SLOW_MAX_KPH)].sum() / total),
        "medium": float(
            dt[~full & (speed >= SLOW_MAX_KPH) & (speed <= FAST_MIN_KPH)].sum() / total
        ),
        "fast": float(dt[~full & (speed > FAST_MIN_KPH)].sum() / total),
        "braking": float(dt[brake].sum() / total),
        "lap_time_s": float(min(lap["LapTime"] for lap in laps.values()).total_seconds()),
        **energy_profile(session),
    }


def clipping_share(tel: pd.DataFrame) -> float:
    """Return the share of full-throttle time above 200 km/h with the car slowing down."""
    t = tel["Time"].dt.total_seconds().to_numpy()
    v = tel["Speed"].to_numpy(dtype=float)
    dt = np.diff(t, prepend=t[0])
    dv = np.diff(v, prepend=v[0])
    rate = np.divide(dv, dt, out=np.zeros_like(dv), where=dt > 0)  # km/h per second
    on = (
        (tel["Throttle"].to_numpy(dtype=float) >= _FULL_THROTTLE)
        & ~tel["Brake"].to_numpy(dtype=bool)
        & (v >= CLIP_MIN_KPH)
    )
    total = dt[on].sum()
    if total <= 0:
        return 0.0
    return float(dt[on & (rate < -CLIP_DECEL_KPH_PER_S)].sum() / total)


def energy_profile(session: Any) -> dict[str, float]:
    """Return the median top speed and clipping share over each driver's fastest lap."""
    tops, clips = [], []
    for lap in _fastest_laps(session).values():
        try:
            tel = lap.get_car_data()
        except Exception:  # no car data for this driver
            continue
        if len(tel) < 3:
            continue
        tops.append(float(tel["Speed"].max()))
        clips.append(clipping_share(tel))
    if not tops:
        return {}
    return {"top_speed_kph": float(np.median(tops)), "clipping": float(np.median(clips))}


def race_compound_deg(session: Any) -> dict[str, float]:
    """Return the field's median raw stint slope per compound (s/lap per lap of tyre age).

    Raw: fuel burn is included, which is what a real stint shows on the timing screen.
    """
    laps = session.laps
    green = laps[
        (laps["TrackStatus"] == "1")
        & laps["LapTime"].notna()
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
    ].copy()
    green["t"] = green["LapTime"].dt.total_seconds()
    slopes: dict[str, list[float]] = {}
    for _, stint in green.groupby(["Driver", "Stint"]):
        stint = stint[stint["TyreLife"] >= 2]
        if len(stint) < _MIN_STINT_LAPS:
            continue
        y = stint["t"].to_numpy(dtype=float)
        x = stint["TyreLife"].to_numpy(dtype=float)
        keep = np.abs(y - np.median(y)) < 3.0
        compound = stint["Compound"].iloc[0]
        if keep.sum() >= _MIN_STINT_LAPS and isinstance(compound, str) and compound:
            compound = compound.upper()
            slopes.setdefault(compound, []).append(float(np.polyfit(x[keep], y[keep], 1)[0]))
    return {c: round(float(np.median(v)), 4) for c, v in slopes.items()}


def race_deg_severity(session: Any) -> float:
    """Return the field's median tyre degradation for a race (s/lap per lap)."""
    laps = session.laps
    green = laps[
        (laps["TrackStatus"] == "1")
        & laps["LapTime"].notna()
        & laps["PitInTime"].isna()
        & laps["PitOutTime"].isna()
    ].copy()
    green["t"] = green["LapTime"].dt.total_seconds()
    green["t"] -= green.groupby("LapNumber")["t"].transform("median")
    slopes = []
    for _, stint in green.groupby(["Driver", "Stint"]):
        stint = stint[stint["TyreLife"] >= 2]
        if len(stint) >= _MIN_STINT_LAPS:
            raw = stint["LapTime"].dt.total_seconds().to_numpy()
            slopes.append(float(np.polyfit(stint["TyreLife"].to_numpy(dtype=float), raw, 1)[0]))
    return float(np.median(slopes)) if slopes else float("nan")


# ---- Season artifact: store first, committed file fallback ----

ARTIFACT_TYPE = "car_track_traits"
_WEEKEND_SESSIONS = ("Q", "SQ", "FP3", "FP2", "FP1")
# Data root of the store that holds the traits. The replay points it at its own root,
# where it builds the traits walk-forward; unset, the live store under ``data`` is used.
CAR_TRACK_TRAITS_ROOT_ENV = "CAR_TRACK_TRAITS_DATA_ROOT"
# Cached fits built from this artifact, cleared whenever it is saved.
_DERIVED_CACHES = (
    ("src.models.track_traits", "track_trait_adjustments"),
    ("src.models.practice_pace", "practice_adjustments"),
    ("src.models.tyre_deg", "tyre_deg_slopes"),
)


def artifact_key(year: int) -> str:
    """Return the store key for one season's traits and track profiles."""
    return f"{int(year)}::{ARTIFACT_TYPE}"


def committed_path(year: int) -> Path:
    """Return the committed file that seeds the store and backs file mode."""
    root = Path(__file__).resolve().parents[2]
    return root / "data" / "processed" / "car_track_traits" / f"{year}_car_track_traits.json"


def load_car_track_traits(year: int, store: Any = None) -> dict[str, Any]:
    """Return ``{"races": {race: {...}}, "profiles": {race: profile}, "fp_gaps": {race: {FPn: gaps}}}``."""
    import json

    try:
        payload = (store or _default_store()).load_artifact(ARTIFACT_TYPE, artifact_key(year))
    except Exception:  # store outage must not stop a forecast
        payload = None
    if os.environ.get(CAR_TRACK_TRAITS_ROOT_ENV):
        # The replay's own traits only: the committed file holds races still to come.
        payload = payload if isinstance(payload, dict) else {}
    elif not isinstance(payload, dict) or not isinstance(payload.get("races"), dict):
        try:
            with open(committed_path(year)) as f:
                payload = json.load(f)
        except (OSError, ValueError):
            payload = {}
    return {
        "races": dict(payload.get("races") or {}),
        "profiles": dict(payload.get("profiles") or {}),
        "fp_gaps": dict(payload.get("fp_gaps") or {}),
    }


def _default_store() -> Any:
    """Return the store the traits live in: the replay's root when set, else ``data``."""
    from src.persistence.artifact_store import ArtifactStore

    return ArtifactStore(data_root=os.environ.get(CAR_TRACK_TRAITS_ROOT_ENV) or "data")


def _clear_derived_caches() -> None:
    """Drop cached fits built from the traits, so the next forecast reads the saved ones."""
    for module_name, function_name in _DERIVED_CACHES:
        module = sys.modules.get(module_name)
        if module is not None:  # a module not imported yet has nothing cached
            getattr(module, function_name).cache_clear()


def _team_of(session: Any) -> dict[str, str]:
    """Map driver code to characteristics team name for one session."""
    from src.utils.team_mapping import map_team_to_characteristics

    laps = session.laps.dropna(subset=["Driver", "Team"])
    return {
        str(d): (map_team_to_characteristics(str(t)) or str(t))
        for d, t in zip(laps["Driver"], laps["Team"], strict=False)
    }


def measure_completed_race(year: int, race_name: str) -> dict[str, Any] | None:
    """Return one completed race's team traits and track profile, or None if not loadable.

    Raises ``OpenF1TransportError`` when OpenF1 gave no usable answer; the caller decides.
    """
    from src.data.openf1 import OpenF1TransportError
    from src.data.openf1_session import get_session

    try:
        quali = get_session(year, race_name, "Q", telemetry=True)
        race = get_session(year, race_name, "R")
        traits = team_traits_from_qualifying(quali, _team_of(quali))
        if traits.empty:
            return None
        traits["deg"] = team_deg_from_race(race, _team_of(race))
        profile = {**track_profile(quali), "deg_severity": race_deg_severity(race)}
        quali_gaps = team_quali_gaps(quali, _team_of(quali))
        compound_deg = race_compound_deg(race)
    except OpenF1TransportError:
        raise
    except Exception as exc:  # laps not published yet or a malformed session
        import logging

        logging.getLogger(__name__).info("Skipping traits for %s: %s", race_name, exc)
        return None
    return {
        "traits": traits.round(4).to_dict(orient="index"),
        "profile": profile,
        "quali_gaps": quali_gaps,
        "compound_deg": compound_deg,
    }


def median_deg_severity(races: Iterable[Mapping[str, Any]]) -> float:
    """Return the median race degradation severity of ``races``, 0.0 when none was measured."""
    severities = [r["profile"].get("deg_severity") for r in races]
    severities = [s for s in severities if s is not None and s == s]
    return float(np.median(severities)) if severities else 0.0


def measure_weekend_profile(
    year: int,
    race_name: str,
    newer_than: str | None = None,
    sessions: Collection[str] | None = None,
) -> dict[str, Any] | None:
    """Return the track profile from this weekend's latest dry completed session, or None.

    Geometry, not a result, so any completed session of the weekend may be used; a wet
    one is skipped. The search stops at ``newer_than``, the session the stored profile
    came from, so an unchanged weekend loads no car data. ``sessions`` limits the search
    to sessions already run (the replay's checkpoint); None tries all. The profile
    records its session; degradation severity is left to the caller.

    With ``sessions`` given, an OpenF1 transport failure raises: falling back to an older
    session there would hand the replay a profile live would not have used.
    """
    from src.data.openf1 import OpenF1TransportError
    from src.data.openf1_session import get_session
    from src.systems.testing_updater_metrics import _session_is_predominantly_wet

    for code in _WEEKEND_SESSIONS:
        if sessions is not None and code not in sessions:
            continue
        if code == newer_than:
            return None
        try:
            # Laps and weather first: car data is the slow part and a wet session needs none.
            session = get_session(year, race_name, code, weather=True)
            if session.laps.empty or _session_is_predominantly_wet(session):
                continue
            session = get_session(year, race_name, code, telemetry=True)
            return {**track_profile(session), "session": code}
        except OpenF1TransportError:
            if sessions is not None:
                raise
            continue
        except Exception:  # session missing on this weekend format or not run yet
            continue
    return None


_PRACTICE_SESSIONS = ("FP1", "FP2", "FP3")


def measure_practice_gaps(
    year: int, race_name: str, have: set[str], sessions: Collection[str] | None = None
) -> dict[str, dict[str, float]]:
    """Return team best-lap gaps for each completed FP session not in ``have``.

    ``sessions`` limits it to sessions already run (the replay's checkpoint); None tries all.
    With ``sessions`` given, an OpenF1 transport failure raises instead of dropping the session.
    """
    from src.data.openf1 import OpenF1TransportError
    from src.data.openf1_session import get_session

    out: dict[str, dict[str, float]] = {}
    for code in _PRACTICE_SESSIONS:
        if code in have or (sessions is not None and code not in sessions):
            continue
        try:
            session = get_session(year, race_name, code)
            gaps = team_quali_gaps(session, _team_of(session))
        except OpenF1TransportError:
            if sessions is not None:
                raise
            continue
        except Exception:  # session not run yet or not on this weekend format
            continue
        if gaps:
            out[code] = gaps
    return out


def refresh_car_track_traits(
    year: int,
    completed_races: list[str],
    upcoming_race: str | None = None,
    store: Any = None,
    sessions_done: Collection[str] | None = None,
) -> dict[str, list[str]]:
    """Measure completed races and the upcoming track the artifact lacks; save if changed.

    ``sessions_done`` names the upcoming weekend's sessions already run. Live leaves it
    None: a session not run yet fails to load. The replay passes its checkpoint's
    sessions, because every session of a finished season loads; there an OpenF1 transport
    failure raises, where live retries on the next run.
    """
    from datetime import UTC, datetime

    from src.data.openf1 import OpenF1TransportError

    store = store or _default_store()
    payload = load_car_track_traits(year, store=store)
    added: dict[str, list[str]] = {"races": [], "profiles": [], "fp_gaps": []}
    for race_name in [*completed_races, *([upcoming_race] if upcoming_race else [])]:
        have = set(payload["fp_gaps"].get(race_name, {}))
        if have >= set(_PRACTICE_SESSIONS):
            continue
        sessions = sessions_done if race_name == upcoming_race else None
        new = measure_practice_gaps(year, race_name, have, sessions=sessions)
        if new:
            payload["fp_gaps"].setdefault(race_name, {}).update(new)
            added["fp_gaps"].append(race_name)
    missing: list[str] = []
    for race_name in completed_races:
        if race_name not in payload["races"]:
            try:
                measured = measure_completed_race(year, race_name)
            except OpenF1TransportError:
                if sessions_done is not None:
                    raise
                measured = None
            if measured:
                payload["races"][race_name] = measured
                added["races"].append(race_name)
            else:
                missing.append(race_name)
    if missing:
        logger.warning(
            "Car traits not measured for completed race(s) %s; retrying next run", missing
        )
    if upcoming_race and upcoming_race not in payload["races"]:
        stored = payload["profiles"].get(upcoming_race) or {}
        profile = measure_weekend_profile(
            year, upcoming_race, newer_than=stored.get("session"), sessions=sessions_done
        )
        if profile:
            profile["deg_severity"] = median_deg_severity(payload["races"].values())
            payload["profiles"][upcoming_race] = profile
            added["profiles"].append(upcoming_race)
    if added["races"] or added["profiles"] or added["fp_gaps"]:
        # A trait that cannot be measured (no fast corner at this track, no long stint
        # for a team) is an expected absence: store it as null and log it at INFO, so
        # the store's NaN warning stays reserved for real faults.
        clean, unmeasured = json_safe(payload)
        if unmeasured:
            logger.info("%d car trait value(s) not measurable, stored as null", unmeasured)
        store.save_artifact(
            ARTIFACT_TYPE,
            artifact_key(year),
            {"year": int(year), "last_updated": datetime.now(UTC).isoformat(), **clean},
        )
        _clear_derived_caches()
    return added
