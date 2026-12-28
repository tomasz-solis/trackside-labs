"""Where a qualifying lap was won or lost, and what the track's lap is made of.

Both count slow, medium and fast corners and straights, so they can stand side by side.

A corner is the road from 100 m before its slowest point to 100 m after it; the rest is straight.
Corners are found on each lap by matching its speed trace to the reference lap, as the car traits
do, because distance summed from speed drifts. The start line never matters: whatever the corners
do not take of the official lap time is time on the straights, so the parts always add up.

Between any two drivers these seconds repeat from one half of 2026 to the other at 0.93 or more.
The lowest speed in a corner does not repeat between teammates, so it is not used for drivers.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.analysis.race_account import _COMPOUNDS, real_times
from src.extractors.car_track_traits import (
    _FULL_THROTTLE,
    _MAX_APEX_GAP_KPH,
    _corner_class,
    _fastest_laps,
    _lap_corner_metrics,
    _match_corner,
    corner_distances,
    is_stuck,
    mapped_corners,
    reference_lap,
)

KINDS = ("slow", "medium", "fast")
_HALF_M = 100.0
# Spain 2026: up to 50 m of corner 1 lay outside the data and 0.7 s of it counted as straight.
_MAX_OUTSIDE_M = 5.0
# With more of one kind of corner missing, the lap has no split.
_MAX_MISSING = 1 / 3
# Official times and lap times carry the same milliseconds.
_SAME_TIME_S = 0.0015
# Without data the feed sends a throttle of 104 with the brake on: up to 3.4% of a sound 2026 lap.
_FULL_PEDAL = 100
# A lap that lost more has no pedals. At this limit they can be 0.9 points off, not more.
_MAX_LOST = 0.01
# Drivers overlap the brake with a fifth of throttle for up to 6% of a lap. A stuck brake signal gave
# 17% (Hülkenberg, Austria 2026), the one such lap in 21 sessions.
_ON_THROTTLE = 20
_MAX_BOTH = 0.10


def _zones(corners: np.ndarray, length: float) -> tuple[np.ndarray, np.ndarray]:
    """Return where each corner starts and ends on the reference lap; neighbours meet halfway."""
    halfway = (corners[1:] + corners[:-1]) / 2
    start = np.r_[max(corners[0] - _HALF_M, 0.0), np.maximum(corners[1:] - _HALF_M, halfway)]
    end = np.r_[np.minimum(corners[:-1] + _HALF_M, halfway), min(corners[-1] + _HALF_M, length)]
    return start, end


def _corner_times(
    lap: Any, corners: np.ndarray, reference: tuple[np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return one lap's seconds in each corner and its lowest speed there, NaN where unclear."""
    metrics = _lap_corner_metrics(lap, corners, reference)
    if metrics is None:
        return None
    car = lap.get_car_data().add_distance()
    dist = car["Distance"].to_numpy(dtype=float)
    speed = car["Speed"].to_numpy(dtype=float)
    seconds = car["Time"].dt.total_seconds().to_numpy()
    shift = np.array([_match_corner(reference, dist, speed, at) for at in corners]) - corners
    start, end = (edge + shift for edge in _zones(corners, float(reference[0][-1])))
    spent = np.interp(end, dist, seconds) - np.interp(start, dist, seconds)
    # A lap cut short at either end has no time for a corner that reaches past it.
    spent[(start < dist[0] - _MAX_OUTSIDE_M) | (end > dist[-1] + _MAX_OUTSIDE_M)] = np.nan
    return spent, np.array(metrics["apex"], dtype=float)


def _reference(session: Any) -> tuple[np.ndarray, np.ndarray]:
    """Return the distance and speed of the lap every other lap is matched to."""
    _, car = reference_lap(session)
    car = car.add_distance()
    return car["Distance"].to_numpy(dtype=float), car["Speed"].to_numpy(dtype=float)


def _pedals(car: pd.DataFrame) -> tuple[float, float] | None:
    """Return the percent of a lap spent braking and at full throttle, or None without a signal."""
    step = car["Time"].dt.total_seconds().diff().fillna(0.0).to_numpy()
    brake = car["Brake"].to_numpy(dtype=bool)
    throttle = car["Throttle"].to_numpy(dtype=float)
    known = throttle <= _FULL_PEDAL
    seconds = step[known].sum()
    if is_stuck(car["Speed"]) or seconds < (1 - _MAX_LOST) * step.sum():
        return None
    if step[known & brake & (throttle >= _ON_THROTTLE)].sum() > _MAX_BOTH * seconds:
        return None
    full = known & (throttle >= _FULL_THROTTLE)
    return 100 * step[known & brake].sum() / seconds, 100 * step[full].sum() / seconds


def lap_shape(session: Any) -> dict[str, Any] | None:
    """Return what a dry qualifying lap of this track is made of, or None when that is not known.

    ``slow``, ``medium``, ``fast`` and ``straights`` are percent of the lap time and add up to 100,
    by the same corners as :func:`qualifying_parts`. ``braking`` and ``full_throttle`` are percent
    of the same lap, so they overlap with those. ``corners`` counts each kind, ``top_speed`` is in
    km/h. All are the middle of every driver's fastest lap, so they belong to the track, not a car;
    the pedals leave out laps whose signal was lost.

    Without a corner map only corners that slow a car are found, and a corner no car could be read
    in would count as straight. In the rain cars brake earlier and lift more (Sao Paulo 2026: 24%
    at full throttle). None of these is the shape of the track.
    """
    corners = mapped_corners(session)
    laps = list(_fastest_laps(session).values())
    wet = sum(lap["Compound"] in _COMPOUNDS[3:] for lap in laps)
    if corners is None or 2 * wet > len(laps):
        return None
    corners = np.sort(corners)
    reference = _reference(session)
    measured = [each for lap in laps if (each := _corner_times(lap, corners, reference))]
    if not measured:
        return None
    spent, lowest = (np.array(rows) for rows in zip(*measured, strict=True))
    if np.isnan(spent).all(axis=0).any() or np.isnan(lowest).all(axis=0).any():
        return None
    spent, lowest = np.nanmedian(spent, axis=0), np.nanmedian(lowest, axis=0)
    kinds = np.array([_corner_class(speed) for speed in lowest])
    seconds = float(np.median([lap["LapTime"].total_seconds() for lap in laps]))
    shares = {kind: 100 * float(spent[kinds == kind].sum()) / seconds for kind in KINDS}

    cars = [lap.get_car_data() for lap in laps]
    pedals = [found for car in cars if (found := _pedals(car))]
    if not pedals:
        return None
    braking, full_throttle = np.median(np.array(pedals), axis=0)
    top_speed = np.median([car["Speed"].max() for car in cars])
    return {
        **{kind: round(share, 1) for kind, share in shares.items()},
        "straights": round(100 - sum(shares.values()), 1),
        "braking": round(float(braking), 1),
        "full_throttle": round(float(full_throttle), 1),
        "top_speed": round(float(top_speed)),
        "corners": {kind: int((kinds == kind).sum()) for kind in KINDS},
    }


def _official_laps(session: Any, times: pd.DataFrame) -> dict[tuple[str, str], Any]:
    """Return the lap behind each official time, by part of qualifying and driver."""
    laps = session.laps
    seconds = laps["LapTime"].dt.total_seconds()
    found = {}
    for driver, row in times.iterrows():
        own = laps["Driver"] == driver
        for part, official in row.dropna().items():
            same = laps[own & ((seconds - official.total_seconds()).abs() < _SAME_TIME_S)]
            if len(same):
                found[str(part), str(driver)] = same.iloc[0]
    return found


def qualifying_parts(session: Any, results: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Return each driver's best lap of Q1, Q2 and Q3 in seconds behind the best of that part.

    ``gap`` is the official gap. ``slow``, ``medium``, ``fast`` and ``straights`` are seconds
    behind the quickest driver whose lap could be split, so between two drivers they add up to the
    difference of their gaps. A lap without a clear speed trace has only ``gap``, and a circuit
    without a kind of corner leaves that kind out. A corner no car has a clear reading for is left
    in the straights, for everyone alike.

    ``braking`` and ``full_throttle`` are percent of the lap, not seconds. The gap between two
    drivers repeats from one half of 2026 to the other at 0.71 and 0.85, between teammates at 0.57
    and 0.70. For a team only full throttle says something: two cars of one team differ in braking
    as much as cars of two teams.

    Args:
        session: Qualifying with laps and car data.
        results: Official results with ``Abbreviation``, ``Q1``, ``Q2`` and ``Q3``.
    """
    times = real_times(results)
    parts = {
        str(part): {
            str(driver): {"gap": round((official - best.min()).total_seconds(), 3)}
            for driver, official in best.dropna().items()
        }
        for part, best in times.items()
    }
    laps_of = _official_laps(session, times)
    corners = np.sort(corner_distances(session))
    reference = _reference(session)
    measured = {
        key: spent
        for key, lap in laps_of.items()
        if (spent := _corner_times(lap, corners, reference)) is not None
    }
    if not measured or not len(corners):
        return parts

    lowest = np.array([apex for _, apex in measured.values()])
    field = np.nanmedian(lowest, axis=0)
    kinds = np.array([_corner_class(speed) for speed in field])
    for part, best in times.items():
        laps = {
            driver: np.where(np.abs(apex - field) > _MAX_APEX_GAP_KPH, np.nan, seconds)
            for (of, driver), (seconds, apex) in measured.items()
            if of == part
        }
        if not laps:
            continue
        usual = np.nanmedian(np.array(list(laps.values())), axis=0)
        read = np.isfinite(usual) & np.isfinite(field)
        here = [kind for kind in KINDS if (read & (kinds == kind)).any()]
        if not here:
            continue
        split = {}
        for driver, seconds in laps.items():
            missing = np.isnan(seconds)
            if any(missing[read & (kinds == kind)].mean() > _MAX_MISSING for kind in here):
                continue
            row = {}
            for kind in here:
                of_kind = read & (kinds == kind)
                # A corner without a clear reading counts as this driver's others of its kind.
                gap = float(np.mean((seconds - usual)[of_kind & ~missing]))
                row[kind] = float(usual[of_kind].sum()) + gap * int(of_kind.sum())
            row["straights"] = best[driver].total_seconds() - sum(row.values())
            split[driver] = row
        if not split:
            continue
        zero = split[min(split, key=lambda driver: best[driver])]
        for driver, row in split.items():
            parts[str(part)][driver] |= {
                name: round(value - zero[name], 3) for name, value in row.items()
            }
            if pedals := _pedals(laps_of[str(part), driver].get_car_data()):
                parts[str(part)][driver] |= {
                    "braking": round(pedals[0], 1),
                    "full_throttle": round(pedals[1], 1),
                }
    return parts
