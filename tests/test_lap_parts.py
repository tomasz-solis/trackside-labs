"""Seconds lost per part of a qualifying lap, on made-up laps where the loss is known."""

from __future__ import annotations

import fastf1
import numpy as np
import pandas as pd
import pytest

from src.analysis import lap_parts

_LENGTH_M = 4000.0
_CORNERS = np.array([1000.0, 2000.0, 3000.0])
_APEX = np.array([90.0, 170.0, 230.0])  # slow, medium, fast
_STEP_S = 0.25


def _speed_at(place: float, slower: np.ndarray, straight: float) -> float:
    speed = 300.0 - straight + 5 * np.sin(place / 90.0)
    for corner, apex in zip(_CORNERS, _APEX - slower, strict=True):
        dip = np.exp(-(((place - corner) / 120.0) ** 2))
        speed = speed * (1 - dip) + apex * dip
    return speed


def _drive(slower=(0, 0, 0), straight=0.0, late_m=0.0):
    """Return a lap's time and its car data. ``late_m`` shifts the data against the start line."""
    slower = np.array(slower, dtype=float)
    fine = np.arange(0.0, _LENGTH_M, 0.5)
    pace = np.array([_speed_at(place, slower, straight) for place in fine]) / 3.6
    seconds = round(float((0.5 / pace).sum()), 3)
    place, speeds = late_m, []
    while place < _LENGTH_M + late_m:
        speeds.append(_speed_at(place, slower, straight))
        place += speeds[-1] / 3.6 * _STEP_S
    time = pd.to_timedelta(np.arange(len(speeds)) * _STEP_S, unit="s")
    speeds = np.array(speeds)
    car = {"Time": time, "Speed": speeds, "Brake": speeds < 150, "Throttle": 100.0 * (speeds > 290)}
    return seconds, fastf1.core.Telemetry(car)


class _Lap(pd.Series):
    def get_car_data(self):
        return self["Car"]


class _Laps(pd.DataFrame):
    @property
    def _constructor(self):
        return _Laps

    @property
    def _constructor_sliced(self):
        return _Lap


@pytest.fixture
def driven(monkeypatch):
    """Return a session of one lap per driver, given as ``driver=(seconds, car data)``."""

    def session_of(**laps_of):
        laps = _Laps({"Driver": list(laps_of)})
        laps["LapTime"] = pd.to_timedelta([seconds for seconds, _ in laps_of.values()], unit="s")
        laps["Car"] = [car for _, car in laps_of.values()]
        laps["Compound"] = "SOFT"
        best = laps.iloc[int(laps["LapTime"].argmin())]
        monkeypatch.setattr(lap_parts, "corner_distances", lambda _: _CORNERS)
        monkeypatch.setattr(lap_parts, "mapped_corners", lambda _: _CORNERS)
        monkeypatch.setattr(lap_parts, "reference_lap", lambda _: (best, best.get_car_data()))
        rows = {driver: laps.iloc[place] for place, driver in enumerate(laps_of)}
        monkeypatch.setattr(lap_parts, "_fastest_laps", lambda _: rows)
        return type("Session", (), {"laps": laps})()

    return session_of


@pytest.fixture
def split(driven):
    """Split the best laps of one part of qualifying, given as ``driver=(seconds, car data)``."""

    def measure(**laps_of):
        session = driven(**laps_of)
        laps = session.laps
        results = pd.DataFrame({"Abbreviation": list(laps_of), "Q1": laps["LapTime"]})
        results["Q2"] = results["Q3"] = pd.NaT
        return lap_parts.qualifying_parts(session, results)["Q1"]

    return measure


def _parts(row):
    return [row[name] for name in ("slow", "medium", "fast", "straights")]


@pytest.mark.parametrize(
    ("change", "place"),
    [
        ({"slower": (6, 0, 0)}, 0),
        ({"slower": (0, 10, 0)}, 1),
        ({"slower": (0, 0, 14)}, 2),
        ({"straight": 5.0}, 3),
    ],
)
def test_time_is_lost_where_the_car_was_slower_and_the_parts_add_up(split, change, place):
    rows = split(A=_drive(), B=_drive(**change), C=_drive())

    lost = _parts(rows["B"])
    assert _parts(rows["A"]) == [0, 0, 0, 0]
    assert sum(lost) == pytest.approx(rows["B"]["gap"], abs=0.003)
    assert int(np.argmax(lost)) == place
    assert lost[place] >= 0.6 * rows["B"]["gap"] > 0.05


def test_car_data_off_the_start_line_moves_no_time(split):
    rows = split(A=_drive(), B=_drive(late_m=90.0), C=_drive(late_m=-90.0))

    for driver in "BC":
        assert rows[driver]["gap"] == 0
        assert np.abs(_parts(rows[driver])).max() < 0.05


@pytest.mark.parametrize(("past_corner_m", "names"), [(125, 7), (90, 1)])
def test_a_corner_that_reaches_past_the_data_is_left_out(split, past_corner_m, names):
    seconds, car = _drive(slower=(3, 3, 3))
    cut = car[car.add_distance()["Distance"].to_numpy() <= _CORNERS[-1] + past_corner_m]
    rows = split(A=_drive(), B=(seconds, cut), C=_drive())

    # The only fast corner is cut short, so this lap has no split, only its official gap.
    assert len(rows["B"]) == names


def test_a_corner_nobody_has_a_clear_reading_for_counts_as_straight(split, monkeypatch):
    measure = lap_parts._corner_times

    def _without_the_fast_corner(*args):
        spent, apex = measure(*args)
        return np.where(np.arange(len(spent)) == 2, np.nan, spent), apex

    monkeypatch.setattr(lap_parts, "_corner_times", _without_the_fast_corner)
    lost = split(A=_drive(), B=_drive(slower=(0, 0, 14)))["B"]

    assert set(lost) == {"gap", "slow", "medium", "straights", "braking", "full_throttle"}
    assert np.isfinite(list(lost.values())).all()
    assert lost["straights"] == pytest.approx(lost["gap"], abs=0.05)


def test_a_lap_without_a_clear_trace_keeps_only_its_official_gap(split):
    seconds, car = _drive(slower=(3, 3, 3))
    car["Speed"] = np.random.default_rng(0).uniform(80, 320, len(car))
    rows = split(A=_drive(), B=(seconds, car), C=_drive())

    assert set(rows["B"]) == {"gap"} and rows["B"]["gap"] > 0
    assert _parts(rows["C"]) == [0, 0, 0, 0]


def test_the_pedals_are_shares_of_the_own_lap_and_need_a_moving_signal(split):
    seconds, car = _drive()
    lifting = car.copy()
    lifting["Throttle"] = np.where(np.arange(len(car)) < len(car) / 4, 100.0, 60.0)
    lifting["Brake"] = np.arange(len(car)) >= len(car) * 0.9
    stuck = car.copy()
    stuck.loc[5:18, "Speed"] = stuck["Speed"].iloc[5]
    rows = split(A=(seconds, car), B=(seconds, lifting), C=(seconds, stuck), D=(seconds, car))

    assert rows["B"]["full_throttle"] == pytest.approx(25, abs=2)
    assert rows["B"]["braking"] == pytest.approx(10, abs=2)
    assert rows["A"]["full_throttle"] == rows["D"]["full_throttle"] > 25
    assert rows["A"]["braking"] == rows["D"]["braking"] > 5
    assert not {"braking", "full_throttle"} & set(rows["C"])


@pytest.mark.parametrize(("lost", "kept"), [(1, True), (12, False)])
def test_a_lost_signal_is_not_a_driver_on_both_pedals(split, driven, lost, kept):
    seconds, car = _drive()
    holes = car.copy()
    rolling = np.flatnonzero((car["Throttle"] == 0) & ~car["Brake"])[:lost]
    holes.loc[rolling, "Throttle"] = 104.0
    holes.loc[rolling, "Brake"] = True
    rows = split(A=(seconds, car), B=(seconds, holes))

    assert ("braking" in rows["B"]) == kept
    if kept:
        for pedal in ("braking", "full_throttle"):
            assert rows["B"][pedal] == pytest.approx(rows["A"][pedal], abs=0.3)
    whole, part = (
        lap_parts.lap_shape(driven(A=(seconds, car), B=(seconds, data))) for data in (car, holes)
    )
    assert part["braking"] == pytest.approx(whole["braking"], abs=0.2)


def test_a_brake_signal_that_sticks_leaves_the_lap_without_pedals(split):
    seconds, car = _drive()
    pushing = np.flatnonzero(car["Throttle"] >= 20)
    overlap, stuck = car.copy(), car.copy()
    overlap.loc[pushing[: len(car) // 20], "Brake"] = True
    stuck.loc[pushing[: len(car) // 6], "Brake"] = True
    rows = split(A=(seconds, car), B=(seconds, overlap), C=(seconds, stuck))

    assert "braking" in rows["B"]
    assert not {"braking", "full_throttle"} & set(rows["C"])
    assert rows["C"]["straights"] == rows["A"]["straights"]


def test_the_shape_of_a_lap_belongs_to_the_track_not_the_car(driven):
    fast = lap_parts.lap_shape(driven(A=_drive(), B=_drive(), C=_drive()))
    slow = lap_parts.lap_shape(driven(A=_drive((4, 4, 4), 8), B=_drive((4, 4, 4), 8)))

    assert fast["corners"] == {"slow": 1, "medium": 1, "fast": 1}
    assert _parts(fast) == pytest.approx(_parts(slow), abs=0.6)
    assert sum(_parts(fast)) == pytest.approx(100, abs=0.2)
    # The slower the corner, the longer the same metres take.
    assert fast["slow"] > fast["medium"] > fast["fast"]
    assert 0 < fast["braking"] < fast["slow"] and 0 < fast["full_throttle"] < 100
    assert 300 <= fast["top_speed"] <= 305


def test_a_track_with_a_missing_corner_has_no_shape(driven, monkeypatch):
    session = driven(A=_drive(), B=_drive())
    measure = lap_parts._corner_times
    monkeypatch.setattr(
        lap_parts, "_corner_times", lambda *args: (measure(*args)[0] * [1, 1, np.nan], _APEX)
    )
    assert lap_parts.lap_shape(session) is None

    monkeypatch.setattr(lap_parts, "_corner_times", measure)
    assert lap_parts.lap_shape(session) is not None
    monkeypatch.setattr(lap_parts, "mapped_corners", lambda _: None)
    assert lap_parts.lap_shape(session) is None


def test_a_wet_session_does_not_show_the_shape_of_the_track(driven):
    session = driven(A=_drive(), B=_drive(), C=_drive())
    rows = lap_parts._fastest_laps(session)
    rows["A"]["Compound"] = "INTERMEDIATE"
    assert lap_parts.lap_shape(session) is not None
    rows["B"]["Compound"] = "WET"
    assert lap_parts.lap_shape(session) is None
