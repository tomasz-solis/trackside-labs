"""Corner speeds from laps whose own distance is wrong: stuck signal, shifted start, noise."""

from __future__ import annotations

import fastf1
import numpy as np
import pandas as pd
import pytest

from src.extractors import car_track_traits

_CORNERS = np.array([1000.0, 2000.0, 3000.0])
_APEX = (90.0, 170.0, 230.0)  # slow, medium, fast


def _speed_at(distance: np.ndarray, extra: float = 0.0) -> np.ndarray:
    """A 4 km lap at 300 km/h with one dip per corner, ``extra`` km/h faster in each."""
    speed = np.full_like(distance, 300.0) + 5 * np.sin(distance / 90.0)
    for corner, apex in zip(_CORNERS, _APEX, strict=True):
        dip = np.exp(-(((distance - corner) / 120.0) ** 2))
        speed = speed * (1 - dip) + (apex + extra) * dip
    return speed


def _car_data(*, extra: float = 0.0, late_m: float = 0.0, stuck: slice | None = None):
    """Car data every 0.25 s. ``late_m`` starts the lap late; ``stuck`` repeats one speed."""
    place, speeds = late_m, []
    while place < 4000.0 + late_m:
        speeds.append(float(_speed_at(np.array([place]), extra)[0]))
        place += speeds[-1] / 3.6 * 0.25
    speed = np.array(speeds)
    if stuck is not None:
        speed[stuck] = speed[stuck.start]
    time = pd.to_timedelta(np.arange(len(speed)) * 0.25, unit="s")
    return fastf1.core.Telemetry(
        {"Time": time, "SessionTime": time, "Speed": speed, "Throttle": 100.0, "Brake": False}
    )


class _Lap(dict):
    def __init__(self, seconds, **lap):
        super().__init__(LapTime=pd.Timedelta(seconds=seconds))
        self._tel = _car_data(**lap)

    def get_car_data(self):
        return self._tel


@pytest.fixture
def traits(monkeypatch):
    """Measure a session of laps, two cars a team, with the corners given on a sound lap."""

    def measure(**changed):
        laps = {code: _Lap(80 + i) for i, code in enumerate("ABCDEFGH")}
        laps |= changed
        monkeypatch.setattr(car_track_traits, "_fastest_laps", lambda session: laps)
        monkeypatch.setattr(car_track_traits, "corner_distances", lambda session: _CORNERS)
        teams = {code: f"team{i // 2}" for i, code in enumerate("ABCDEFGH")}
        return car_track_traits.team_traits_from_qualifying(object(), teams)

    return measure


def test_a_faster_car_in_corners_shows_as_faster_in_every_class(traits):
    frame = traits(C=_Lap(82, extra=6.0), D=_Lap(83, extra=6.0))

    assert frame.loc["team1", ["slow", "medium", "fast"]].to_list() == pytest.approx(
        [6.0, 6.0, 6.0], abs=2.0
    )
    assert frame.loc["team2", ["slow", "medium", "fast"]].abs().max() < 2.0
    # The same gap is a larger share of a slow corner's speed than of a fast one's.
    percent = frame.loc["team1", ["slow_pct", "medium_pct", "fast_pct"]].to_list()
    assert percent == pytest.approx([6 / 0.9, 6 / 1.7, 6 / 2.3], abs=2.0)


def test_a_lap_that_starts_late_is_read_at_the_real_corners(traits):
    frame = traits(C=_Lap(82, late_m=120.0), D=_Lap(83, late_m=-120.0))

    assert frame[["slow", "medium", "fast"]].abs().max().max() < 3.0


def test_a_stuck_speed_signal_on_the_quickest_lap_moves_no_other_car(traits):
    # Stuck for 6 s from before the second corner: every later corner is out of place.
    frame = traits(A=_Lap(80, stuck=slice(65, 89)))

    assert frame[["slow", "medium", "fast"]].abs().max().max() < 3.0


def test_a_corner_that_cannot_be_matched_or_is_too_far_off_is_left_out(traits, monkeypatch):
    frame = traits(C=_Lap(82, extra=40.0), D=_Lap(83, extra=40.0))
    assert frame.loc["team1", ["slow", "medium", "fast"]].isna().all()

    noise = _Lap(82)
    noise._tel["Speed"] = np.random.default_rng(0).uniform(80, 320, len(noise._tel))
    other = _Lap(83)
    other._tel["Speed"] = np.random.default_rng(1).uniform(80, 320, len(other._tel))
    frame = traits(C=noise, D=other)
    assert frame.loc["team1", ["slow", "medium", "fast"]].isna().all()


def test_the_reference_lap_skips_a_stuck_signal_unless_every_lap_has_one(monkeypatch):
    stuck, sound = _Lap(80, stuck=slice(65, 89)), _Lap(81)
    monkeypatch.setattr(car_track_traits, "_fastest_laps", lambda session: {"A": stuck, "B": sound})
    assert car_track_traits.reference_lap(object())[0] is sound

    monkeypatch.setattr(car_track_traits, "_fastest_laps", lambda session: {"A": stuck})
    assert car_track_traits.reference_lap(object())[0] is stuck


def test_corners_are_dips_and_the_start_line_is_not_one():
    dist = np.arange(0.0, 4000.0, 15.0)
    speed = _speed_at(dist)
    # The lap starts out of its last corner, at 248 km/h, and ends braking for the first one.
    speed[dist < 150] = np.linspace(248, 300, (dist < 150).sum())
    speed[dist > 3850] = np.linspace(300, 240, (dist > 3850).sum())

    assert car_track_traits.speed_dips(dist, speed) == pytest.approx(_CORNERS, abs=15)
