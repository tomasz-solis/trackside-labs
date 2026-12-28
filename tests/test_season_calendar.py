"""Tests for the committed season calendar and when it stands in for FastF1's."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
from scripts import build_race_accounts

from src.data.circuit_registry import resolve_circuit
from src.pipeline import warmup
from src.utils import season_calendar
from src.utils.season_calendar import committed_schedule, season_event, season_schedule


def _races():
    schedule = committed_schedule(2027)
    return schedule[~schedule.is_testing()]


def _nothing(*_args, **_kwargs):
    return committed_schedule(2027).iloc[:0]


def _down(*_args, **_kwargs):
    raise ValueError("Failed to load any schedule data.")


def test_the_2027_calendar_is_whole_and_every_circuit_is_known():
    races = _races()
    assert list(races.RoundNumber) == list(range(1, 25))
    assert int(races.EventFormat.eq("sprint_qualifying").sum()) == 10
    for _, race in races.iterrows():
        assert resolve_circuit(race.EventName, year=2027, location=race.Location)
        starts = [race[f"Session{index}DateUtc"] for index in range(1, 6)]
        assert starts == sorted(starts) and starts[-1] - starts[0] < timedelta(days=3)
    testing = committed_schedule(2027).iloc[0]
    assert (testing.EventName, testing.Session4, testing.Session5) == (
        "Pre-Season Testing",
        "Practice 4",
        "None",
    )


def test_local_times_become_utc_also_when_the_clocks_change_mid_weekend():
    melbourne = _races().get_event_by_name("Australian Grand Prix")
    assert melbourne.get_session_date("Q", utc=True) == pd.Timestamp("2027-04-03 05:00")
    # Summer time ends in Melbourne on the night before the race.
    assert melbourne.get_session_date("R", utc=True) == pd.Timestamp("2027-04-04 05:00")
    # The Saturday night race in Las Vegas is on Sunday in UTC.
    vegas = _races().get_event_by_name("Las Vegas Grand Prix")
    assert vegas.get_session_date("R", utc=True) == pd.Timestamp("2027-11-21 04:00")


@pytest.mark.parametrize("fastf1_answer", [_nothing, _down], ids=["empty", "unreachable"])
def test_a_2027_run_without_fastf1_targets_bahrain(monkeypatch, fastf1_answer):
    monkeypatch.setattr(warmup.fastf1, "get_event_schedule", fastf1_answer)
    now = datetime(2027, 3, 10, tzinfo=UTC)
    targets = warmup._resolve_warmup_targets(2027, now_utc=now, horizon_races=2)
    assert targets.anchor_race_name == "Bahrain Grand Prix" and targets.anchor_is_sprint
    assert targets.target_races == ("Bahrain Grand Prix", "Saudi Arabian Grand Prix")


def test_the_next_race_comes_from_the_calendar(monkeypatch):
    monkeypatch.setattr(build_race_accounts.fastf1, "get_event_schedule", _nothing)
    (race,) = build_race_accounts.races_to_next(2027, datetime(2027, 1, 1, tzinfo=UTC))
    assert (race["round"], race["race"]) == (1, "Bahrain Grand Prix")
    assert race["sessions"]["SQ"] == "2027-03-12T15:30:00+00:00"
    json.dumps(race)


def test_fastf1_comes_first_once_every_race_has_a_start_time():
    moved = committed_schedule(2027).copy()
    moved["EventName"] = moved["EventName"].replace("Turkish Grand Prix", "Istanbul Grand Prix")
    assert "Istanbul Grand Prix" in set(season_schedule(2027, lambda _year: moved).EventName)

    undated = moved.copy()
    undated.loc[undated.index[-1], "Session5DateUtc"] = pd.NaT
    names = set(season_schedule(2027, lambda _year: undated).EventName)
    assert "Turkish Grand Prix" in names


def test_after_a_miss_fastf1_is_asked_again_only_an_hour_later(monkeypatch):
    asked = []
    now = [1000.0]
    monkeypatch.setattr(season_calendar.time, "monotonic", lambda: now[0])

    def _miss(*_args, **_kwargs):
        asked.append(now[0])
        raise ConnectionError("offline")

    for later in (0, 60, 3000, 3700):
        now[0] = 1000.0 + later
        assert len(season_schedule(2027, _miss, include_testing=False)) == 24
    assert asked == [1000.0, 4700.0]
    assert season_event(2027, "Monaco Grand Prix", _miss).RoundNumber == 8
    assert season_event(2027, 14, _miss).EventName == "Italian Grand Prix"
    assert len(asked) == 2


def test_a_season_without_a_file_is_left_to_fastf1():
    with pytest.raises(ValueError, match="Failed to load"):
        season_schedule(2026, _down)
    assert season_event(2026, "Monaco Grand Prix", lambda *args: args) == (
        2026,
        "Monaco Grand Prix",
    )
