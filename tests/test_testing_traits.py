"""Tests for what pre-season testing shows about the cars, on a made-up testing day."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest
from scripts import measure_testing

from src.data import openf1
from src.extractors import testing_traits
from src.extractors.testing_traits import measure_day, pack_order, refresh_testing_traits
from src.persistence.artifact_store import ArtifactStore
from src.pipeline import warmup

# From the best to the worst in the medium corner; the straights run the other way.
TEAMS = ("Ferrari", "Mercedes", "McLaren", "Alpine", "Williams", "RB")
LAP_M = 5000.0
START = datetime(2027, 2, 24, 7, tzinfo=UTC)
SESSIONS = [
    {
        "session_key": day,
        "date_start": (START + timedelta(days=day)).isoformat(),
        "date_end": (START + timedelta(days=day, hours=9)).isoformat(),
        "is_cancelled": False,
    }
    for day in range(4)
]


def _speed(at_m: np.ndarray, team: int) -> np.ndarray:
    """Return km/h around a lap with a slow, a medium and a fast corner."""
    top = 280.0 + 4 * team
    lowest = {800.0: 80.0, 2200.0: 170.0 - 2 * team, 3600.0: 235.0}
    speed = np.full_like(at_m, top)
    for corner, apex in lowest.items():
        speed -= (top - apex) * np.exp(-(((at_m - corner) / 130.0) ** 2))
    return speed


def _day(session: dict, teams: tuple[str, ...] = TEAMS) -> dict[str, list[dict]]:
    """Return one day's OpenF1 rows: two runs of eight laps for each team."""
    rows: dict[str, list[dict]] = {"laps": [], "stints": [], "car_data": [], "race_control": []}
    rows["drivers"] = [
        {"driver_number": n, "name_acronym": f"D{n:02d}", "team_name": team}
        for n, team in enumerate(teams, 1)
    ]
    start = datetime.fromisoformat(session["date_start"])
    grid = np.linspace(0, LAP_M, 2001)
    for number, team in enumerate(teams, 1):
        speed = _speed(grid, TEAMS.index(team))
        clock = np.r_[0, np.cumsum(np.diff(grid) / (speed[1:] / 3.6))]
        lap_s = float(clock[-1])
        now = start + timedelta(minutes=10 * number)
        for run in range(2):
            first = 1 + 8 * run
            rows["stints"].append(
                {
                    "driver_number": number,
                    "stint_number": run + 1,
                    "lap_start": first,
                    "lap_end": first + 7,
                    "compound": ("SOFT", "HARD")[run],
                    "tyre_age_at_start": 0,
                }
            )
            for lap in range(first, first + 8):
                rows["laps"].append(
                    {
                        "driver_number": number,
                        "lap_number": lap,
                        "date_start": now.isoformat(),
                        "lap_duration": lap_s,
                        "is_pit_out_lap": lap == first,
                    }
                )
                for tick in np.arange(0.0, lap_s, 0.25):
                    metres = np.interp(tick, clock, grid)
                    kph = float(np.interp(metres, grid, speed))
                    rows["car_data"].append(
                        {
                            "driver_number": number,
                            "date": (now + timedelta(seconds=float(tick))).isoformat(),
                            "speed": round(kph),
                            "throttle": 100 if kph > 270 else 40,
                        }
                    )
                now += timedelta(seconds=lap_s)
            now += timedelta(hours=2)
    return rows


@pytest.fixture
def testing(monkeypatch):
    """Serve four made-up testing days; ``asked`` lists the car data requests."""
    state = SimpleNamespace(asked=[], down=set(), days={})

    def _get(endpoint, *, cache=True, **params):
        if endpoint == "meetings":
            return [
                {"meeting_key": 1, "meeting_name": "Pre-Season Testing"},
                {"meeting_key": 2, "meeting_name": "Bahrain Grand Prix"},
            ]
        if endpoint == "sessions":
            assert params["meeting_key"] == 1
            return SESSIONS
        key = params["session_key"]
        if key in state.down:
            raise openf1.OpenF1TransportError("cut off")
        rows = state.days.setdefault(key, _day(SESSIONS[key]))[endpoint]
        if endpoint == "car_data":
            assert params["speed>"] == 40 and not cache
            state.asked.append((key, params["driver_number"]))
            return [row for row in rows if row["driver_number"] == params["driver_number"]]
        return rows

    monkeypatch.setattr(openf1, "_get", _get)
    return state


def test_the_order_comes_from_the_corners_and_not_from_the_lap_times(testing):
    day = measure_day(0, SESSIONS[0]["date_start"])
    laps = {row["driver_number"]: row["lap_duration"] for row in testing.days[0]["laps"]}
    assert min(laps, key=laps.get) == len(TEAMS)  # the worst car in the corner has the best lap
    order = pack_order({"2027-02-24": day})
    assert [row["team"] for row in order] == list(TEAMS)
    assert order[0]["behind_kph"] == 0 and order[1]["behind_kph"] == pytest.approx(2, abs=1)
    assert day["Ferrari"]["laps"] == 12  # out-laps and in-laps are not counted
    assert day["Ferrari"]["slow"] == pytest.approx(0, abs=1)
    # One day cannot say how much a team moves from day to day.
    assert order[0]["best_place"] is None


def test_teams_that_swap_between_days_share_a_range_of_places():
    def _teams(*speeds):
        return {t: {"laps": 50, "medium": v} for t, v in zip(TEAMS, speeds, strict=False)}

    order = pack_order(
        {"a": _teams(9, 3, 2, 0, -5), "b": _teams(9.5, 2, 3, 0, -5.5), "c": _teams(9, 3, 2.5, 0)}
    )
    places = {row["team"]: (row["best_place"], row["worst_place"]) for row in order}
    assert places["Ferrari"] == (1, 1)
    assert places["Mercedes"] == places["McLaren"] == (2, 3)
    assert places["Williams"] == (5, 5)
    assert {row["team"]: row["days"] for row in order}["Williams"] == 2
    assert pack_order({}) == []


def test_each_finished_day_is_measured_once_and_kept(testing, tmp_path):
    store = ArtifactStore(data_root=tmp_path)
    second_evening = START + timedelta(days=1, hours=10)
    saved = refresh_testing_traits(2027, store=store, now=second_evening)
    assert list(saved["days"]) == ["2027-02-24", "2027-02-25"]
    assert len(testing.asked) == 2 * len(TEAMS)

    refresh_testing_traits(2027, store=store, now=second_evening)
    assert len(testing.asked) == 2 * len(TEAMS)

    # A day that breaks halfway keeps the days before it and is asked for again.
    testing.down.add(3)
    with pytest.raises(openf1.OpenF1TransportError):
        refresh_testing_traits(2027, store=store, now=START + timedelta(days=5))
    kept = store.load_artifact("testing_traits", "2027::testing_traits")
    assert list(kept["days"]) == ["2027-02-24", "2027-02-25", "2027-02-26"]
    testing.down.clear()
    saved = refresh_testing_traits(2027, store=store, now=START + timedelta(days=5))
    assert len(saved["days"]) == 4 and saved["order"][0]["team"] == "Ferrari"


def test_a_day_with_too_few_teams_is_not_saved(testing, tmp_path):
    testing.days[0] = _day(SESSIONS[0], TEAMS[:3])
    store = ArtifactStore(data_root=tmp_path)
    saved = refresh_testing_traits(2027, store=store, now=START + timedelta(hours=11))
    assert saved["days"] == {}


@pytest.mark.real_team_race_pace
@pytest.mark.parametrize(
    ("now", "failure", "asks", "errors"),
    [
        (datetime(2027, 2, 25, 1, tzinfo=UTC), None, 1, 0),
        (datetime(2027, 2, 25, 1, tzinfo=UTC), openf1.OpenF1LiveSession("live"), 1, 0),
        (datetime(2027, 2, 25, 1, tzinfo=UTC), openf1.OpenF1TransportError("down"), 1, 1),
        (datetime(2027, 1, 14, tzinfo=UTC), None, 0, 0),
        (datetime(2027, 3, 14, 16, tzinfo=UTC), None, 0, 0),
    ],
    ids=["measured", "live session", "outage", "before testing", "after the first race"],
)
def test_the_hourly_job_measures_testing_only_until_the_first_race(
    monkeypatch, now, failure, asks, errors
):
    calls = []

    def _refresh(year, *, now):
        calls.append(year)
        if failure:
            raise failure

    def _offline(*_args, **_kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(warmup.fastf1, "get_event_schedule", _offline)
    monkeypatch.setattr(testing_traits, "refresh_testing_traits", _refresh)
    ctx = SimpleNamespace(year=2027, run_now=now, dry_run=False, summary=SimpleNamespace(errors=[]))
    warmup._stage_measure_testing(ctx)
    assert (len(calls), len(ctx.summary.errors)) == (asks, errors)


def test_the_command_prints_the_order(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["measure_testing.py", "--year", "2027"])
    days = {day: {"RB": {"laps": 9, "medium": 1}, "Audi": {"laps": 8, "medium": 4}} for day in "ab"}
    saved = {"days": days, "order": pack_order(days)}
    monkeypatch.setattr(measure_testing, "refresh_testing_traits", lambda year: saved)
    assert measure_testing.main() == 0
    assert [line.split() for line in capsys.readouterr().out.splitlines()[3:]] == [
        ["1", "Audi", "0.0", "1-1", "16"],
        ["2", "RB", "3.0", "2-2", "18"],
    ]
    monkeypatch.setattr(measure_testing, "refresh_testing_traits", lambda year: {"days": {}})
    assert measure_testing.main() == 1
