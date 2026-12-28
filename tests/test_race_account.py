"""Tests for the split of each car's gap to the winner."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from scripts import build_race_accounts

from src.analysis.race_account import (
    account_line,
    completed_laps,
    driver_gaps,
    qualifying_events,
    qualifying_pace,
    race_account,
    race_trace,
    team_pace,
    teammate_gaps,
    top_speed,
)

_CAUSAL = re.compile(
    r"\b(because|due to|thanks to|caused?|reason|pace|deserved|would have|strategy|mistake)\b", re.I
)


def _race(gaps, *, laps=20, status=None, stops=None, official=None, lap_counts=None, missing=()):
    """Build laps and results. ``gaps`` maps a driver to seconds lost on each lap number."""
    rows, results = [], []
    for position, (driver, lost) in enumerate(gaps.items(), start=1):
        clock = 0.0
        done = (lap_counts or {}).get(driver, laps)
        for lap in range(1, done + 1):
            clock += 90.0 + lost.get(lap, lost.get("each", 0.0))
            if (driver, lap) in missing:
                continue
            pit = pd.Timedelta(seconds=clock) if lap in (stops or {}).get(driver, ()) else pd.NaT
            rows.append(
                {
                    "Driver": driver,
                    "LapNumber": float(lap),
                    "Time": pd.Timedelta(seconds=clock),
                    "TrackStatus": (status or {}).get(lap, "1"),
                    "PitInTime": pit,
                    "PitOutTime": pd.NaT,
                }
            )
        gap = (official or {}).get(
            driver, sum(lost.get(n, lost.get("each", 0.0)) for n in range(1, laps + 1))
        )
        results.append(
            {
                "Abbreviation": driver,
                "LastName": driver.title(),
                "Position": float(position),
                "GridPosition": float(position),
                "Laps": float(done),
                "Time": pd.Timedelta(seconds=gap) if done == laps else pd.NaT,
            }
        )
    return race_account(pd.DataFrame(rows), pd.DataFrame(results))


def _car(account, driver="ANT"):
    return next(car for car in account["cars"] if car["driver"] == driver)


def test_the_gap_splits_into_opening_lap_stops_and_racing_laps():
    account = _race({"RUS": {}, "ANT": {1: 4.0, 10: 5.0, "each": -0.25}}, stops={"ANT": [10]})
    car = _car(account)

    assert (car["status"], car["stops"], car["added"]) == ("split", 1, 0.0)
    assert (car["opening"], car["stops_s"], car["racing"]) == (4.0, 5.0, -4.5)
    assert car["gap"] == pytest.approx(4.5)
    assert account_line(car) == (
        "Ant gained 4.5 s over the racing laps, but lost 4.0 s on the opening lap and "
        "5.0 s on laps with a stop or a (virtual) safety car."
    )


@pytest.mark.parametrize("code", ["4", "5", "6", "71"])
def test_neutralised_laps_take_one_lap_each_side(code):
    car = _car(_race({"RUS": {}, "ANT": {9: 3.0, 10: 3.0, 11: 3.0}}, status={10: code}))

    assert (car["stops_s"], car["racing"]) == (9.0, 0.0)


def test_a_local_yellow_is_racing():
    car = _car(_race({"RUS": {}, "ANT": {"each": 0.5}}, status={10: "12"}))

    assert (car["stops_s"], car["racing"]) == (0.0, 9.5)
    assert car["headline"] == "racing"


def test_a_red_flag_is_named():
    account = _race({"RUS": {}, "ANT": {"each": 0.5, 10: -6.0}}, status={10: "5"})

    assert account["red_flag"] is True
    line = account_line(_car(account), red_flag=True)
    assert "stop, a (virtual) safety car or a red flag" in line


def test_uneven_wet_laps_still_split():
    lost = {lap: (1.0 if lap % 2 else -0.5) for lap in range(1, 21)}
    car = _car(_race({"RUS": {}, "ANT": lost}))

    assert car["status"] == "split"
    assert car["racing"] == 4.0


def test_lapped_and_retired_cars_get_places_only():
    account = _race({"RUS": {}, "ANT": {"each": 5.0}, "NOR": {}}, lap_counts={"ANT": 19, "NOR": 3})

    for driver in ("ANT", "NOR"):
        car = _car(account, driver)
        assert car["status"] == "places"
        assert "racing" not in car
        assert account_line(car) == ""
        assert car["after_lap_1"] is not None


def test_the_lap_a_car_retired_on_is_not_counted():
    laps = pd.DataFrame(
        {
            "Driver": ["RUS", "RUS", "VER", "ANT", "ANT", "GAS"],
            "LapNumber": [1.0, 2.0, 1.0, 1.0, 2.0, 1.0],
        }
    )
    results = pd.DataFrame({"Abbreviation": ["RUS", "ANT", "VER"], "Laps": [2.0, 1.0, 0.0]})

    kept = completed_laps(laps, results)

    # Out on lap 1 leaves nothing; a car the result does not list keeps its laps.
    assert list(kept["Driver"]) == ["RUS", "RUS", "ANT", "GAS"]


def test_time_added_by_the_official_result_is_shown_apart():
    account = _race({"RUS": {}, "ANT": {"each": 0.1}, "NOR": {"each": 0.2}}, official={"NOR": 14.0})
    car = _car(account, "NOR")

    assert (car["added"], car["racing"]) == (10.0, 3.8)
    assert "The official result adds 10 s." in account_line(car)


def test_laps_that_miss_the_official_gap_are_withheld():
    account = _race({"RUS": {}, "ANT": {"each": 0.1}, "NOR": {"each": 0.2}}, official={"NOR": 6.6})

    assert _car(account)["status"] == "split"
    assert _car(account, "NOR")["reason"] == "the laps do not add up to the official gap"


def test_a_race_with_mostly_bad_timing_shows_no_split_at_all():
    account = _race(
        {"RUS": {}, "ANT": {}, "NOR": {}, "LEC": {}},
        official={"ANT": 5.0, "NOR": 2.4, "LEC": 3.1},
    )

    assert [car["status"] for car in account["cars"]] == ["winner"] + ["withheld"] * 3
    assert "racing" not in _car(account)


@pytest.mark.parametrize("missing", [("ANT", 7), ("RUS", 7), ("ANT", 20)])
def test_a_missing_lap_is_withheld_not_guessed(missing):
    car = _car(_race({"RUS": {}, "ANT": {"each": 0.1}}, missing={missing}))

    assert car["reason"] == "lap times are missing"


def test_one_odd_racing_lap_is_withheld():
    car = _car(_race({"RUS": {}, "ANT": {8: 25.0}}))

    assert car["reason"] == "one or more racing laps are far off the rest"


def test_an_empty_lap_after_the_flag_is_ignored():
    laps = pd.DataFrame(
        [
            {"Driver": d, "LapNumber": n, "Time": t, "TrackStatus": "1", "PitInTime": pd.NaT,
             "PitOutTime": pd.NaT}
            for d, n, t in (
                ("RUS", 1.0, pd.Timedelta(seconds=90)),
                ("RUS", 2.0, pd.NaT),
                ("ANT", 1.0, pd.Timedelta(seconds=91)),
            )
        ]
    )  # fmt: skip
    results = pd.DataFrame(
        {
            "Abbreviation": ["RUS", "ANT"],
            "LastName": ["Russell", "Antonelli"],
            "Position": [1.0, 2.0],
            "GridPosition": [1.0, 2.0],
            "Laps": [1.0, 1.0],
            "Time": [pd.Timedelta(minutes=90), pd.Timedelta(seconds=1)],
        }
    )

    assert _car(race_account(laps, results))["opening"] == 1.0


def test_no_laps_or_result_gives_a_reason():
    account = race_account(pd.DataFrame(), pd.DataFrame({"Abbreviation": [], "Position": []}))

    assert (account["cars"], account["reason"]) == ([], "no laps or no result")


def test_no_sentence_names_a_cause():
    account = _race(
        {
            "RUS": {},
            "ANT": {1: 4.0, 10: 5.0, "each": -0.25},
            "NOR": {"each": 0.3},
            "LEC": {8: 25.0},
            "HAM": {"each": 0.1},
        },
        stops={"ANT": [10]},
        official={"NOR": 11.0},
    )

    lines = [account_line(car) for car in account["cars"]]
    assert sum(bool(line) for line in lines) == 4
    assert [line for line in lines if _CAUSAL.search(line)] == []


def test_one_failed_race_does_not_stop_the_others(patcher, tmp_path):
    def _build(_year, round_number):
        if round_number == 1:
            raise RuntimeError("both sources down")
        return {"round": round_number, "cars": []}

    patcher.setattr(build_race_accounts, "enable_fastf1_cache", lambda: None)
    patcher.setattr(build_race_accounts, "build_race", _build)

    code = build_race_accounts.main(
        ["--year", "2026", "--rounds", "1", "2", "--out", str(tmp_path)]
    )

    assert code == 1
    assert [path.name for path in tmp_path.iterdir()] == ["2026_02.json"]


def test_a_race_says_which_laps_have_no_data(patcher, tmp_path, caplog):
    whole = {"gap": 0.0, "straights": 0.0, "braking": 17.0}
    laps = {"Q1": {"ANT": whole, "RUS": {"gap": 0.1}}, "Q2": {"ANT": {"gap": 0, "straights": 0}}}
    patcher.setattr(build_race_accounts, "enable_fastf1_cache", lambda: None)
    patcher.setattr(
        build_race_accounts,
        "build_race",
        lambda _year, number: {"qualifying_parts": laps if number == 1 else {"Q1": {"ANT": whole}}},
    )

    assert (
        build_race_accounts.main(["--year", "2026", "--rounds", "1", "2", "--out", str(tmp_path)])
        == 0
    )
    assert [record.getMessage() for record in caplog.records] == [
        "Round 1, qualifying laps without data: straights in 1 of 3, braking in 2 of 3"
    ]


def test_a_measured_race_is_kept_unless_asked_and_a_bad_one_never_replaces_it(patcher, tmp_path):
    new = {"round": 2, "cars": [{"driver": "ANT"}]}
    patcher.setattr(build_race_accounts, "enable_fastf1_cache", lambda: None)
    patcher.setattr(build_race_accounts, "build_race", lambda *_args: new)
    path = tmp_path / "2026_02.json"
    path.write_text('{"cars": [{"driver": "RUS"}]}', encoding="utf-8")
    order = ["--year", "2026", "--rounds", "2", "--out", str(tmp_path)]

    assert build_race_accounts.main(order) == 0
    assert "RUS" in path.read_text(encoding="utf-8")

    new["team_pace"] = {"Mercedes": float("nan")}
    assert build_race_accounts.main([*order, "--rebuild"]) == 1
    assert "RUS" in path.read_text(encoding="utf-8")

    del new["team_pace"]
    assert build_race_accounts.main([*order, "--rebuild"]) == 0
    assert "ANT" in path.read_text(encoding="utf-8")


def test_races_without_a_result_are_written_with_their_times_and_never_over_a_result(
    patcher, tmp_path
):
    def _event(number, name, start):
        row = {f"Session{index}": "None" for index in range(1, 6)}
        row |= {f"Session{index}DateUtc": pd.NaT for index in range(1, 6)}
        row |= {
            "Session4": "Qualifying",
            "Session4DateUtc": pd.Timestamp(start) - pd.Timedelta("1D"),
        }
        row |= {"Session5": "Race", "Session5DateUtc": pd.Timestamp(start)}
        return {"RoundNumber": number, "EventName": f"{name} Grand Prix", **row}

    past, future = pd.Timestamp("2020-03-15 15:00"), pd.Timestamp("2199-03-14 15:00")
    schedule = pd.DataFrame(
        [_event(1, "Past", past), _event(2, "Next", future), _event(3, "Later", future)]
    )
    patcher.setattr(build_race_accounts, "enable_fastf1_cache", lambda: None)
    patcher.setattr(
        build_race_accounts.fastf1, "get_event_schedule", lambda *_args, **_kwargs: schedule
    )
    order = ["--year", "2199", "--next", "--out", str(tmp_path)]

    assert build_race_accounts.main(order) == 0
    # A race that has begun keeps its page until it is measured.
    begun, path = sorted(tmp_path.iterdir())
    assert json.loads(begun.read_text(encoding="utf-8"))["race"] == "Past Grand Prix"
    race = json.loads(path.read_text(encoding="utf-8"))
    assert (path.name, race["race"]) == ("2199_02.json", "Next Grand Prix")
    assert race["sessions"]["R"] == "2199-03-14T15:00:00+00:00"

    path.write_text('{"cars": [{}]}', encoding="utf-8")
    assert build_race_accounts.main(order) == 0
    assert path.read_text(encoding="utf-8") == '{"cars": [{}]}'

    schedule = schedule.iloc[:1]
    assert build_race_accounts.main(order) == 0
    schedule = schedule.iloc[:0]
    assert build_race_accounts.main(order) == 1


class _Database:
    """Stands in for the artifact store in database mode."""

    def __init__(self, *kept):
        self.kept, self.down, self.refuses = dict.fromkeys(kept), False, False

    def __call__(self):
        return self

    def list_artifacts(self, kind, *, key_prefix, strict, **_more):
        assert (kind, strict) == ("race_account", True)
        if self.down:
            raise RuntimeError("the database is down")
        return [{"artifact_key": key} for key in self.kept if key.startswith(key_prefix)]

    def save_artifact(self, _kind, key, data):
        if self.refuses:
            return {"storage": "file_only"}
        self.kept[key] = data
        return {"id": "1"}


@pytest.fixture
def hourly(monkeypatch, tmp_path):
    """Run the hourly job on a season of three finished races and one to come."""
    database, measured = _Database("2027::01"), []

    def _build(_year, number):
        measured.append(number)
        return {"year": 2027, "round": number, "cars": [{"driver": "ANT"}]}

    now = datetime.now(UTC)
    starts = {1: -400, 2: -200, 3: -3.1, 4: -2.9}
    races = [
        {"round": number, "sessions": {"R": (now + timedelta(hours=hours)).isoformat()}}
        for number, hours in starts.items()
    ]
    monkeypatch.setenv("USE_DB_STORAGE", "dual_write")
    for name, stand_in in {
        "enable_fastf1_cache": lambda: None,
        "install_archive_guard": lambda: None,
        "restore_f1tv_token": lambda: None,
        "save_f1tv_token": lambda _token: None,
        "ArtifactStore": database,
        "_calendar": lambda _year: races,
        "build_race": _build,
    }.items():
        monkeypatch.setattr(build_race_accounts, name, stand_in)
    order = ["--year", "2027", "--finished", "--store", "--next", "--out", str(tmp_path)]
    return lambda: build_race_accounts.main(order), database, measured


def _results(folder):
    """Name the files with a result; the others only hold the times of a race."""
    return [
        path.name for path in sorted(folder.iterdir()) if "cars" in json.loads(path.read_bytes())
    ]


def test_the_hourly_job_measures_each_finished_race_once(hourly, tmp_path):
    run, database, measured = hourly
    assert run() == 0
    # Round 1 is kept already, and round 4 may still be running.
    assert measured == [2, 3]
    assert database.kept["2027::03"]["cars"] == [{"driver": "ANT"}]
    # Round 4 keeps its page meanwhile, and round 1 needs none: the database has it.
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "2027_02.json",
        "2027_03.json",
        "2027_04.json",
    ]
    assert _results(tmp_path) == ["2027_02.json", "2027_03.json"]

    # The next run starts on an empty disk and has only the database.
    for path in tmp_path.iterdir():
        path.unlink()
    assert run() == 0
    assert measured == [2, 3]


def test_a_race_the_database_did_not_take_is_tried_again(hourly, tmp_path):
    run, database, measured = hourly
    database.refuses = True
    assert run() == 1
    assert _results(tmp_path) == []

    database.refuses = False
    assert run() == 0
    assert measured == [2, 3, 2, 3]


def test_nothing_is_measured_without_the_list_of_kept_races(hourly, monkeypatch):
    run, database, measured = hourly
    database.down = True
    assert run() == 1
    monkeypatch.setenv("USE_DB_STORAGE", "file_only")
    assert run() == 2
    assert measured == []


def test_a_live_session_makes_a_race_wait_and_is_no_failure(hourly, monkeypatch, tmp_path):
    def _closed(*_args):
        raise build_race_accounts.openf1.OpenF1LiveSession("closed")

    run, _database, _measured = hourly
    monkeypatch.setattr(build_race_accounts, "build_race", _closed)
    assert run() == 0
    assert _results(tmp_path) == []


@pytest.mark.skipif(sys.platform == "win32", reason="the hourly run is on Linux")
@pytest.mark.parametrize(
    ("forecasts", "races", "site", "code"),
    [(0, 0, 0, 0), (1, 0, 0, 1), (0, 1, 0, 1), (0, 0, 2, 2), (2, 1, 1, 2), (137, 0, 1, 137)],
)
def test_a_failure_of_one_part_shows_and_stops_no_other(tmp_path, forecasts, races, site, code):
    stub = tmp_path / "python"
    stub.write_text(
        f'#!/bin/sh\necho "$@"\ncase "$1" in *warmup*) exit {forecasts};; '
        f"*accounts*) exit {races};; *) exit {site};; esac\n"
    )
    stub.chmod(0o755)
    script = Path(build_race_accounts.__file__).with_name("start_cron.sh")
    path = {"PATH": f"{tmp_path}:/usr/bin:/bin"}
    run = {"args": ["bash", str(script), "2027"], "capture_output": True, "text": True}
    done = subprocess.run(env={**path, "SITE_BUCKET": "site"}, **run)
    assert done.returncode == code
    assert done.stdout.splitlines() == [
        "scripts/warmup_precompute.py --year 2027 --require-db",
        "scripts/build_race_accounts.py --year 2027 --finished --store --next "
        "--out data/processed/race_accounts",
        "scripts/export_site_data.py --year 2026 2027 --publish",
    ]

    # Without a bucket the public site is left alone.
    done = subprocess.run(env=path, **run)
    assert done.returncode == max(forecasts, races)
    assert "export_site_data" not in done.stdout


def _laps(driver, stops=(), compounds=("SOFT",), laps=10, lost=0.0, late=0, status=None):
    """One car's laps. ``late`` moves every stint start, as the feeds sometimes do."""
    starts = [1, *(lap + 1 + late for lap in stops)]
    rows = []
    for lap in range(1, laps + 1):
        stint = sum(lap >= start for start in starts)
        rows.append(
            {
                "Driver": driver,
                "Team": driver,
                "LapNumber": float(lap),
                "Time": pd.Timedelta(seconds=lap * (90.0 + lost)),
                "LapTime": pd.Timedelta(seconds=90.0 + lost),
                "TrackStatus": (status or {}).get(lap, "1"),
                "PitInTime": pd.Timedelta(seconds=1) if lap in stops else pd.NaT,
                "PitOutTime": pd.NaT,
                "Stint": float(stint),
                "Compound": compounds[stint - 1],
            }
        )
    return pd.DataFrame(rows)


def _account(**cars):
    return {
        "winner": "RUS",
        "laps": 10,
        "cars": [{"driver": "RUS", "status": "winner"}]
        + [{"driver": driver, **car} for driver, car in cars.items()],
    }


@pytest.mark.parametrize("late", [0, 1])
def test_a_tyre_set_starts_on_the_lap_after_the_stop(late):
    laps = pd.concat(
        [_laps("RUS"), _laps("ANT", stops=(4,), compounds=("SOFT", "None"), late=late)]
    )
    trace = race_trace(laps, _account(ANT={"status": "split"}))["cars"]["ANT"]

    assert trace["pit_laps"] == [4]
    assert trace["tyres"] == [
        {"compound": "SOFT", "from_lap": 1, "to_lap": 4},
        {"compound": None, "from_lap": 5, "to_lap": 10},
    ]


def test_stops_on_consecutive_laps_give_no_backward_tyre_set():
    laps = _laps("RUS", stops=(4, 5), compounds=("SOFT", "HARD", "SOFT"))
    tyres = race_trace(laps, _account())["cars"]["RUS"]["tyres"]

    assert [(item["from_lap"], item["to_lap"]) for item in tyres] == [(1, 4), (5, 5), (6, 10)]


def test_a_gap_line_is_drawn_only_when_it_can_be_trusted():
    laps = pd.concat([_laps("RUS", status={3: "4"}), _laps("ANT", lost=0.5), _laps("VER", laps=4)])
    account = _account(
        ANT={"status": "split"},
        VER={"status": "places"},
    )
    trace = race_trace(laps, account)

    assert trace["neutral_laps"] == [3]
    assert trace["cars"]["ANT"]["gaps"][-1] == 5.0
    assert trace["cars"]["VER"]["gaps"] == [0.0] * 4 + [None] * 6
    account["cars"][1].update(status="withheld", reason="the laps do not add up")
    assert race_trace(laps, account)["cars"]["ANT"]["gaps"] is None
    no_lead = laps[~((laps["Driver"] == "RUS") & (laps["LapNumber"] == 7))]
    assert race_trace(no_lead, account)["cars"]["VER"]["gaps"] is None


def test_a_safety_car_is_saved_on_each_cars_own_lap():
    laps = pd.concat([_laps("RUS", status={5: "4"}), _laps("ANT", status={4: "14", 5: "4"})])
    trace = race_trace(laps, _account(ANT={"status": "split"}))

    assert trace["neutral_laps"] == trace["cars"]["RUS"]["neutral_laps"] == [5]
    assert trace["cars"]["ANT"]["neutral_laps"] == [4, 5]


def test_team_pace_ignores_a_car_that_ran_under_half_the_laps():
    laps = pd.concat(
        [
            _laps("RUS"),
            _laps("LAW", lost=1.0).assign(Team="RB"),
            _laps("LIN", lost=4.0, laps=4).assign(Team="RB"),
        ]
    )

    assert team_pace(laps) == {"RB": 1.0, "RUS": 0.0}


def test_qualifying_pace_is_the_best_lap_of_either_car_in_any_segment():
    times = pd.DataFrame(
        {
            "TeamName": ["A", "A", "B", "C"],
            "Q1": pd.to_timedelta([70.0, 70.5, 70.2, None], unit="s"),
            "Q2": pd.to_timedelta([69.5, 69.0, 69.9, None], unit="s"),
            "Q3": pd.to_timedelta([69.2, None, None, None], unit="s"),
        }
    )

    assert qualifying_pace(times) == {"A": 0.0, "B": 0.9}


def test_qualifying_events_name_the_flag_the_rain_and_who_set_no_time_when_it_counted():
    # 14 cars: ten reach the last part, two of the other four the second.
    drivers = [f"D{place}" for place in range(1, 15)]
    lap = pd.Timedelta(seconds=80)
    results = pd.DataFrame({"Abbreviation": drivers, "Position": range(1, 15)})
    results["Q1"] = [lap] * 13 + [pd.NaT]
    results["Q2"] = [lap] * 11 + [pd.NaT] * 3
    results["Q3"] = [lap] * 9 + [pd.NaT] * 5
    laps = pd.DataFrame(
        {"Driver": ["D1", "D1", "D2"], "Compound": ["SOFT", "WET", "HARD"], "TrackStatus": "1"}
    )

    dry = qualifying_events(laps.iloc[:1], results)
    assert dry == {"red_flag": False, "wet_cars": 0, "no_time": ["D10", "D12", "D14"]}
    stopped = qualifying_events(laps.assign(TrackStatus=["1", "25", "1"]), results)
    assert (stopped["red_flag"], stopped["wet_cars"]) == (True, 1)


def test_the_last_practice_that_ran_gives_the_order(patcher):
    ran = {"FP2": [{"driver": "NOR"}, {"driver": "VER"}]}

    def _results(_year, _race, code):
        if code not in ran:
            raise build_race_accounts.openf1.OpenF1Unavailable(code)
        return ran[code]

    patcher.setattr(build_race_accounts.openf1, "fetch_session_results", _results)
    order = build_race_accounts._practice_order
    assert order(2026, "Italian Grand Prix", {"FP3": ""}) == ["NOR", "VER"]
    assert order(2026, "Italian Grand Prix", {"SQ": ""}) == []

    def _down(*_args):
        raise build_race_accounts.openf1.OpenF1TransportError("down")

    # An outage must fail the race, not save it without a practice.
    patcher.setattr(build_race_accounts.openf1, "fetch_session_results", _down)
    with pytest.raises(build_race_accounts.openf1.OpenF1TransportError):
        order(2026, "Italian Grand Prix", {"FP3": ""})


def _pair(lost_a, lost_b, *, laps=14, age_b=0, stops_b=(), final=None):
    """Return two teammates' laps, dry weather, and matching race and qualifying results."""
    cars = []
    for driver, lost in (("AAA", lost_a), ("BBB", lost_b)):
        own = _laps(driver, laps=laps, lost=lost, stops=stops_b if driver == "BBB" else ())
        age = own["LapNumber"] + (age_b if driver == "BBB" else 0)
        cars.append(own.assign(Team="T", TyreLife=age, Compound="HARD", IsAccurate=True))
    minutes = pd.to_timedelta(range(0, 40), unit="min")
    weather = pd.DataFrame({"Time": minutes, "Rainfall": False})
    results = pd.DataFrame({"TeamName": "T", "Abbreviation": ["BBB", "AAA"]})
    times = pd.DataFrame(final or {"Q1": [80.0, 80.5], "Q2": [79.0, 79.2], "Q3": [None, 78.0]})
    times = times.apply(pd.to_timedelta, unit="s").assign(Abbreviation=["AAA", "BBB"])
    return pd.concat(cars, ignore_index=True), weather, results, times


def test_teammates_are_compared_on_the_same_lap_and_in_the_last_shared_part():
    (gap,) = teammate_gaps(*_pair(0.2, 0.5))
    (swapped,) = teammate_gaps(
        *_pair(0.5, 0.2, final={"Q1": [80.5, 80.0], "Q2": [79.2, 79.0], "Q3": [78.0, None]})
    )

    # Lap 1 and the last lap never count.
    assert (gap["first"], gap["second"], gap["race_laps"]) == ("AAA", "BBB", 12)
    assert (gap["race"], gap["qualifying"]) == (-0.3, -0.2)
    assert (swapped["race"], swapped["qualifying"]) == (0.3, 0.2)


@pytest.mark.parametrize("change", [{"laps": 9}, {"age_b": 6}])
def test_too_few_laps_alike_give_no_race_gap(change):
    (gap,) = teammate_gaps(*_pair(0.2, 0.5, **change))

    assert gap["race"] is None and gap["race_laps"] < 8
    assert gap["qualifying"] == -0.2


def test_any_two_drivers_are_compared_by_the_teammate_rule():
    laps, weather, *_ = _pair(0.2, 0.5)
    rival = laps[laps["Driver"] == "BBB"].assign(Driver="CCC", Team="U")
    rival["LapTime"] += pd.Timedelta(seconds=1)

    assert driver_gaps(pd.concat([laps, rival], ignore_index=True), weather) == {
        "AAA-BBB": -0.3,
        "AAA-CCC": -1.3,
        "BBB-CCC": -1.0,
    }
    # Too few laps driven alike: the pair is left out, not shown as level.
    assert driver_gaps(*_pair(0.2, 0.5, age_b=6)[:2]) == {}


def test_a_driver_missing_from_a_session_leaves_that_gap_empty():
    laps, weather, results, times = _pair(0.2, 0.5)
    (no_race,) = teammate_gaps(laps[laps["Driver"] == "AAA"], weather, results, times)
    (no_time,) = teammate_gaps(laps, weather, results, times.iloc[:1])

    assert (no_race["race"], no_race["race_laps"], no_race["qualifying"]) == (None, 0, -0.2)
    assert (no_time["race"], no_time["qualifying"]) == (-0.3, None)
    crawl = {"Q1": [80.0, 91.0], "Q2": [None, None], "Q3": [None, None]}
    assert teammate_gaps(*_pair(0.2, 0.5, final=crawl))[0]["qualifying"] is None
    assert teammate_gaps(laps, weather, results.iloc[:1], times) == []


def test_top_speed_is_the_best_reading_of_cars_that_set_a_real_lap():
    laps = pd.DataFrame(
        {
            "Driver": ["A", "A", "B", "C", "D", "E"],
            "Team": ["One", "One", "One", "Two", "Two", "Two"],
            "SpeedST": [300.0, 330.0, 326.0, 320.0, 250.0, 240.0],
        }
    )
    time, slow = pd.Timedelta(seconds=80), pd.Timedelta(seconds=90)
    results = pd.DataFrame(
        {
            "Abbreviation": ["A", "B", "C", "D", "E"],
            "Q1": [time, time, time, pd.NaT, slow],
            "Q2": pd.to_timedelta([None] * 5),
            "Q3": pd.to_timedelta([None] * 5),
        }
    )

    assert top_speed(laps, results) == {"One": 2.0, "Two": -6.0}
