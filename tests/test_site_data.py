"""Contract tests for the public site's data files."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import threading
import traceback
from datetime import UTC, datetime, timedelta
from email import message_from_bytes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from jsonschema import Draft202012Validator
from pydantic import ValidationError
from scripts import export_site_data
from storage3.exceptions import StorageApiError

from src.persistence import artifact_store, site_bucket
from src.persistence.db import create_client
from src.pipeline import site_data
from src.pipeline.site_data import (
    Car,
    Folder,
    build_race_page,
    build_site,
    json_schema,
    pack_site,
    write_site,
)
from src.utils.prediction_logger import PredictionLogger

NOW = datetime(2026, 12, 24, tzinfo=UTC)
SESSIONS = {
    "FP1": "2026-06-26T11:30:00+00:00",
    "FP2": "2026-06-26T15:00:00+00:00",
    "FP3": "2026-06-27T10:30:00+00:00",
    "Q": "2026-06-27T14:00:00+00:00",
    "R": "2026-06-28T13:00:00+00:00",
}


def _measured(driver, position, **extra):
    return {
        "driver": driver,
        "name": driver.title(),
        "team": "RB",
        "position": position,
        "grid": position,
        "after_lap_1": position,
        "stops": 1,
        "finish": "finished",
        "laps_completed": 3,
        "line": "",
        "gaps": [0.0, 0.0, 0.0],
        "neutral_laps": [2],
        "pit_laps": [2],
        "tyres": [
            {"compound": "SOFT", "from_lap": 1, "to_lap": 2},
            {"compound": "HARD", "from_lap": 3, "to_lap": 3},
        ],
        **extra,
    }


def _race(number=8, name="Austrian Grand Prix", **extra):
    return {
        "year": 2026,
        "round": number,
        "race": name,
        "sessions": SESSIONS,
        "results": {
            "Q": [
                {"position": 1, "driver": "VER", "team": "Red Bull Racing"},
                {"position": 2, "driver": "RUS", "team": "Mercedes"},
            ]
        },
        "neutral_laps": [2],
        "team_pace": {"Mercedes": 0.0, "Red Bull Racing": 0.25 + number / 100},
        "qualifying_pace": {"Mercedes": 0.1, "Red Bull Racing": 0.0},
        "top_speed": {"Mercedes": 2.0, "Red Bull Racing": number - 4.0},
        "traits": {
            "Mercedes": {"slow": 1.0, "slow_pct": 1.234, "medium_pct": None},
            "Red Bull Racing": {"slow_pct": number / 10, "fast_pct": -1.0},
        },
        "teammates": [
            {
                "team": "Red Bull Racing",
                "first": "HAD",
                "second": "VER",
                "race": number / 10,
                "race_laps": 20,
                "qualifying": None if number == 1 else 0.2,
            }
        ],
        "winner": "RUS",
        "laps": 3,
        "red_flag": False,
        "cars": [
            _measured("RUS", 1, status="winner"),
            _measured(
                "VER",
                2,
                status="split",
                gap=1.6,
                opening=2.7,
                stops_s=0.1,
                racing=-1.2,
                added=0.0,
                headline=None,
            ),
        ],
        **extra,
    }


def _forecast(after, saved, order=("RUS", "VER"), race="Austrian Grand Prix", target="R", **extra):
    rows = [
        {
            "position": place,
            "driver": driver,
            "team": "Mercedes",
            "p5": 1,
            "p95": 6,
            "confidence": 50.0,
            "dnf_probability": 0.05,
            "podium_probability": 80.0,
        }
        for place, driver in enumerate(order, start=1)
    ]
    return {
        "metadata": {
            "year": 2026,
            "race_name": race,
            "session_name": after,
            "predicted_at": saved,
            "weather": "dry",
            "model_version": "3.0",
        },
        "targets": {
            {"R": "grand_prix_race", "Q": "main_qualifying"}[target]: {
                "predicted_order": rows,
                "result_mode": "PREDICTED",
                "eligible_at_save": True,
                **extra,
            }
        },
    }


IN_TIME = _forecast("Q", "2026-06-27T16:00:00+00:00")


def test_a_race_page_joins_result_forecast_and_account():
    page = build_race_page(_race(), [IN_TIME], NOW)

    assert (page.place, page.slug, page.state) == ("Austria", "2026-austria", "final")
    assert page.cars[1].split is not None and page.cars[1].split.racing == -1.2
    assert page.forecasts[0].places_missed == 0.0
    assert page.forecasts[0].range == "ninety_percent_of_simulations"
    assert page.results["Q"][0].team == "Red Bull"


@pytest.mark.parametrize(
    "saved",
    ["2026-06-28T13:00:00+00:00", "2026-09-26T07:12:00+00:00"],
    ids=["at the start", "months later, as Japan 2026"],
)
def test_a_forecast_saved_after_the_race_began_is_not_published(saved):
    page = build_race_page(_race(), [_forecast("Q", saved)], NOW)

    assert page.forecasts == []
    assert page.no_forecast_reason == "No prediction was saved before this race."


def test_a_known_result_is_never_published_as_a_forecast():
    page = build_race_page(
        _race(), [_forecast("Q", "2026-06-27T16:00:00+00:00", result_mode="ACTUAL")], NOW
    )

    assert page.forecasts == []


def test_the_newest_of_two_saves_wins_and_misses_are_in_places():
    older = _forecast("Q", "2026-06-27T15:30:00+00:00")
    newer = _forecast("Q", "2026-06-27T17:00:00+00:00", order=("VER", "RUS"))

    for saved in ([older, newer], [newer, older]):
        forecasts = build_race_page(_race(), saved, NOW).forecasts
        assert [(item.rows[0].driver, item.places_missed) for item in forecasts] == [("VER", 1.0)]


@pytest.mark.parametrize(
    ("now", "saved", "state"),
    [
        ("2026-06-25T12:00:00+00:00", ["PRE"], "fresh"),
        ("2026-06-25T12:00:00+00:00", [], "withheld"),
        ("2026-06-26T12:00:00+00:00", ["PRE"], "waiting"),
        ("2026-06-27T09:00:00+00:00", ["PRE"], "stale"),
        ("2026-06-27T19:00:00+00:00", ["PRE", "Q"], "fresh"),
        ("2026-06-28T14:00:00+00:00", ["Q"], "waiting"),
    ],
)
def test_a_page_says_how_current_its_forecast_is(now, saved, state):
    race = {key: _race()[key] for key in ("year", "round", "race", "sessions")}
    times = {"PRE": "2026-06-25T10:00:00+00:00", "Q": "2026-06-27T16:00:00+00:00"}
    page = build_race_page(
        race, [_forecast(after, times[after]) for after in saved], datetime.fromisoformat(now)
    )

    assert page.state == state
    assert ("before the race weekend" in page.state_reason) == (
        state == "fresh" and saved == ["PRE"]
    )
    assert page.winner is None and page.cars == []


def test_team_order_waits_for_race_five():
    def season(races):
        site = build_site([_race(number, f"R{number} Grand Prix") for number in races], [], NOW)
        return site["seasons/2026"]

    assert {team.median for team in season(range(1, 5)).team_pace} == {None}
    five = season(range(1, 6)).team_pace
    assert {len(team.qualifying) for team in five} == {5}
    assert [team.team for team in five] == ["Mercedes", "Red Bull"]
    assert five[1].low <= five[1].median <= five[1].high


def test_teammates_and_speeds_wait_for_race_six_and_a_stand_in_is_another_pair():
    def red_bull(count):
        races = [_race(number, f"R{number} Grand Prix") for number in range(1, count + 1)]
        races[-1]["teammates"][0]["first"] = "LAW"
        return build_site(races, [], NOW)["seasons/2026"].team_pace[1]

    team = red_bull(6)
    # Red Bull reached number - 4 km/h against 2 for Mercedes: slower by 5 km/h, then 4, to 0.
    assert team.top_speed_middle.model_dump() == {"median": 2.5, "low": 0, "high": 5, "races": 6}
    slow = team.corners.slow
    assert slow.by_round == {"1": 1.13, "2": 1.03, "3": 0.93, "4": 0.83, "5": 0.73, "6": 0.63}
    assert (slow.middle.median, red_bull(5).corners.slow.middle) == (0.88, None)
    assert team.corners.medium.model_dump() == {"by_round": {}, "middle": None}
    main, stand_in = team.pairs
    assert (main.first, main.rounds, main.race_middle) == ("HAD", [1, 2, 3, 4, 5], None)
    assert (stand_in.first, stand_in.rounds) == ("LAW", [6])
    # The first race has no qualifying gap, so qualifying has a middle one race later.
    main = red_bull(7).pairs[0]
    assert (main.race_middle.median, main.race_middle.low, main.race_middle.high) == (
        0.35,
        0.1,
        0.6,
    )
    assert main.qualifying_middle is None


def test_the_drivers_page_holds_seats_laps_and_race_gaps():
    split = {"gap": 0.2, "slow": 0.3, "straights": -0.1}
    first = _race(1, "Austrian Grand Prix", driver_gaps={"RUS-VER": -0.1})
    second = _race(2, "Dutch Grand Prix", qualifying_parts={"Q1": {"VER": split}})
    first["cars"][1]["team"] = "Red Bull Racing"
    page = build_site([second, first], [], NOW)["drivers/2026"]

    seats = [(seat.driver, seat.team, seat.rounds) for seat in page.seats]
    assert seats == [
        ("RUS", "Racing Bulls", [1, 2]),
        ("VER", "Racing Bulls", [2]),
        ("VER", "Red Bull", [1]),
    ]
    assert page.race == {"RUS-VER": {"1": -0.1}}
    # Austria's laps were not split, so that race is absent and not zero.
    assert list(page.qualifying) == ["2"]
    lap = page.qualifying["2"]["Q1"]["VER"]
    assert (lap.gap, lap.slow, lap.medium, lap.straights) == (0.2, 0.3, None, -0.1)


@pytest.mark.parametrize(("races", "outside"), [(6, 1), (8, 1), (9, 2), (12, 3), (23, 7)])
def test_the_range_holds_the_median_at_least_95_percent_of_the_time(races, outside):
    middle = site_data._middle({str(number): float(number) for number in range(1, races + 1)})

    assert (middle.low, middle.high) == (outside, races + 1 - outside)


def test_the_season_counts_only_favourites_named_before_the_race():
    late = _forecast("Q", "2026-09-26T07:12:00+00:00", race="Japanese Grand Prix")
    season = build_site([_race(3, "Japanese Grand Prix"), _race()], [IN_TIME, late], NOW)[
        "seasons/2026"
    ]

    assert (season.favourites_won, season.favourites_named) == (1, 1)
    assert [race.favourite for race in season.races] == [None, "RUS"]
    assert (season.wins, season.races[1].margin) == ({"RUS": 2}, 1.6)


def test_points_add_up_by_round_and_ties_go_to_the_better_result():
    def car(place, driver, team):
        return {"position": place, "driver": driver, "team": team}

    def cars(*rows):
        return [{**_measured("RUS", 1, status="winner"), **car(*row)} for row in rows]

    first = _race(1, "Australian Grand Prix")
    first["cars"] = cars((1, "RUS", "Mercedes"), (2, "VER", "Red Bull Racing"), (11, "ALO", "Audi"))
    second = _race(2, "Chinese Grand Prix")
    second["cars"] = cars(
        (1, "VER", "Red Bull Racing"), (2, "RUS", "Mercedes"), (10, "BOT", "Audi")
    )
    second["results"]["SPRINT"] = [car(8, "ALO", "Audi"), car(9, "BOT", "Audi")]
    season = build_site([first, second], [], NOW)["seasons/2026"]

    drivers = [(one.name, one.wins, one.points) for one in season.driver_points]
    assert drivers == [
        ("RUS", 1, {"1": 25, "2": 43}),
        ("VER", 1, {"1": 18, "2": 43}),
        ("BOT", 0, {"1": 0, "2": 1}),
        ("ALO", 0, {"1": 0, "2": 1}),
    ]
    assert [(one.name, one.points["2"]) for one in season.team_points][-1] == ("Audi", 2)


def _order(*drivers):
    return [
        {"position": place, "driver": driver, "team": "Mercedes"}
        for place, driver in enumerate(drivers, start=1)
    ]


def test_our_last_forecast_is_scored_beside_guesses_made_as_the_session_starts():
    sprint_weekend = {
        **{code: SESSIONS[code] for code in ("FP1", "Q", "R")},
        "SQ": "2026-06-26T15:00:00+00:00",
        "SPRINT": "2026-06-27T10:30:00+00:00",
    }
    first = _race(7, "Italian Grand Prix", results={"Q": _order("RUS", "VER")})
    second = _race(
        sessions=sprint_weekend,
        results={
            "SQ": _order("NEW", "VER", "RUS"),
            "SPRINT": _order("VER", "RUS"),
            "Q": _order("VER", "RUS"),
        },
    )
    second["cars"][1]["finish"] = "retired"
    second["cars"][0]["tyres"] = [{"compound": "WET", "from_lap": 1, "to_lap": 3}]
    second["qualifying_events"] = {"red_flag": True, "wet_cars": 7, "no_time": ["RUS"]}
    race_forecast = _forecast("Q", "2026-06-27T16:00:00+00:00", order=("NEW", "RUS", "VER"))
    rows = race_forecast["targets"]["grand_prix_race"]
    early = _forecast("PRE", "2026-06-25T16:00:00+00:00", order=("VER", "RUS"))
    early["targets"]["main_qualifying"] = early["targets"]["grand_prix_race"]
    season = build_site([first, second], [race_forecast, early], NOW)["seasons/2026"]

    # NEW is not in the race result; each guess puts them last, so nobody else is pushed down.
    assert rows["predicted_order"][0]["driver"] == "NEW"
    race = season.race_accuracy
    assert (race.ours, race.qualifying_order) == ({"8": 1.0}, {"8": 1.0})
    # The sprint had VER ahead; the average with the race before it is level, so ours decides.
    assert (race.last_one, race.last_five) == ({"8": 1.0}, {"8": 0.0})
    assert race.by_checkpoint == {"PRE": {"8": 1.0}, "Q": {"8": 1.0}}
    # RUS was second in our order and won; VER, last in it, retired from second.
    scored = race.forecasts["8"]
    assert [(miss.driver, miss.predicted, miss.position) for miss in scored.misses] == [
        ("RUS", 2, 1)
    ]
    assert [(out.driver, out.predicted, out.position, out.finish) for out in scored.out] == [
        ("VER", 3, 2, "retired")
    ]
    assert (scored.out_percent, scored.model_version, scored.after) == (50, "3.0", "Q")
    # What happened in the race, not in qualifying.
    assert (scored.neutral_laps, scored.red_flag, scored.wet_cars, scored.no_time) == (
        1,
        False,
        1,
        [],
    )

    # Ours was made before sprint qualifying; the guess already knows that VER beat RUS there.
    qualifying = season.qualifying_accuracy
    assert (qualifying.ours, qualifying.last_one) == ({"8": 0.0}, {"8": 0.0})
    # Sprint qualifying stands in for the last practice. VER retired from the race, not from here.
    assert (qualifying.last_practice, race.last_practice) == ({"8": 0.0}, {})
    scored = qualifying.forecasts["8"]
    assert (scored.after, scored.misses, scored.out, scored.out_percent) == ("PRE", [], [], None)
    assert (scored.neutral_laps, scored.red_flag, scored.wet_cars) == (None, True, 7)
    assert (scored.no_time, qualifying.qualifying_order) == (["RUS"], {})
    assert season.races[1].fastest_in_qualifying == "VER"
    assert [race.sprint for race in season.races] == [False, True]


def test_a_race_forecast_from_before_qualifying_counts_when_no_later_one_was_saved():
    early = _forecast("FP1", "2026-06-26T13:00:00+00:00", order=("VER", "RUS"))
    season = build_site([_race(results={"Q": _order("RUS", "VER")})], [early], NOW)["seasons/2026"]

    accuracy = season.race_accuracy
    assert (accuracy.ours, accuracy.qualifying_order) == ({"8": 1.0}, {"8": 0.0})
    assert accuracy.forecasts["8"].after == "FP1"
    assert (season.races[0].favourite, season.favourites_won, season.favourites_named) == (
        "VER",
        0,
        1,
    )


def test_a_qualifying_miss_says_where_the_last_practice_had_the_driver():
    early = _forecast("FP3", "2026-06-27T13:00:00+00:00", order=("VER", "RUS"), target="Q")
    race = _race(results={"Q": _order("RUS", "VER")}, practice_order=["RUS", "NEW", "VER"])
    accuracy = build_site([race], [early], NOW)["seasons/2026"].qualifying_accuracy

    assert (accuracy.ours, accuracy.last_practice) == ({"8": 1.0}, {"8": 0.0})
    misses = accuracy.forecasts["8"].misses
    assert [(miss.driver, miss.practice) for miss in misses] == [("VER", 3), ("RUS", 1)]


def test_a_race_with_only_a_rebuilt_forecast_says_why_it_is_not_scored():
    rebuilt = _forecast("Q", "2026-07-12T16:00:00+00:00")
    rebuilt["metadata"]["source"] = "checkpoint_reconstruction"
    (race,) = build_site([_race()], [rebuilt], NOW)["seasons/2026"].races

    assert race.no_forecast_reason.startswith("Only a prediction rebuilt after the race is left.")
    (other,) = build_site([_race(name="Italian Grand Prix")], [rebuilt], NOW)["seasons/2026"].races
    assert other.no_forecast_reason == "No prediction was saved before this race."


def test_every_recovered_forecast_was_made_before_the_sessions_it_scores():
    root = Path(__file__).resolve().parents[1] / "data" / "processed"
    races = [
        json.loads(path.read_text("utf-8")) for path in (root / "race_accounts").glob("*.json")
    ]
    recovered = [
        json.loads(path.read_text("utf-8"))
        for path in (root / "recovered_forecasts").glob("*.json")
    ]
    assert recovered
    for forecast in recovered:
        (race,) = [race for race in races if race["race"] == forecast["metadata"]["race_name"]]
        page = build_race_page(race, [forecast], NOW)
        assert {row.session for row in page.forecasts} == {*race["results"], "R"}


def test_unknown_and_private_fields_are_refused_or_dropped(tmp_path):
    with pytest.raises(ValidationError):
        Car.model_validate({**_measured("RUS", 1), "skill_score": 0.9})
    write_site(pack_site(build_site([_race()], [IN_TIME], NOW)), Folder(tmp_path))
    text = "".join(path.read_text(encoding="utf-8") for path in tmp_path.rglob("*.json"))
    for name in ("confidence", "dnf_probability", "skill", "overtak", "brak", "learning"):
        assert name not in text


def test_pages_match_the_published_schema():
    schema = json_schema()
    for name, page in build_site([_race()], [IN_TIME], NOW).items():
        kind = {"races": "race", "seasons": "season", "drivers": "drivers"}[name.split("/")[0]]
        Draft202012Validator(schema[kind]).validate(page.model_dump(mode="json"))


def _check_manifest(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"].values():
        assert hashlib.sha256((out / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    return manifest


def test_a_second_run_with_nothing_new_changes_nothing(tmp_path):
    site = build_site([_race()], [IN_TIME], NOW)
    assert write_site(pack_site(site), Folder(tmp_path)) is True
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    again = build_site([copy.deepcopy(_race())], [IN_TIME], datetime(2027, 1, 5, tzinfo=UTC))
    assert write_site(pack_site(again), Folder(tmp_path)) is False
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    _check_manifest(tmp_path)


@pytest.mark.parametrize("dies_at", [1, 2, 3])
def test_a_killed_run_leaves_the_previous_site_whole(tmp_path, monkeypatch, dies_at):
    write_site(pack_site(build_site([_race()], [], NOW)), Folder(tmp_path))
    before = _check_manifest(tmp_path)
    calls = 0

    def dying_replace(source, target):
        nonlocal calls
        calls += 1
        if calls == dies_at:
            raise KeyboardInterrupt
        os.rename(source, target)

    monkeypatch.setattr(site_data.os, "replace", dying_replace)
    with pytest.raises(KeyboardInterrupt):
        write_site(pack_site(build_site([_race()], [IN_TIME], NOW)), Folder(tmp_path))

    assert _check_manifest(tmp_path) == before


def test_the_site_folder_has_the_current_schema_and_sample_races():
    site = Path(__file__).resolve().parents[1] / "site"
    schema = json.loads((site / "schema.json").read_text(encoding="utf-8"))
    assert schema == json.loads(json.dumps(json_schema()))

    manifest = _check_manifest(site / "fixtures")
    assert manifest["schema_version"] == site_data.SCHEMA_VERSION
    for name, entry in manifest["files"].items():
        page = json.loads((site / "fixtures" / entry["path"]).read_text(encoding="utf-8"))
        kind = {"races": "race", "seasons": "season", "drivers": "drivers"}[name.split("/")[0]]
        Draft202012Validator(schema[kind]).validate(page)


NEXT = {
    "year": 2027,
    "round": 1,
    "race": "Bahrain Grand Prix",
    "sessions": {
        "FP1": "2027-03-12T11:30:00+00:00",
        "SQ": "2027-03-12T15:30:00+00:00",
        "SPRINT": "2027-03-13T12:00:00+00:00",
        "Q": "2027-03-13T16:00:00+00:00",
        "R": "2027-03-14T15:00:00+00:00",
    },
}


def test_the_next_race_has_a_page_and_is_counted_nowhere():
    march = datetime(2027, 3, 10, tzinfo=UTC)
    forecast = _forecast("PRE", "2027-03-09T10:00:00+00:00", race=NEXT["race"])
    forecast["metadata"]["year"] = 2027
    first = {**_race(1, "Australian Grand Prix"), "year": 2027}
    site = build_site([first, {**NEXT, "round": 2}], [forecast], march)

    page = site["races/2027-bahrain"]
    assert (page.state, page.winner, len(page.forecasts)) == ("fresh", None, 1)
    season = site["seasons/2027"]
    assert [race.slug for race in season.races] == ["2027-australia"]
    assert [(race.slug, race.favourite) for race in season.upcoming] == [("2027-bahrain", "RUS")]
    assert season.favourites_named == 0

    early = build_site([NEXT], [], march)
    assert early["seasons/2027"].races == []
    assert early["races/2027-bahrain"].no_forecast_reason == "No prediction has been saved yet."


@pytest.fixture
def export(tmp_path, monkeypatch):
    """Run the export script on race files and forecasts given as they are."""
    folders = {name: tmp_path / name for name in ("races", "out", "recovered")}
    monkeypatch.setattr(export_site_data, "RECOVERED", folders["recovered"])
    monkeypatch.setattr(export_site_data, "committed_path", lambda year: tmp_path / "none")

    def run(races, forecasts, *more, years=("2026", "2027"), to=("--out", str(folders["out"]))):
        shutil.rmtree(folders["races"], ignore_errors=True)
        folders["races"].mkdir()
        for race in races:
            path = folders["races"] / f"{race['year']}_{race['round']:02d}.json"
            path.write_text(json.dumps(race), encoding="utf-8")
        source = []
        if forecasts is not None:
            source = ["--predictions", str(tmp_path / "saved.json")]
            (tmp_path / "saved.json").write_text(json.dumps(forecasts), encoding="utf-8")
        given = ["--year", *years, "--races", str(folders["races"]), *to]
        return export_site_data.main([*given, *source, *more])

    return run, folders["out"]


@pytest.mark.parametrize("raced", [0, 1, 5])
def test_two_seasons_share_one_site_and_the_old_one_stays_as_it_was(export, raced):
    run, out = export
    assert run([_race()], [IN_TIME]) == 0
    before = _check_manifest(out)["files"]

    new = [
        {**_race(number, f"R{number} Grand Prix"), "year": 2027} for number in range(1, raced + 1)
    ]
    assert run([_race(), *new, {**NEXT, "round": raced + 1}], [IN_TIME]) == 0

    after = _check_manifest(out)["files"]
    assert {name: after[name] for name in before} == before
    assert len([name for name in after if name.startswith("races/2027")]) == raced + 1


def _without(race, key, value):
    return {**race, "cars": [{**car, key: value} for car in race["cars"]]}


@pytest.mark.parametrize(
    ("races", "forecasts", "lost"),
    [
        ([_race()], [], "Austria 2026, predictions: 1 before, 0 now"),
        ([_without(_race(), "gaps", [0.0, None, None])], [IN_TIME], "laps: 6 before, 2 now"),
        ([{**_race(), "results": {}}], [IN_TIME], "session results: 2 before, 1 now"),
        ([{**NEXT, "round": 1}], [IN_TIME], "Austria 2026, cars: 2 before, 0 now"),
    ],
    ids=["store empty", "fewer laps", "no qualifying", "a season gone"],
)
def test_an_export_that_loses_data_keeps_the_last_site(export, caplog, races, forecasts, lost):
    run, out = export
    assert run([_race()], [IN_TIME]) == 0
    before = _check_manifest(out)

    assert run(races, forecasts) == 1
    assert _check_manifest(out) == before
    assert lost in caplog.text

    assert run(races, forecasts, "--force") == 0
    assert _check_manifest(out) != before


def test_an_export_loses_nothing_when_qualifying_laps_stay_split(export):
    run, out = export
    lap = {"gap": 0.0, "slow": 0.0, "straights": 0.0}
    split = {**_race(), "qualifying_parts": {"Q1": {"RUS": lap, "VER": lap}}}
    assert run([split], [IN_TIME]) == 0
    before = _check_manifest(out)
    split["qualifying_parts"] = {"Q1": {"RUS": lap, "VER": {"gap": 0.0}}}

    assert run([split], [IN_TIME]) == 1
    assert _check_manifest(out) == before


def test_an_export_keeps_the_shape_of_a_track(export):
    run, out = export
    share = {"slow": 60.0, "medium": 10.0, "fast": 10.0, "straights": 20.0}
    pedals = {"braking": 28.0, "full_throttle": 36.0, "top_speed": 287}
    shape = {**share, **pedals, "corners": {"slow": 13, "medium": 3, "fast": 3}}
    assert run([{**_race(), "track": shape}], [IN_TIME]) == 0
    before = _check_manifest(out)
    season = next(json.loads(one.read_text("utf-8")) for one in (out / "seasons").glob("*.json"))
    assert season["races"][0]["track"] == shape

    assert season["races"][0]["wet_qualifying"] is False

    # A race measured again without it would drop the track from the site.
    assert run([{**_race(), "track": None}], [IN_TIME]) == 1
    assert _check_manifest(out) == before


def test_a_store_that_is_down_stops_the_export(export, monkeypatch):
    run, out = export
    assert run([_race()], [IN_TIME]) == 0
    before = _check_manifest(out)
    monkeypatch.setattr(artifact_store, "should_read_db_first", lambda: True)

    def _down(*_args):
        raise RuntimeError("store is down")

    monkeypatch.setattr(artifact_store.ArtifactStore, "_list_db", _down)
    # The same call without `strict` falls back to local files, which is right for the live app.
    assert isinstance(PredictionLogger().get_all_predictions(2026), list)
    with pytest.raises(RuntimeError, match="store is down"):
        run([_race()], None, "--force")
    assert _check_manifest(out) == before


def test_races_and_corner_speeds_of_the_hourly_run_reach_the_site(export, monkeypatch):
    run, out = export
    measured = _race()
    number = measured["round"]
    assert run([{**NEXT, "year": 2026, "round": number}], [IN_TIME]) == 0
    speeds = measured.pop("traits")
    older = {**measured, "cars": measured["cars"][:1]}
    monkeypatch.setattr(export_site_data, "should_read_db_first", lambda: True)
    monkeypatch.setattr(
        export_site_data,
        "ArtifactStore",
        lambda: SimpleNamespace(
            list_artifacts=lambda *_args, **_more: [
                {"version": 2, "data": measured},
                {"version": 1, "data": older},
            ]
        ),
    )
    monkeypatch.setattr(
        export_site_data,
        "load_car_track_traits",
        lambda _year: {"races": {measured["race"]: {"traits": speeds}}},
    )
    folder = out.parent / "races"

    # A file with only the times of the race gives way to the measured race.
    (stored,) = export_site_data.read_races(2026, folder)
    assert (len(stored["cars"]), stored["traits"]) == (2, speeds)

    # A measured file is the committed record, so it wins.
    (folder / f"2026_{number:02d}.json").write_text(json.dumps(older), encoding="utf-8")
    (filed,) = export_site_data.read_races(2026, folder)
    assert len(filed["cars"]) == 1


HOOK = "https://host.example/hooks/secret-1234"
STORAGE = "/storage/v1/object/"


class _Bucket(BaseHTTPRequestHandler):
    """Answers the Supabase library the way its storage service does, from a dict."""

    files: dict[str, bytes]
    uploads: list[str]
    down_after: float

    def log_message(self, *_args):
        """Keep the test output clean."""

    def _answer(self, code, content):
        self.send_response(code)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _refuse(self, status, message):
        # Supabase sends 400 for a missing file and puts the real code in the body.
        body = {"statusCode": status, "error": message, "message": message}
        self._answer(500 if status == "500" else 400, json.dumps(body).encode())

    def do_GET(self):  # noqa: N802 - the name http.server calls
        path, _, query = self.path.removeprefix(STORAGE + "site/").partition("?")
        assert query.startswith("cacheNonce=")
        if self.down_after < 0:
            self._refuse("500", "Internal")
        elif path in self.files:
            self._answer(200, self.files[path])
        else:
            self._refuse("404", "Object not found")

    def do_POST(self):  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        path = self.path.removeprefix(STORAGE + "site/")
        assert self.headers["Authorization"] == "Bearer service-key"
        if len(self.uploads) >= self.down_after:
            self._refuse("500", "Internal")
            return
        form = f"Content-Type: {self.headers['Content-Type']}\r\n\r\n".encode() + body
        (part,) = [one for one in message_from_bytes(form).get_payload() if one.get_filename()]
        assert part.get_content_type() == "application/json"
        assert self.headers["Cache-Control"] == ("max-age=31536000" if "/" in path else "max-age=0")
        assert self.headers["X-Upsert"] == "true"
        self.uploads.append(path)
        self.files[path] = part.get_payload(decode=True)
        self._answer(200, json.dumps({"Key": f"site/{path}", "Id": "1"}).encode())


@pytest.fixture
def publish(export, monkeypatch):
    """Run ``--publish`` against a bucket and a deploy hook on this computer."""
    run, _out = export
    bucket = type("Bucket", (_Bucket,), {"files": {}, "uploads": [], "down_after": math.inf})
    server = ThreadingHTTPServer(("127.0.0.1", 0), bucket)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = create_client(f"http://127.0.0.1:{server.server_port}", "service-key")
    monkeypatch.setattr(site_bucket, "get_supabase_client", lambda: client)
    monkeypatch.setenv("SITE_BUCKET", "site")
    monkeypatch.setenv("SITE_DEPLOY_HOOK", HOOK)
    host = SimpleNamespace(status=200, calls=0, shows=None, shows_status=200)

    def _post(url, *, timeout, allow_redirects):
        assert (url, allow_redirects) == (HOOK, False)
        assert timeout
        host.calls += 1
        if host.status is None:
            raise requests.ConnectionError(f"cannot reach {url}")
        return SimpleNamespace(status_code=host.status)

    def _get(url, *, params, timeout):
        assert url.startswith("https://") and params and timeout
        if host.shows is None:
            raise requests.ConnectionError("no site")
        return SimpleNamespace(status_code=host.shows_status, content=host.shows)

    monkeypatch.setattr(export_site_data.requests, "post", _post)
    monkeypatch.setattr(export_site_data.requests, "get", _get)
    yield lambda *given, **more: run(*given, to=("--publish",), **more), bucket, host
    server.shutdown()
    server.server_close()


def _pages(files):
    """Check a bucket the way the site's download does and return what its manifest names."""
    entries = json.loads(files["manifest.json"])["files"]
    for entry in entries.values():
        assert hashlib.sha256(files[entry["path"]]).hexdigest() == entry["sha256"]
    return entries


def test_publishing_uploads_what_changed_and_asks_for_one_build(publish):
    run, bucket, host = publish
    assert run([_race()], []) == 0
    first = _pages(bucket.files)
    assert bucket.uploads[-2:] == ["manifest.json", "asked.json"]
    assert sorted(bucket.uploads[:-2]) == sorted(one["path"] for one in first.values())
    assert host.calls == 1

    bucket.uploads.clear()
    assert run([_race()], []) == 0
    assert (bucket.uploads, host.calls) == ([], 1)

    assert run([_race()], [IN_TIME]) == 0
    second = _pages(bucket.files)
    new = [one["path"] for name, one in second.items() if one != first[name]]
    assert sorted(bucket.uploads[:-2]) == sorted(new)
    assert bucket.uploads[-2:] == ["manifest.json", "asked.json"]
    assert 0 < len(new) < len(second)
    assert host.calls == 2


def test_publishing_saves_the_scores_of_the_other_models(publish, monkeypatch):
    run, bucket, host = publish
    saved = {}
    monkeypatch.setattr(
        export_site_data.RuntimeStateStore,
        "upsert_many",
        lambda _self, space, tables: saved.update({space: tables}),
    )
    assert run([_race()], [IN_TIME]) == 0
    assert saved["contender_scores"]["2026"] == {"year": 2026, "last_race": "", "rows": []}

    def fail(*_args):
        raise KeyError("targets")

    # The site still goes out, and the run says that something failed.
    saved.clear()
    bucket.files.clear()
    monkeypatch.setattr(export_site_data.contender_scores, "score_contenders", fail)
    assert run([_race()], [IN_TIME]) == 1
    assert "manifest.json" in bucket.files and host.calls == 2
    assert saved == {"contender_scores": {}}


@pytest.mark.parametrize("uploads", [0, 1, 2])
def test_an_upload_cut_short_leaves_the_last_site_whole(publish, uploads):
    run, bucket, host = publish
    assert run([_race()], []) == 0
    before = _pages(bucket.files)
    bucket.uploads.clear()

    bucket.down_after = uploads
    with pytest.raises(StorageApiError):
        run([_race()], [IN_TIME])
    assert len(bucket.uploads) == uploads
    assert _pages(bucket.files) == before
    assert host.calls == 1

    bucket.down_after = math.inf
    assert run([_race()], [IN_TIME]) == 0
    assert _pages(bucket.files) != before
    assert host.calls == 2


@pytest.mark.parametrize("status", [None, 302, 500])
def test_a_deploy_hook_that_fails_is_asked_again_and_never_named(publish, status, caplog):
    run, _bucket, host = publish
    host.status = status
    with pytest.raises(RuntimeError, match="deploy hook") as failed:
        run([_race()], [])
    assert "secret" not in "".join(traceback.format_exception(failed.value)) + caplog.text

    host.status = 200
    assert run([_race()], []) == 0
    assert run([_race()], []) == 0
    assert host.calls == 2


def test_a_build_that_never_reached_the_site_is_asked_for_again(publish):
    """A failed build at the host used to go unseen: the hourly run was green and the site old."""
    run, bucket, host = publish
    assert run([_race()], []) == 0
    assert run([_race()], []) == 0  # Just asked: the build may still be running.

    def an_hour_later():
        asked = json.loads(bucket.files["asked.json"])
        asked["asked_at"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
        bucket.files["asked.json"] = json.dumps(asked).encode()

    for calls, shows in ((2, b"the data before"), (3, None)):
        an_hour_later()
        host.shows = shows
        with pytest.raises(RuntimeError, match="does not show the last data"):
            run([_race()], [])
        assert host.calls == calls

    an_hour_later()
    host.shows = bucket.files["manifest.json"]
    assert run([_race()], []) == 0
    assert host.calls == 3


@pytest.mark.parametrize(
    ("status", "refused"), [(401, True), (403, True), (429, True), (500, False)]
)
def test_a_site_that_turns_the_job_away_is_not_taken_for_an_old_one(
    publish, status, refused, caplog
):
    """On 2026-12-31 the job failed and asked for a build while the site was up to date."""
    run, bucket, host = publish
    assert run([_race()], []) == 0
    asked = json.loads(bucket.files["asked.json"])
    asked["asked_at"] = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    bucket.files["asked.json"] = json.dumps(asked).encode()
    host.shows, host.shows_status = b"<html>", status
    if refused:
        assert run([_race()], []) == 0
        assert "Could not check the public site" in caplog.text
    else:
        with pytest.raises(RuntimeError, match="does not show the last data"):
            run([_race()], [])
    assert str(status) in caplog.text
    assert host.calls == (1 if refused else 2)


def test_a_bucket_that_is_down_is_not_taken_for_an_empty_one(publish):
    run, bucket, host = publish
    assert run([_race()], [IN_TIME]) == 0
    before = dict(bucket.files)
    bucket.down_after = -1
    with pytest.raises(StorageApiError):
        run([_race()], [])
    assert (bucket.files, host.calls) == (before, 1)


def test_publishing_never_loses_data_and_repairs_a_missing_page(publish, caplog):
    run, bucket, host = publish
    assert run([_race()], [IN_TIME]) == 0
    before = dict(bucket.files)
    assert run([_race()], []) == 1
    assert "predictions: 1 before, 0 now" in caplog.text
    assert (bucket.files, host.calls) == (before, 1)

    gone = next(path for path in before if path.startswith("races/"))
    del bucket.files[gone]
    with pytest.raises(RuntimeError, match="which is gone"):
        run([_race()], [])
    assert run([_race()], [IN_TIME], "--force") == 0
    assert bucket.files == before


@pytest.mark.parametrize(
    ("name", "value"),
    [("SITE_BUCKET", ""), ("SITE_DEPLOY_HOOK", ""), ("SITE_DEPLOY_HOOK", "http://host/secret")],
)
def test_nothing_is_published_without_both_settings(publish, monkeypatch, caplog, name, value):
    run, bucket, host = publish
    monkeypatch.setenv(name, value)
    assert run([_race()], []) == 2
    assert (bucket.files, host.calls) == ({}, 0)
    assert "SITE_DEPLOY_HOOK" in caplog.text
    assert "secret" not in caplog.text


def test_a_corner_speed_that_is_not_a_number_is_left_out():
    race = _race()
    race["traits"]["Mercedes"]["slow_pct"] = float("nan")
    page = build_race_page(race, [], NOW)
    assert page.corners["slow"] == {"Red Bull": 0.0}
