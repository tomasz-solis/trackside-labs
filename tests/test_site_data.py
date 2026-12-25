"""Contract tests for the public site's data files."""

from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator
from pydantic import ValidationError

from src.pipeline import site_data
from src.pipeline.site_data import Car, build_race_page, build_site, json_schema, write_site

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


def _forecast(after, saved, order=("RUS", "VER"), race="Austrian Grand Prix", **extra):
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
            "grand_prix_race": {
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
    assert page.no_forecast_reason == "No forecast was saved before this race."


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


def test_teammates_and_speed_wait_for_race_six_and_a_stand_in_is_another_pair():
    def red_bull(count):
        races = [_race(number, f"R{number} Grand Prix") for number in range(1, count + 1)]
        races[-1]["teammates"][0]["first"] = "LAW"
        return build_site(races, [], NOW)["seasons/2026"].team_pace[1]

    team = red_bull(6)
    assert team.top_speed_middle.model_dump() == {"median": -0.5, "low": -3, "high": 2, "races": 6}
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


@pytest.mark.parametrize(("races", "outside"), [(6, 1), (8, 1), (9, 2), (12, 3), (23, 7)])
def test_the_range_holds_the_median_at_least_95_percent_of_the_time(races, outside):
    middle = site_data._middle({str(number): float(number) for number in range(1, races + 1)})

    assert (middle.low, middle.high) == (outside, races + 1 - outside)


def test_the_season_counts_only_favourites_named_in_time():
    late = _forecast("Q", "2026-09-26T07:12:00+00:00", race="Japanese Grand Prix")
    season = build_site([_race(3, "Japanese Grand Prix"), _race()], [IN_TIME, late], NOW)[
        "seasons/2026"
    ]

    assert (season.favourites_won, season.favourites_named) == (1, 1)
    assert [race.favourite for race in season.races] == [None, "RUS"]
    assert (season.wins, season.races[1].margin) == ({"RUS": 2}, 1.6)


def test_unknown_and_private_fields_are_refused_or_dropped(tmp_path):
    with pytest.raises(ValidationError):
        Car.model_validate({**_measured("RUS", 1), "skill_score": 0.9})
    write_site(build_site([_race()], [IN_TIME], NOW), tmp_path)
    text = "".join(path.read_text(encoding="utf-8") for path in tmp_path.rglob("*.json"))
    for name in ("confidence", "dnf_probability", "skill", "overtak", "brak", "learning"):
        assert name not in text


def test_pages_match_the_published_schema():
    schema = json_schema()
    for name, page in build_site([_race()], [IN_TIME], NOW).items():
        kind = "race" if name.startswith("races/") else "season"
        Draft202012Validator(schema[kind]).validate(page.model_dump(mode="json"))


def _check_manifest(out):
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    for entry in manifest["files"].values():
        assert hashlib.sha256((out / entry["path"]).read_bytes()).hexdigest() == entry["sha256"]
    return manifest


def test_a_second_run_with_nothing_new_changes_nothing(tmp_path):
    site = build_site([_race()], [IN_TIME], NOW)
    assert write_site(site, tmp_path) is True
    before = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}

    again = build_site([copy.deepcopy(_race())], [IN_TIME], datetime(2027, 1, 5, tzinfo=UTC))
    assert write_site(again, tmp_path) is False
    assert {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()} == before
    _check_manifest(tmp_path)


@pytest.mark.parametrize("dies_at", [1, 2, 3])
def test_a_killed_run_leaves_the_previous_site_whole(tmp_path, monkeypatch, dies_at):
    write_site(build_site([_race()], [], NOW), tmp_path)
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
        write_site(build_site([_race()], [IN_TIME], NOW), tmp_path)

    assert _check_manifest(tmp_path) == before


def test_the_site_folder_has_the_current_schema_and_sample_races():
    site = Path(__file__).resolve().parents[1] / "site"
    schema = json.loads((site / "schema.json").read_text(encoding="utf-8"))
    assert schema == json.loads(json.dumps(json_schema()))

    manifest = _check_manifest(site / "fixtures")
    assert manifest["schema_version"] == site_data.SCHEMA_VERSION
    for name, entry in manifest["files"].items():
        page = json.loads((site / "fixtures" / entry["path"]).read_text(encoding="utf-8"))
        kind = "race" if name.startswith("races/") else "season"
        Draft202012Validator(schema[kind]).validate(page)
