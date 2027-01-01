"""How the models beside the live one are scored, and when one passes the rule."""

from datetime import UTC, datetime, timedelta

import pytest

from src.pipeline.contender_scores import _verdict, score_contenders

NOW = datetime(2027, 12, 31, tzinfo=UTC)
DRIVERS = ("RUS", "VER", "NOR")
SATURDAY = datetime(2027, 3, 13, tzinfo=UTC)


def _rows(order):
    return [{"position": n, "driver": d, "team": "Mercedes"} for n, d in enumerate(order, 1)]


def _race(number, result=DRIVERS, run=True):
    day = SATURDAY + timedelta(weeks=number)
    sessions = {"FP1": -28, "FP2": -24, "FP3": -4, "Q": 0, "R": 24}
    return {
        "year": 2027,
        "round": number,
        "race": f"Race {number} Grand Prix",
        "sessions": {code: (day + timedelta(hours=h)).isoformat() for code, h in sessions.items()},
        "results": {"Q": _rows(result)} if run else {},
        # Only the places of the cars matter here.
        "cars": [_car(row) for row in _rows(result)] if run else [],
    }


def _car(row):
    return {
        **row,
        "name": row["driver"],
        "grid": row["position"],
        "after_lap_1": row["position"],
        "stops": 0,
        "finish": "finished",
        "laps_completed": 1,
        "line": "",
        "gaps": [0.0],
        "neutral_laps": [],
        "pit_laps": [],
        "tyres": [{"compound": "SOFT", "from_lap": 1, "to_lap": 1}],
        "status": "winner" if row["position"] == 1 else "split",
        **dict.fromkeys(("opening", "stops_s", "racing", "added"), 0.0),
    }


def _saved(number, live, other, after="FP3", hours=-2, target="main_qualifying"):
    return {
        "metadata": {
            "year": 2027,
            "race_name": f"Race {number} Grand Prix",
            "session_name": after,
            "predicted_at": (SATURDAY + timedelta(weeks=number, hours=hours)).isoformat(),
        },
        "targets": {
            target: {
                "predicted_order": _rows(live),
                "result_mode": "PREDICTED",
                "eligible_at_save": True,
            }
        },
        "challengers": {
            "recent_mix": {"targets": {target: {"predicted_order": _rows(other)}} if other else {}}
        },
    }


WRONG = ("VER", "RUS", "NOR")


def test_both_models_are_scored_on_the_same_races():
    table = score_contenders(
        [_race(1), _race(2), _race(3, run=False)],
        [_saved(1, WRONG, DRIVERS), _saved(2, DRIVERS, DRIVERS), _saved(3, WRONG, DRIVERS)],
        NOW,
    )
    (row,) = table["rows"]
    assert (table["year"], table["last_race"]) == (2027, "Race 2 Grand Prix")
    assert (row["session"], row["model"], row["races"]) == ("Qualifying", "recent_mix", 2)
    assert (row["live"], row["contender"], row["difference"]) == (0.33, 0.0, -0.33)
    assert row["verdict"] == "Too early: 2 of 10 races"


def test_only_the_last_forecast_from_practice_counts_and_only_when_both_made_it():
    early = _saved(1, DRIVERS, WRONG, after="FP1", hours=-26)
    assert score_contenders([_race(1)], [early, _saved(1, WRONG, DRIVERS)], NOW)["rows"][0][
        "difference"
    ] == pytest.approx(-0.67, abs=0.01)
    # The other model failed after the last practice, so its older forecast is not used instead.
    assert score_contenders([_race(1)], [early, _saved(1, WRONG, ())], NOW)["rows"] == []
    # Made once qualifying had begun, or with the grid known.
    assert score_contenders([_race(1)], [_saved(1, WRONG, DRIVERS, hours=1)], NOW)["rows"] == []
    grid_known = _saved(1, WRONG, DRIVERS, after="Q", hours=2, target="grand_prix_race")
    assert score_contenders([_race(1)], [grid_known], NOW)["rows"] == []


def test_a_season_without_results_has_no_rows():
    table = score_contenders([_race(1, run=False)], [_saved(1, WRONG, DRIVERS)], NOW)
    assert table == {"year": 0, "last_race": "", "rows": []}


@pytest.mark.parametrize(
    ("year", "changes", "words"),
    [
        (2027, {}, "Passes the rule"),
        (2027, {"races": 9}, "Too early: 9 of 10"),
        (2027, {"high": 0.0}, "Could be chance"),
        (2027, {"low": 0.01, "high": 0.2}, "Too much to be chance"),
        (2027, {"far": 5}, "more misses of 10 places"),
        (2026, {}, "Not counted"),
    ],
)
def test_the_rule_for_a_swap(year, changes, words):
    row = {"races": 10, "low": -0.3, "high": -0.01, "live_far": 4, "far": 4, **changes}
    assert words in _verdict(year, row)
