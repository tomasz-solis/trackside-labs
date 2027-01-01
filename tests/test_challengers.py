"""Tests for the challenger slot: registry, isolation, storage and scoring."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.models import challengers
from src.models.challengers import (
    ChallengerSpec,
    challenger_prediction_view,
    enabled_challengers,
    run_challengers,
)
from src.utils.prediction_metrics import PredictionMetrics

ORDER_MAP = {"australian grand prix": 0, "chinese grand prix": 1, "japanese grand prix": 2}


@pytest.fixture(autouse=True)
def fixed_calendar(monkeypatch):
    """Calendar order without touching FastF1."""
    monkeypatch.setattr(challengers, "_calendar_order_map", lambda year: ORDER_MAP)


def _rows(*drivers: str) -> list[dict]:
    return [
        {"driver": driver, "team": "McLaren", "position": position}
        for position, driver in enumerate(drivers, start=1)
    ]


def _prediction(race: str, predicted: list[dict], actual: list[dict] | None = None) -> dict:
    return {
        "metadata": {
            "year": 2026,
            "race_name": race,
            "session_name": "FP3",
            "weekend_format": "normal",
        },
        "targets": {
            "main_qualifying": {
                "target_session": "Q",
                "predicted_order": predicted,
                "result_mode": "PREDICTED",
                "eligible_at_save": True,
            }
        },
        "actuals": {"targets": {"main_qualifying": actual}},
    }


def test_previous_event_order_repeats_last_result_and_appends_new_drivers():
    history = [
        _prediction("Australian Grand Prix", _rows("NOR", "VER"), _rows("VER", "NOR", "LEC"))
    ]
    current = _prediction("Chinese Grand Prix", _rows("NOR", "PIA", "VER", "LEC"))

    result = run_challengers(
        current, historical_predictions=history, names=["previous_event_order"]
    )

    payload = result["previous_event_order"]
    assert payload["status"] == "active"
    rows = payload["targets"]["main_qualifying"]["predicted_order"]
    # Last event's order first, then the driver it did not have, in champion order.
    assert [row["driver"] for row in rows] == ["VER", "NOR", "LEC", "PIA"]
    assert [row["position"] for row in rows] == [1, 2, 3, 4]
    assert rows[0]["champion_position"] == 3


def test_later_events_never_feed_the_naive_order():
    history = [_prediction("Japanese Grand Prix", _rows("NOR"), _rows("LEC", "NOR"))]
    current = _prediction("Chinese Grand Prix", _rows("NOR", "LEC"))

    result = run_challengers(
        current, historical_predictions=history, names=["previous_event_order"]
    )

    assert result["previous_event_order"]["status"] == "insufficient_history"
    assert result["previous_event_order"]["targets"] == {}


def test_a_failing_challenger_is_recorded_and_the_others_still_run(monkeypatch):
    def broken(ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(
        challengers.CHALLENGERS, "broken", ChallengerSpec("broken", "0", broken, "test")
    )
    history = [_prediction("Australian Grand Prix", _rows("NOR"), _rows("VER", "NOR"))]
    current = _prediction("Chinese Grand Prix", _rows("NOR", "VER"))

    result = run_challengers(
        current, historical_predictions=history, names=["broken", "previous_event_order"]
    )

    assert result["broken"]["status"] == "error" and "boom" in result["broken"]["error"]
    assert result["previous_event_order"]["status"] == "active"


def test_actual_sections_are_not_forecast():
    current = _prediction("Chinese Grand Prix", _rows("NOR", "VER"))
    current["targets"]["main_qualifying"]["result_mode"] = "ACTUAL"
    history = [_prediction("Australian Grand Prix", _rows("NOR"), _rows("VER", "NOR"))]

    result = run_challengers(
        current, historical_predictions=history, names=["previous_event_order"]
    )

    assert result["previous_event_order"]["targets"] == {}


def test_view_scores_the_challenger_with_the_champion_metrics():
    prediction = _prediction(
        "Chinese Grand Prix", _rows("NOR", "VER", "LEC"), _rows("VER", "NOR", "LEC")
    )
    prediction["challengers"] = {
        "previous_event_order": {
            "status": "active",
            "targets": {"main_qualifying": {"predicted_order": _rows("VER", "NOR", "LEC")}},
        }
    }

    view = challenger_prediction_view(prediction, "previous_event_order")
    champion = PredictionMetrics.calculate_prediction_target_metrics(prediction, is_sprint=False)
    challenger = PredictionMetrics.calculate_prediction_target_metrics(view, is_sprint=False)

    assert champion["main_qualifying"]["overall_mae"] > 0
    assert challenger["main_qualifying"]["overall_mae"] == 0
    assert challenger_prediction_view(prediction, "missing") is None


def test_logger_saves_challengers_beside_the_champion(tmp_path):
    from src.utils.prediction_logger import PredictionLogger

    logger = PredictionLogger(predictions_dir=str(tmp_path / "predictions"))
    rows = _rows("NOR", "VER", "LEC")
    logger.save_prediction(
        year=2026,
        race_name="Australian Grand Prix",
        session_name="FP3",
        qualifying_prediction=rows,
        race_prediction=rows,
        weather="dry",
        target_predictions={"main_qualifying": {"predicted_order": rows, "target_session": "Q"}},
        challenger_predictor=object(),
    )

    saved = logger.load_prediction(2026, "Australian Grand Prix", "FP3")

    # First event of the season: the naive challenger has nothing to repeat yet.
    assert saved["challengers"]["previous_event_order"]["status"] == "insufficient_history"
    assert saved["targets"]["main_qualifying"]["predicted_order"][0]["driver"] == "NOR"


def test_web_saves_without_a_predictor_run_no_challengers(tmp_path):
    from src.utils.prediction_logger import PredictionLogger

    logger = PredictionLogger(predictions_dir=str(tmp_path / "predictions"))
    rows = _rows("NOR", "VER", "LEC")
    logger.save_prediction(
        year=2026,
        race_name="Australian Grand Prix",
        session_name="FP3",
        qualifying_prediction=rows,
        race_prediction=rows,
        weather="dry",
        target_predictions={"main_qualifying": {"predicted_order": rows, "target_session": "Q"}},
    )

    assert "challengers" not in logger.load_prediction(2026, "Australian Grand Prix", "FP3")


def test_replay_writes_challenger_snapshots_where_compare_replay_arms_reads(tmp_path):
    from src.utils.historical_replay import _save_challenger_snapshots

    prediction = _prediction(
        "Chinese Grand Prix", _rows("NOR", "VER", "LEC"), _rows("VER", "NOR", "LEC")
    )
    prediction["challengers"] = {
        "previous_event_order": {
            "status": "active",
            "targets": {"main_qualifying": {"predicted_order": _rows("VER", "NOR", "LEC")}},
        }
    }

    _save_challenger_snapshots(
        prediction,
        output_root=tmp_path,
        is_sprint=False,
        metrics_calculator=PredictionMetrics(),
    )

    files = list(
        (tmp_path / "challengers" / "previous_event_order" / "accuracy_snapshot" / "2026").glob(
            "*/*/main_qualifying.json"
        )
    )
    assert len(files) == 1
    payload = json.loads(Path(files[0]).read_text())
    assert payload["metrics"]["overall_mae"] == 0
    assert payload["metadata"]["race_name"] == "Chinese Grand Prix"


def test_config_enables_the_naive_challenger_and_skips_unknown_names():
    assert enabled_challengers() == [
        "previous_event_order",
        "qualifying_laptime",
        "recent_mix",
    ]

    class _Cfg:
        def get(self, key, default=None):
            return ["previous_event_order", "not_registered"]

    assert enabled_challengers(_Cfg()) == ["previous_event_order"]


# --- recent_average and recent_mix -------------------------------------------------------


@pytest.fixture
def last_season(monkeypatch, tmp_path):
    """Five sessions of 2025 in which NOR always beat VER and LEC."""
    path = tmp_path / "last_results.json"
    order = [["NOR", "VER", "LEC"]] * 5
    path.write_text(json.dumps({"2025": {"qualifying": order, "race": order}}))
    monkeypatch.setattr(challengers, "resolve_repo_data_path", lambda name: path)


def _order(result: dict, name: str, target: str = "main_qualifying") -> list[str]:
    return [row["driver"] for row in result[name]["targets"][target]["predicted_order"]]


def test_recent_models_start_the_season_from_the_last_results(last_season):
    """Round 1 has no earlier race. A driver without results keeps the champion's place."""
    current = _prediction("Australian Grand Prix", _rows("LEC", "VER", "NOR", "HAD"))

    result = run_challengers(
        current, historical_predictions=[], names=["recent_average", "recent_mix"]
    )

    assert _order(result, "recent_average") == ["NOR", "VER", "LEC", "HAD"]
    # Places summed: LEC 1 + 3, VER 2 + 2, NOR 3 + 1. All tie, so the champion's order stays.
    assert _order(result, "recent_mix") == ["LEC", "VER", "NOR", "HAD"]


def test_recent_average_counts_five_sessions_with_sprint_qualifying_as_one(last_season):
    """Two sessions of one weekend push out two of last season's, in the order they ran."""
    history = [
        _prediction("Australian Grand Prix", _rows("NOR"), _rows("LEC", "VER", "NOR")),
    ]
    history[0]["actuals"]["targets"]["sprint_qualifying"] = _rows("LEC", "VER", "NOR")
    ctx = challengers.ChallengerContext(
        year=2026,
        race_name="Chinese Grand Prix",
        checkpoint_session="FP1",
        champion_targets={},
        historical_predictions=history,
    )

    sessions = challengers._recent_places(ctx, "qualifying")

    assert [session["NOR"] for session in sessions] == [1, 1, 1, 3, 3]


def test_recent_models_leave_a_race_alone_once_its_grid_is_known(last_season):
    current = _prediction("Australian Grand Prix", _rows("LEC", "VER", "NOR"))
    current["targets"]["grand_prix_race"] = {
        **current["targets"].pop("main_qualifying"),
        "target_session": "R",
    }
    for session, forecast in (("FP3", True), ("Q", False)):
        current["metadata"]["session_name"] = session
        result = run_challengers(
            current, historical_predictions=[], names=["recent_average", "recent_mix"]
        )
        assert ["grand_prix_race" in result[name]["targets"] for name in result] == [forecast] * 2


def test_the_last_results_of_2026_are_there_for_round_one_of_2027():
    path = challengers.resolve_repo_data_path(challengers.LAST_RESULTS)
    data = json.loads(path.read_text(encoding="utf-8"))["2026"]
    for orders in (data["qualifying"], data["race"]):
        assert len(orders) == 5
        assert all(len(order) == len(set(order)) >= 20 for order in orders)


# --- qualifying_ridge ------------------------------------------------------------------

RIDGE_RACES = [
    "Australian Grand Prix",
    "Chinese Grand Prix",
    "Japanese Grand Prix",
    "Miami Grand Prix",
    "Canadian Grand Prix",
    "Monaco Grand Prix",
]
DRIVERS = ["VER", "NOR", "LEC", "PIA", "HAM", "RUS"]


def _ridge_prediction(race: str, session: str, predicted, actual=None) -> dict:
    prediction = _prediction(race, predicted, actual)
    prediction["metadata"]["session_name"] = session
    return prediction


class _Store:
    def __init__(self):
        self.loaded: list[str] = []

    def load_artifact(self, artifact_type, key):
        self.loaded.append(key)
        teams = {
            team: {
                "profiles": {"short_run": {"overall_pace_seconds": 90.0 + i * 0.2}},
                "driver_deltas_seconds": {"short_run": {}},
            }
            for i, team in enumerate(["A", "B", "C", "D", "E", "F"])
        }
        return {"teams": teams}


def _ridge_ctx(monkeypatch, current_race: str, checkpoint: str, events: int):
    from types import SimpleNamespace

    monkeypatch.setattr(
        challengers,
        "_calendar_order_map",
        lambda year: {challengers._normalize_label(r): i for i, r in enumerate(RIDGE_RACES)},
    )
    history = [
        _ridge_prediction(race, "FP3", _rows(*DRIVERS), _rows(*DRIVERS))
        for race in RIDGE_RACES[:events]
    ]
    current = _ridge_prediction(current_race, checkpoint, _rows(*DRIVERS))
    store = _Store()
    predictor = SimpleNamespace(artifact_store=store, data_dir="", config=None)
    return current, history, predictor, store


def test_ridge_needs_four_earlier_events(monkeypatch):
    current, history, predictor, _ = _ridge_ctx(monkeypatch, "Canadian Grand Prix", "FP3", 3)
    history = history[:3]

    result = run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_ridge"]
    )

    assert result["qualifying_ridge"]["status"] == "insufficient_history"


def test_ridge_forecasts_a_permutation_from_earlier_events_only(monkeypatch):
    current, history, predictor, store = _ridge_ctx(monkeypatch, "Monaco Grand Prix", "FP1", 5)
    # A later event in the history must never be read.
    history.append(_ridge_prediction("Monaco Grand Prix", "FP3", _rows(*DRIVERS), _rows(*DRIVERS)))

    result = run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_ridge"]
    )

    rows = result["qualifying_ridge"]["targets"]["main_qualifying"]["predicted_order"]
    assert sorted(row["position"] for row in rows) == list(range(1, 7))
    assert {row["driver"] for row in rows} == set(DRIVERS)
    monaco_reads = [key for key in store.loaded if "Monaco" in key]
    # At the FP1 checkpoint only FP1 of the current weekend is read.
    assert monaco_reads == ["2026::Monaco Grand Prix::FP1"]


def test_ridge_reads_no_practice_at_pre(monkeypatch):
    current, history, predictor, store = _ridge_ctx(monkeypatch, "Monaco Grand Prix", "PRE", 5)

    run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_ridge"]
    )

    assert not [key for key in store.loaded if "Monaco" in key]


def test_ridge_recent_form_counts_a_race_without_a_last_practice_forecast(monkeypatch):
    """Live 2026 saved no FP3 forecast at three weekends; their results still feed form."""
    current, history, predictor, _ = _ridge_ctx(monkeypatch, "Monaco Grand Prix", "PRE", 4)

    def scores(extra):
        result = run_challengers(
            current,
            historical_predictions=history + extra,
            predictor=predictor,
            names=["qualifying_ridge"],
        )
        rows = result["qualifying_ridge"]["targets"]["main_qualifying"]["predicted_order"]
        return {row["driver"]: row["score"] for row in rows}

    canada = _ridge_prediction(
        "Canadian Grand Prix", "FP1", _rows(*DRIVERS), _rows(*reversed(DRIVERS))
    )
    assert scores([canada]) != scores([])
    # A result already counted through its FP3 forecast is counted once.
    japan_fp1 = _ridge_prediction("Japanese Grand Prix", "FP1", _rows(*DRIVERS), _rows(*DRIVERS))
    assert scores([japan_fp1]) == scores([])


class _Cfg:
    def __init__(self, values: dict) -> None:
        self.values = values

    def get(self, key: str, default=None):
        return self.values.get(key, default)


def test_ridge_fits_without_features_no_driver_has_at_the_checkpoint(monkeypatch):
    """With the switch on, PRE is fitted without practice; FP3, which sees it, is not."""
    from src.models import challenger_ridge

    fitted: list[list[str]] = []
    real = challenger_ridge.ml.ridge_model

    def spy():
        model = real()
        fit = model.fit
        model.fit = lambda features, y: (fitted.append(list(features.columns)), fit(features, y))[1]
        return model

    class _McLarenStore(_Store):
        """Practice for the fixture's one team, so FP3 sees both practice features."""

        def load_artifact(self, artifact_type, key):
            self.loaded.append(key)
            deltas = {driver: 0.05 * i for i, driver in enumerate(DRIVERS)}
            teams = {
                team: {"profiles": {"short_run": {"overall_pace_seconds": 90.2 + i * 0.2}}}
                for i, team in enumerate(["A", "B", "C", "D", "E"])
            }
            teams["McLaren"] = {
                "profiles": {"short_run": {"overall_pace_seconds": 90.0}},
                "driver_deltas_seconds": {"short_run": deltas},
            }
            return {"teams": teams}

    monkeypatch.setattr(challenger_ridge.ml, "ridge_model", spy)
    key = "baseline_predictor.qualifying.ridge_drop_unseen_features"
    for checkpoint, switch in (("PRE", False), ("PRE", True), ("FP3", True)):
        current, history, predictor, _ = _ridge_ctx(monkeypatch, "Monaco Grand Prix", checkpoint, 5)
        predictor.artifact_store = _McLarenStore()
        predictor.config = _Cfg({key: switch})
        result = run_challengers(
            current, historical_predictions=history, predictor=predictor, names=["qualifying_ridge"]
        )
        assert result["qualifying_ridge"]["status"] == "active"

    practice = {"fp_short_gap_pct", "fp_driver_short_s"}
    assert fitted[0] == list(challenger_ridge.FEATURES)
    assert fitted[1] == [name for name in challenger_ridge.FEATURES if name not in practice]
    assert fitted[2] == list(challenger_ridge.FEATURES)


# --- ridge order served (model 3.8) ------------------------------------------------------


def _served_grid() -> list[dict]:
    return [
        {
            **row,
            "median_position": float(row["position"]),
            "p5": row["position"],
            "p95": row["position"] + 1,
        }
        for row in _rows(*DRIVERS)
    ]


def _ridge_order_setup(monkeypatch, *, events: int = 5, switch: bool = True):
    from types import SimpleNamespace

    current, _, predictor, _ = _ridge_ctx(monkeypatch, "Monaco Grand Prix", "FP1", events)
    # Earlier actuals reverse the champion, so the ridge moves drivers.
    history = [
        _ridge_prediction(race, "FP3", _rows(*DRIVERS), _rows(*reversed(DRIVERS)))
        for race in RIDGE_RACES[:events]
    ]
    predictor = SimpleNamespace(
        artifact_store=predictor.artifact_store,
        data_dir="",
        config={"baseline_predictor.qualifying.ridge_order": switch},
    )
    return current, history, predictor


def _serve(section, history, predictor):
    from src.models.challenger_ridge import ridge_qualifying_section

    return ridge_qualifying_section(
        section,
        predictor=predictor,
        historical_predictions=history,
        year=2026,
        race_name="Monaco Grand Prix",
        checkpoint_session="FP1",
    )


def test_served_ridge_order_matches_the_challenger_and_moves_bands(monkeypatch):
    current, history, predictor = _ridge_order_setup(monkeypatch)
    grid = _served_grid()
    current["targets"]["main_qualifying"]["predicted_order"] = grid

    served = _serve({"grid": grid}, history, predictor)
    challenger = run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_ridge"]
    )["qualifying_ridge"]["targets"]["main_qualifying"]["predicted_order"]

    assert served["qualifying_order_source"] == "qualifying_ridge"
    assert [row["driver"] for row in served["grid"]] == [row["driver"] for row in challenger]
    assert [row["position"] for row in served["grid"]] == list(range(1, 7))
    champion = {row["driver"]: row for row in grid}
    shifts = []
    for row in served["grid"]:
        before = champion[row["driver"]]
        shift = row["position"] - before["position"]
        shifts.append(shift)
        assert row["champion_position"] == before["position"]
        assert row["median_position"] == min(6, max(1, before["median_position"] + shift))
        assert row["p5"] == min(6, max(1, before["p5"] + shift))
        assert row["p95"] == min(6, max(1, before["p95"] + shift))
    assert any(shifts)


@pytest.mark.parametrize("events, switch", [(5, False), (3, True)])
def test_served_order_stays_the_champion_when_off_or_short_of_history(monkeypatch, events, switch):
    _, history, predictor = _ridge_order_setup(monkeypatch, events=events, switch=switch)
    section = {"grid": _served_grid()}

    assert _serve(section, history, predictor) is section


def test_served_order_stays_the_champion_when_the_ridge_fails(monkeypatch):
    import src.models.challenger_ridge as ridge

    _, history, predictor = _ridge_order_setup(monkeypatch)

    def boom(ctx):
        raise ValueError("no fit")

    monkeypatch.setattr(ridge, "qualifying_ridge", boom)
    section = {"grid": _served_grid()}

    assert _serve(section, history, predictor) is section


def _practice(monkeypatch, orders: dict[str, list[str] | Exception]) -> list[str]:
    """Serve practice orders by session and record which ones were asked for."""
    from src.data import openf1

    asked: list[str] = []

    def fetch(year, race_name, session_name):
        asked.append(session_name)
        order = orders[session_name]
        if isinstance(order, Exception):
            raise order
        return _rows(*order)

    monkeypatch.setattr(openf1, "fetch_session_results", fetch)
    return asked


def _monaco_is_round(monkeypatch, number: int | None) -> None:
    rounds = {} if number is None else {"Monaco Grand Prix": number}
    monkeypatch.setattr("src.utils.weekend.get_race_order_map", lambda year: rounds)


def _mix_config(share: float = 0.5) -> dict:
    return {
        "baseline_predictor.qualifying.ridge_order": True,
        "baseline_predictor.qualifying.practice_order_share": share,
    }


def test_practice_order_is_mixed_in_before_the_ridge_has_its_races(monkeypatch):
    """HAM was first in practice and fifth in the forecast: (5 + 1) / 2 = 3, a tie the champion breaks."""
    _, history, predictor = _ridge_order_setup(monkeypatch, events=3)
    predictor.config = _mix_config()
    _monaco_is_round(monkeypatch, 4)
    asked = _practice(monkeypatch, {"FP1": ["HAM", "VER", "NOR", "XXX", "LEC", "PIA"]})
    grid = _served_grid()

    served = _serve({"grid": grid}, history, predictor)

    assert asked == ["FP1"]
    assert served["qualifying_order_source"] == "practice_mix"
    # Scores: VER 1.5, NOR 2.5, HAM 3, LEC 3.5, PIA 4.5, RUS 6 (no practice place, keeps the slot).
    assert [row["driver"] for row in served["grid"]] == ["VER", "NOR", "HAM", "LEC", "PIA", "RUS"]
    hamilton = served["grid"][2]
    assert (hamilton["position"], hamilton["champion_position"]) == (3, 5)
    assert (hamilton["median_position"], hamilton["p5"], hamilton["p95"]) == (3.0, 3, 4)


@pytest.mark.parametrize(
    "events, share, checkpoint",
    [(3, 0.0, "FP1"), (3, 0.5, "PRE"), (3, 0.5, "SQ"), (5, 0.5, "FP1")],
)
def test_practice_is_not_read_when_off_unseen_or_once_the_ridge_serves(
    monkeypatch, events, share, checkpoint
):
    from src.models.challenger_ridge import ridge_qualifying_section

    _, history, predictor = _ridge_order_setup(monkeypatch, events=events)
    predictor.config = _mix_config(share)
    _monaco_is_round(monkeypatch, 4)
    asked = _practice(monkeypatch, {})
    section = {"grid": _served_grid()}

    served = ridge_qualifying_section(
        section,
        predictor=predictor,
        historical_predictions=history,
        year=2026,
        race_name="Monaco Grand Prix",
        checkpoint_session=checkpoint,
    )

    assert asked == []
    assert served.get("qualifying_order_source") == ("qualifying_ridge" if events == 5 else None)


@pytest.mark.parametrize("events", [0, 3])
@pytest.mark.parametrize("number", [5, 24, None])
def test_missing_forecasts_never_start_the_practice_mix_after_round_four(
    monkeypatch, number, events
):
    """A lost history or an unknown race keeps the champion's order instead."""
    _, history, predictor = _ridge_order_setup(monkeypatch, events=events)
    predictor.config = _mix_config()
    _monaco_is_round(monkeypatch, number)
    asked = _practice(monkeypatch, {"FP1": ["HAM", "VER"]})
    section = {"grid": _served_grid()}

    assert _serve(section, history, predictor) is section
    assert asked == []


def test_the_2027_season_opens_with_its_first_four_races(monkeypatch):
    """The names the calendar gives are the ones a forecast is made under."""
    from src.models.challenger_ridge import _opens_the_season
    from src.utils.weekend import get_schedule_rows, refresh_schedule_cache

    refresh_schedule_cache()
    races = [name for name, _ in get_schedule_rows(2027)]
    assert [_opens_the_season(2027, race) for race in races] == [True] * 4 + [False] * 20


def test_a_practice_without_an_openf1_order_uses_fastest_laps_then_the_one_before(monkeypatch):
    from src.data import openf1, openf1_session
    from src.models.challenger_ridge import _practice_order

    laps: dict[str, pd.DataFrame] = {}

    def session_laps(year, race_name, session_name):
        if session_name not in laps:
            raise openf1.OpenF1Unavailable("no laps")
        return SimpleNamespace(laps=laps[session_name])

    monkeypatch.setattr(openf1_session, "get_session", session_laps)

    asked = _practice(
        monkeypatch, {"FP3": openf1.OpenF1Unavailable("called off"), "FP2": ["NOR", "VER"]}
    )
    assert _practice_order(2026, "Monaco Grand Prix", "FP3") == ["NOR", "VER"]
    assert asked == ["FP3", "FP2"]

    closed = openf1.OpenF1LiveSession("live session")
    asked = _practice(monkeypatch, {"FP3": closed, "FP2": closed, "FP1": closed})
    assert _practice_order(2026, "Monaco Grand Prix", "FP3") == []
    assert asked == ["FP3", "FP2", "FP1"]

    laps["FP3"] = pd.DataFrame(
        {
            "Driver": ["VER", "NOR", "VER", "LEC"],
            "LapTime": pd.to_timedelta([91.0, 90.5, 90.1, None], unit="s"),
        }
    )
    assert _practice_order(2026, "Monaco Grand Prix", "FP3") == ["VER", "NOR", "LEC"]


def test_ridge_reads_the_champion_slot_of_a_served_forecast():
    from src.models.challenger_ridge import _champion_order

    rows = [
        {"driver": "VER", "position": 1, "champion_position": 3},
        {"driver": "NOR", "position": 2},
    ]

    assert _champion_order(rows) == {"VER": 3, "NOR": 2}


# --- qualifying_laptime ----------------------------------------------------------------


def _laptime_setup(monkeypatch, checkpoint: str, events: int):
    import src.models.challenger_laptime as laptime

    current, history, predictor, store = _ridge_ctx(
        monkeypatch, "Monaco Grand Prix", checkpoint, events
    )
    teams = {driver: team for driver, team in zip(DRIVERS, "AABBCC", strict=True)}
    for prediction in [*history, current]:
        for row in prediction["targets"]["main_qualifying"]["predicted_order"]:
            row["team"] = teams[row["driver"]]
        for row in prediction["actuals"]["targets"].get("main_qualifying") or []:
            row["team"] = teams[row["driver"]]
    gaps = {race: {"A": 0.0, "B": 0.4, "C": 0.9} for race in RIDGE_RACES}
    monkeypatch.setattr(
        "src.extractors.car_track_traits.load_car_track_traits",
        lambda year, store=None: {"races": {r: {"quali_gaps": g} for r, g in gaps.items()}},
    )
    monkeypatch.setattr(laptime, "_track_fit", lambda year, race: {})
    laptime._best_lap_cache.clear()
    return current, history, predictor, store


def test_laptime_needs_four_earlier_events(monkeypatch):
    current, history, predictor, _ = _laptime_setup(monkeypatch, "FP3", 3)

    result = run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_laptime"]
    )

    assert result["qualifying_laptime"]["status"] == "insufficient_history"


def test_laptime_orders_by_car_pace_without_openf1(monkeypatch):
    current, history, predictor, store = _laptime_setup(monkeypatch, "PRE", 5)

    result = run_challengers(
        current, historical_predictions=history, predictor=predictor, names=["qualifying_laptime"]
    )

    rows = result["qualifying_laptime"]["targets"]["main_qualifying"]["predicted_order"]
    assert sorted(row["position"] for row in rows) == list(range(1, 7))
    # Team A is fastest every earlier race, team C slowest.
    assert [row["team"] for row in rows] == ["A", "A", "B", "B", "C", "C"]
    assert rows[0]["predicted_gap_s"] == 0.0
    assert not [key for key in store.loaded if "Monaco" in key]


def test_stacked_laptime_matches_pure_laptime_at_pre(monkeypatch):
    current, history, predictor, _ = _laptime_setup(monkeypatch, "PRE", 5)

    result = run_challengers(
        current,
        historical_predictions=history,
        predictor=predictor,
        names=["qualifying_laptime", "qualifying_laptime_stacked"],
    )

    pure = result["qualifying_laptime"]["targets"]["main_qualifying"]["predicted_order"]
    stacked = result["qualifying_laptime_stacked"]["targets"]["main_qualifying"]["predicted_order"]
    assert [row["driver"] for row in stacked] == [row["driver"] for row in pure]
