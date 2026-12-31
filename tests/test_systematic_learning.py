from __future__ import annotations

import json

import pytest

from src.systems.systematic_learning import SystematicLearningSystem


def _sample_prediction_record() -> dict:
    return {
        "metadata": {
            "race_name": "Bahrain Grand Prix",
            "session_name": "FP3",
            "run_id": "test-run-1",
        },
        "qualifying": {
            "predicted_grid": [
                {
                    "position": 1,
                    "median_position": 1,
                    "p5": 1,
                    "p95": 1,
                    "driver": "HAD",
                    "team": "Red Bull Racing",
                },
                {
                    "position": 2,
                    "median_position": 2,
                    "p5": 2,
                    "p95": 2,
                    "driver": "VER",
                    "team": "Red Bull Racing",
                },
                {
                    "position": 3,
                    "median_position": 3,
                    "p5": 3,
                    "p95": 3,
                    "driver": "NOR",
                    "team": "McLaren",
                },
                {
                    "position": 4,
                    "median_position": 4,
                    "p5": 4,
                    "p95": 4,
                    "driver": "PIA",
                    "team": "McLaren",
                },
            ]
        },
        "race": {
            "predicted_results": [
                {
                    "position": 1,
                    "median_position": 1,
                    "p5": 1,
                    "p95": 1,
                    "driver": "NOR",
                    "team": "McLaren",
                },
                {
                    "position": 2,
                    "median_position": 2,
                    "p5": 2,
                    "p95": 2,
                    "driver": "PIA",
                    "team": "McLaren",
                },
                {
                    "position": 3,
                    "median_position": 3,
                    "p5": 3,
                    "p95": 3,
                    "driver": "VER",
                    "team": "Red Bull Racing",
                },
                {
                    "position": 4,
                    "median_position": 4,
                    "p5": 4,
                    "p95": 4,
                    "driver": "HAD",
                    "team": "Red Bull Racing",
                },
            ]
        },
        "actuals": {
            "qualifying": [
                {"position": 1, "driver": "VER", "team": "Red Bull Racing"},
                {"position": 2, "driver": "NOR", "team": "McLaren"},
                {"position": 3, "driver": "HAD", "team": "Red Bull Racing"},
                {"position": 4, "driver": "PIA", "team": "McLaren"},
            ],
            "race": [
                {"position": 1, "driver": "VER", "team": "Red Bull Racing"},
                {"position": 2, "driver": "NOR", "team": "McLaren"},
                {"position": 3, "driver": "PIA", "team": "McLaren"},
                {"position": 4, "driver": "HAD", "team": "Red Bull Racing"},
            ],
        },
    }


def test_update_from_prediction_record_learns_driver_and_teammate_biases(tmp_path):
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    summary = system.update_from_prediction_record(_sample_prediction_record())

    assert summary["sessions_updated"] == 2
    assert summary["driver_updates"] == 8
    assert summary["pair_updates"] == 4

    ver_quali_adjustment = system.get_combined_position_adjustment(
        team="Red Bull Racing",
        driver="VER",
        teammates=["VER", "HAD"],
        session="qualifying",
        min_samples=1,
    )
    had_quali_adjustment = system.get_combined_position_adjustment(
        team="Red Bull Racing",
        driver="HAD",
        teammates=["VER", "HAD"],
        session="qualifying",
        min_samples=1,
    )

    assert ver_quali_adjustment > 0
    assert had_quali_adjustment < 0


def test_update_from_prediction_record_no_actuals_no_updates(tmp_path):
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    prediction_without_actuals = {
        "metadata": {"race_name": "Monaco Grand Prix", "session_name": "FP2"},
        "qualifying": {"predicted_grid": []},
        "race": {"predicted_results": []},
        "actuals": {"qualifying": None, "race": None},
    }

    summary = system.update_from_prediction_record(prediction_without_actuals)

    assert summary["sessions_updated"] == 0
    assert summary["driver_updates"] == 0
    assert summary["pair_updates"] == 0
    assert summary["skipped"] is True
    assert summary["skip_reason"] == "missing_actual_results"


def test_update_from_prediction_record_learns_interval_radius_from_residuals(tmp_path):
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    summary = system.update_from_prediction_record(_sample_prediction_record())

    qualifying_summary = system.get_interval_calibration_summary(
        "qualifying",
        min_samples=1,
        target_coverage=0.90,
        max_adjustment=5.0,
    )
    race_summary = system.get_interval_calibration_summary(
        "race",
        min_samples=1,
        target_coverage=0.90,
        max_adjustment=5.0,
    )

    assert summary["interval_samples"] == 8
    assert qualifying_summary["sample_count"] == 4.0
    assert qualifying_summary["empirical_coverage"] == 0.25
    assert qualifying_summary["learned_radius"] >= 1.0
    assert race_summary["sample_count"] == 4.0
    assert race_summary["learned_radius"] >= 1.0


def test_interval_radius_default_clip_matches_runtime_default(tmp_path):
    """Default interval clip should match the shared runtime fallback."""
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    prediction = _sample_prediction_record()
    for row in prediction["qualifying"]["predicted_grid"]:
        row["p5"] = row["position"]
        row["p95"] = row["position"]
    for row in prediction["race"]["predicted_results"]:
        row["p5"] = row["position"]
        row["p95"] = row["position"]

    prediction["actuals"]["qualifying"] = [
        {"position": 12, "driver": "VER", "team": "Red Bull Racing"},
        {"position": 13, "driver": "NOR", "team": "McLaren"},
        {"position": 14, "driver": "HAD", "team": "Red Bull Racing"},
        {"position": 15, "driver": "PIA", "team": "McLaren"},
    ]
    prediction["actuals"]["race"] = [
        {"position": 11, "driver": "VER", "team": "Red Bull Racing"},
        {"position": 12, "driver": "NOR", "team": "McLaren"},
        {"position": 13, "driver": "PIA", "team": "McLaren"},
        {"position": 14, "driver": "HAD", "team": "Red Bull Racing"},
    ]

    system.update_from_prediction_record(prediction)
    qualifying_radius = system.get_interval_radius("qualifying", min_samples=1)
    race_radius = system.get_interval_radius("race", min_samples=1)

    assert qualifying_radius == 6.0
    assert race_radius == 6.0


def test_update_from_prediction_record_skips_retrospective_predictions(tmp_path):
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    prediction = _sample_prediction_record()
    prediction["metadata"].update(
        {
            "source": "checkpoint_reconstruction",
            "predicted_at": "2026-03-17T10:26:25+00:00",
            "information_cutoff_at": "2026-03-06T04:59:59+00:00",
        }
    )

    summary = system.update_from_prediction_record(prediction)

    assert summary["skipped"] is True
    assert summary["skip_reason"] == "retrospective_prediction"
    assert summary["sessions_updated"] == 0
    assert (
        system.get_combined_position_adjustment(
            team="Red Bull Racing",
            driver="VER",
            teammates=["VER", "HAD"],
            session="qualifying",
            min_samples=1,
        )
        == 0.0
    )


def test_update_from_prediction_record_skips_duplicate_run_id(tmp_path):
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    prediction = _sample_prediction_record()
    first = system.update_from_prediction_record(prediction)
    second = system.update_from_prediction_record(prediction)

    assert first["skipped"] is False
    assert second["skipped"] is True
    assert second["skip_reason"] == "duplicate_run_id"


def test_update_from_prediction_record_skips_tiny_actual_overlap(tmp_path):
    """A tiny partial result should not train adaptive corrections."""
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    prediction = _sample_prediction_record()
    prediction["actuals"] = {
        "qualifying": [{"position": 1, "driver": "VER", "team": "Red Bull Racing"}],
        "race": [],
    }

    summary = system.update_from_prediction_record(prediction, min_common_drivers=3)

    assert summary["skipped"] is True
    assert summary["skip_reason"] == "insufficient_actual_overlap"
    assert summary["sessions_updated"] == 0
    assert system.get_driver_position_adjustment("VER", "qualifying", min_samples=1) == 0.0


def test_skipped_record_does_not_mark_run_id_processed(tmp_path):
    """A skipped partial record should not block a later complete actual update."""
    state_file = tmp_path / "learning_state.json"
    system = SystematicLearningSystem(state_file=state_file)

    partial = _sample_prediction_record()
    partial["actuals"] = {
        "qualifying": [{"position": 1, "driver": "VER", "team": "Red Bull Racing"}],
        "race": [],
    }
    complete = _sample_prediction_record()

    first = system.update_from_prediction_record(partial, min_common_drivers=3)
    second = system.update_from_prediction_record(complete, min_common_drivers=3)

    assert first["skipped"] is True
    assert second["skipped"] is False
    assert second["driver_updates"] == 8


class _MemoryStore:
    """Stand-in for ArtifactStore's database: one dict, shared across processes."""

    def __init__(self):
        self.rows = {}

    def save_artifact(self, artifact_type, artifact_key, data):
        self.rows[(artifact_type, artifact_key)] = json.loads(json.dumps(data))

    def load_artifact(self, artifact_type, artifact_key, strict=False):
        return self.rows.get((artifact_type, artifact_key))


def test_learning_survives_a_fresh_disk_in_database_mode(tmp_path, monkeypatch):
    """A new process with an empty disk gets the learned state back from the store."""
    monkeypatch.setattr("src.systems.systematic_learning.should_write_to_db", lambda: True)
    monkeypatch.setattr("src.systems.systematic_learning.should_read_db_first", lambda: True)
    store = _MemoryStore()

    first = SystematicLearningSystem(
        state_file=tmp_path / "run1" / "learning_state.json", artifact_store=store
    )
    first.update_from_prediction_record(_sample_prediction_record())

    second = SystematicLearningSystem(
        state_file=tmp_path / "run2" / "learning_state.json", artifact_store=store
    )

    learned = second.state["adaptive_calibration"]["driver_position_error"]["qualifying"]
    assert learned == first.state["adaptive_calibration"]["driver_position_error"]["qualifying"]
    assert learned


def test_an_unreadable_state_is_never_replaced(tmp_path, monkeypatch):
    """A failed read used to start from the local file and save that over everything learned."""
    monkeypatch.setattr("src.systems.systematic_learning.should_write_to_db", lambda: True)
    monkeypatch.setattr("src.systems.systematic_learning.should_read_db_first", lambda: True)
    store = _MemoryStore()
    learned = {"season": 2026, "history": ["kept"]}
    store.save_artifact("learning_state", "learning_state", learned)
    read = store.load_artifact

    def fail(*_args, **_kwargs):
        raise RuntimeError("504")

    store.load_artifact = fail
    system = SystematicLearningSystem(
        state_file=tmp_path / "learning_state.json", artifact_store=store
    )
    with pytest.raises(RuntimeError, match="could not be read"):
        system.update_from_prediction_record(_sample_prediction_record())
    assert store.rows == {("learning_state", "learning_state"): learned}

    store.load_artifact = read
    system.update_from_prediction_record(_sample_prediction_record())
    assert system.state["history"] == ["kept"]


def test_learning_stays_on_disk_in_file_mode(tmp_path, monkeypatch):
    """File mode never touches the store, so replay roots keep their own state."""
    monkeypatch.setattr("src.systems.systematic_learning.should_write_to_db", lambda: False)
    monkeypatch.setattr("src.systems.systematic_learning.should_read_db_first", lambda: False)
    store = _MemoryStore()

    system = SystematicLearningSystem(
        state_file=tmp_path / "learning_state.json", artifact_store=store
    )
    system.update_from_prediction_record(_sample_prediction_record())

    assert store.rows == {}
    assert (tmp_path / "learning_state.json").exists()


def _race_record(race_target: str) -> dict:
    """A saved forecast whose top-level race rows carry a band, as the logger now writes."""
    record = _sample_prediction_record()
    record["metadata"]["top_level_race_target"] = race_target
    for index, row in enumerate(record["race"]["predicted_results"], start=1):
        row.update({"median_position": index, "p5": index, "p95": index})
    return record


def test_race_and_sprint_interval_residuals_are_recorded_separately(tmp_path):
    """Singapore item D: race bands got no widening because no race residual was ever kept."""
    system = SystematicLearningSystem(state_file=tmp_path / "learning_state.json")

    system.update_from_prediction_record(_race_record("grand_prix_race"))
    history = system.state["adaptive_calibration"]["interval_residual_history"]
    assert len(history["race"]) > 0
    assert history.get("sprint", []) == []

    sprint_record = _race_record("sprint_race")
    sprint_record["metadata"]["run_id"] = "test-run-sprint"
    system.update_from_prediction_record(sprint_record)
    assert len(history["sprint"]) == len(history["race"])


def test_race_rows_without_a_band_record_nothing(tmp_path):
    """Forecasts saved before the fix have no band on race rows and must be skipped."""
    system = SystematicLearningSystem(state_file=tmp_path / "learning_state.json")

    record = _sample_prediction_record()
    for row in record["race"]["predicted_results"]:
        row.pop("p5", None)
        row.pop("p95", None)
    system.update_from_prediction_record(record)

    assert system.state["adaptive_calibration"]["interval_residual_history"]["race"] == []


def _anchor_record(race_name: str, run_id: str) -> dict:
    """A forecast whose Grand Prix rows keep the blend inputs, plus the actual result.

    Each actual sits halfway between the simulated median and the grid, so the fit is 0.5.
    ANT is penalised (weight 0) and finished far from both; the fit must leave him out.
    """
    record = _sample_prediction_record()
    record["metadata"].update({"race_name": race_name, "run_id": run_id})
    inputs = {"NOR": (1, 3, 2), "PIA": (5, 1, 3), "VER": (2, 10, 6), "HAD": (9, 5, 7)}
    rows = [
        {
            "driver": driver,
            "sim_median_position": float(sim),
            "grid_reference_position": float(grid),
            "grid_anchor_weight": 0.57,
            "racecraft_adjustment": 0.0,
        }
        for driver, (sim, grid, _actual) in inputs.items()
    ]
    rows.append({**rows[0], "driver": "ANT", "grid_reference_position": 20.0})
    rows[-1]["grid_anchor_weight"] = 0.0
    actual = [{"driver": d, "position": a} for d, (_s, _g, a) in inputs.items()]
    record["targets"] = {"grand_prix_race": {"predicted_order": rows}}
    record["actuals"]["targets"] = {"grand_prix_race": [*actual, {"driver": "ANT", "position": 1}]}
    return record


def test_grid_anchor_weight_is_fitted_once_enough_races_are_in(tmp_path):
    system = SystematicLearningSystem(state_file=tmp_path / "learning_state.json")

    system.update_from_prediction_record(_anchor_record("Bahrain Grand Prix", "run-1"))
    assert system.get_grid_anchor_weight(min_races=1) == 0.5
    assert system.get_grid_anchor_weight(min_races=2) is None

    system.update_from_prediction_record(_anchor_record("Saudi Arabian Grand Prix", "run-2"))
    assert system.get_grid_anchor_weight(min_races=2) == 0.5


def test_forecasts_without_blend_inputs_fit_no_grid_anchor(tmp_path):
    """Forecasts saved before 2026-11-01 lack the inputs and must not count as a race."""
    system = SystematicLearningSystem(state_file=tmp_path / "learning_state.json")

    system.update_from_prediction_record(_sample_prediction_record())

    assert system.state["adaptive_calibration"]["grid_anchor_fit"]["races"] == []
    assert system.get_grid_anchor_weight(min_races=1) is None
