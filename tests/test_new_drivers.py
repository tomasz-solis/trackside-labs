"""A driver without a saved profile gets one, so teammate gaps teach the model about both cars."""

import pandas as pd

from src.models.driver_seconds_state import (
    DriverSecondsState,
    read_driver_seconds_state,
    update_driver_seconds_from_teammate_aggregates,
    write_driver_seconds_state,
)
from src.systems.new_drivers import add_new_drivers
from src.utils.schema_validation import validate_driver_characteristics


def _teammate() -> dict:
    entry = {
        "pace": {"quali_pace": 0.6, "race_pace": 0.6},
        "racecraft": {"skill_score": 0.6, "overtaking_skill": 0.6},
        "dnf_risk": {"dnf_rate": 0.19},
        "experience": {"tier": "rookie", "debut_year": 2024},
    }
    write_driver_seconds_state(entry, DriverSecondsState(0.02, 0.04, 0.08, 0.06))
    return entry


def _gap(reference: str, comparison: str, seconds: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "session_kind": ["race"],
            "reference_driver_code": [reference],
            "comparison_driver_code": [comparison],
            "matched_gap_median_s": [seconds],
            "matched_gap_se_s": [0.05],
            "n_matched_pairs": [30],
            "skip_reason": [None],
            "weather_bucket": ["dry"],
        }
    )


def test_a_new_driver_gets_a_valid_profile_and_learns_from_the_same_race():
    drivers = {"BEA": _teammate()}
    rows = _gap("BEA", "CAM", 0.6)

    assert add_new_drivers(drivers, rows, season_year=2027) == ["CAM"]
    start = read_driver_seconds_state(drivers["CAM"])
    summary = update_driver_seconds_from_teammate_aggregates(
        drivers_payload=drivers, aggregate_rows=rows, session_kind="race"
    )

    assert summary.observations_applied == 1
    assert summary.rows_skipped_missing_state == 0
    after = read_driver_seconds_state(drivers["CAM"])
    assert after.race_rating_mu_s < start.race_rating_mu_s
    assert after.race_rating_sigma_s < start.race_rating_sigma_s
    assert drivers["CAM"]["experience"] == {"tier": "rookie", "debut_year": 2027}
    validate_driver_characteristics({"year": 2027, "drivers": drivers}, expected_year=2027)


def test_known_drivers_and_pairs_without_a_known_teammate_are_left_alone():
    drivers = {"BEA": _teammate(), "OCO": _teammate()}

    assert add_new_drivers(drivers, _gap("BEA", "OCO", 0.1), season_year=2027) == []
    assert add_new_drivers(drivers, _gap("AAA", "BBB", 0.1), season_year=2027) == []
    assert add_new_drivers(drivers, None, season_year=2027) == []
    assert sorted(drivers) == ["BEA", "OCO"]
