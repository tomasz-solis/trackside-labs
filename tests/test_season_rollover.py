"""A new season starts from the previous season's end state in the store, not a stale file."""

import pytest

from src.models.driver_seconds_state import read_driver_seconds_state
from src.predictors.baseline.data_support import cross_season_driver_proxy
from src.systems.season_rollover import seed_season_from_previous


class _Store:
    """Dict-backed stand-in for ArtifactStore."""

    def __init__(self, artifacts: dict[str, dict]):
        self.artifacts = artifacts
        self.saves: list[str] = []

    def load_artifact(self, artifact_type, artifact_key, strict=False):
        return self.artifacts.get(artifact_key)

    def save_artifact(self, artifact_type, artifact_key, data, version=None):
        self.artifacts[artifact_key] = data
        self.saves.append(artifact_key)


def _end_of_2026() -> dict[str, dict]:
    return {
        "2026::car_characteristics": {
            "year": 2026,
            "version": 147,
            "races_completed": 31,
            "applied_events": ["2026::Mexico City Grand Prix::R"],
            "teams": {
                "McLaren": {
                    "overall_performance": 0.85,
                    "preseason_overall_performance": 0.60,
                    "uncertainty": 0.12,
                    "current_season_performance": [0.80, 0.83],
                    "races_completed": 2,
                    "testing_reset": {"short_run": {"metrics": {}, "sessions": 9}},
                }
            },
        },
        "2026::driver_characteristics": {
            "year": 2026,
            "applied_events": ["2026::Mexico City Grand Prix::R"],
            "drivers": {
                "VER": {
                    "name": "Max Verstappen",
                    "experience": {"tier": "elite", "years_of_experience": 11},
                    "racecraft": {"skill_score": 0.85, "overtaking_skill": 0.90},
                    "pace": {"quali_pace": 0.92, "race_pace": 0.88},
                    "dnf_risk": {"dnf_rate": 0.05},
                    "bayesian": {"season_year": 2026},
                }
            },
        },
    }


def test_seed_starts_2027_from_the_2026_end_state_as_preseason_priors():
    store = _Store(_end_of_2026())

    assert seed_season_from_previous(2027, store=store) == [
        "car_characteristics",
        "driver_characteristics",
    ]

    car = store.artifacts["2027::car_characteristics"]
    assert car["year"] == 2027
    assert car["races_completed"] == 0
    assert car["data_freshness"] == "BASELINE_PRESEASON"
    assert "applied_events" not in car
    assert car["seeded_from"] == 2026  # turns on per-team scoring of the prior
    assert "testing_reset" not in car["teams"]["McLaren"]
    mclaren = car["teams"]["McLaren"]
    assert mclaren["overall_performance"] == 0.85  # learned strength carries over
    # The forecast reads this one: 2026's end state, not the 0.60 that 2026 started from.
    assert mclaren["preseason_overall_performance"] == 0.85
    assert mclaren["current_season_performance"] == []
    drivers = store.artifacts["2027::driver_characteristics"]
    assert drivers["carried_over_from"] == 2026
    assert drivers["drivers"]["VER"]["racecraft"]["skill_score"] == 0.85
    assert drivers["drivers"]["VER"]["bayesian"] == {}
    # The 2026 state itself is untouched.
    assert store.artifacts["2026::car_characteristics"]["races_completed"] == 31


def test_seed_restarts_testing_session_counts_so_new_testing_carries_weight():
    """2026 ended near 110 sessions per team; kept, 2027 testing would get ~2% weight."""
    artifacts = _end_of_2026()
    mclaren = artifacts["2026::car_characteristics"]["teams"]["McLaren"]
    mclaren["testing_characteristics"] = {
        "overall_pace": 0.78,
        "sessions_used": 113,
        "sessions_blended": 113,
    }
    mclaren["testing_characteristics_profiles"] = {
        "long_run": {"overall_pace": 0.74, "sessions_used": 113, "sessions_blended": 113}
    }
    store = _Store(artifacts)

    seed_season_from_previous(2027, store=store)

    seeded = store.artifacts["2027::car_characteristics"]["teams"]["McLaren"]
    testing = seeded["testing_characteristics"]
    long_run = seeded["testing_characteristics_profiles"]["long_run"]
    assert (testing["sessions_used"], testing["sessions_blended"]) == (0, 0)
    assert (long_run["sessions_used"], long_run["sessions_blended"]) == (0, 0)
    assert (testing["overall_pace"], long_run["overall_pace"]) == (0.78, 0.74)  # prior kept
    assert mclaren["testing_characteristics"]["sessions_blended"] == 113  # 2026 untouched


def test_seed_leaves_a_season_that_already_has_state_alone():
    store = _Store(_end_of_2026())
    seed_season_from_previous(2027, store=store)
    store.saves.clear()

    assert seed_season_from_previous(2027, store=store) == []
    assert store.saves == []


def test_seed_does_nothing_without_a_previous_season():
    store = _Store({})

    assert seed_season_from_previous(2027, store=store) == []
    assert store.saves == []


_SECONDS_2026_END = {
    "rating_mu": 21.3,
    "rating_sigma": 0.4,
    "race_rating_mu_s": -0.31,
    "race_rating_sigma_s": 0.021,
    "race_rating_observations": 41,
    "quali_rating_mu_s": -0.18,
    "quali_rating_sigma_s": 0.9,
    "quali_rating_observations": 37,
    "season_year": 2026,
}


def test_seed_carries_teammate_gaps_into_2027_with_season_start_uncertainty():
    """Updates skip drivers without seconds state, so 2027 would never learn teammate gaps."""
    artifacts = _end_of_2026()
    artifacts["2026::driver_characteristics"]["drivers"]["VER"]["bayesian"] = dict(
        _SECONDS_2026_END
    )
    store = _Store(artifacts)

    seed_season_from_previous(2027, store=store)

    bayesian = store.artifacts["2027::driver_characteristics"]["drivers"]["VER"]["bayesian"]
    assert bayesian == {
        "race_rating_mu_s": -0.31,
        "race_rating_sigma_s": 0.204,  # widened from the season-end 0.021
        "quali_rating_mu_s": -0.18,
        "quali_rating_sigma_s": 0.9,  # already wider than the season start, kept
    }
    assert read_driver_seconds_state({"bayesian": bayesian}) is not None


@pytest.mark.parametrize(
    ("source_year", "target_year"),
    [(2026, 2025), (2025, 2026), (2025, 2027)],
    ids=["backwards_replay", "across_rule_change", "skips_a_season"],
)
def test_proxy_drops_teammate_gaps_outside_the_next_season_of_one_rule_set(
    source_year, target_year
):
    payload = {"year": source_year, "drivers": {"VER": {"bayesian": dict(_SECONDS_2026_END)}}}

    proxy = cross_season_driver_proxy(payload, source_year=source_year, target_year=target_year)

    assert proxy["drivers"]["VER"]["bayesian"] == {}
