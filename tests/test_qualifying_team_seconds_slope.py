"""Qualifying team seconds from a slope fitted on earlier races' measured gaps (plan row QM)."""

from __future__ import annotations

import pytest

from src.models.team_strength_mapping import fit_qualifying_gap_slope
from src.predictors.baseline import qualifying_preparation as qp
from src.predictors.baseline.qualifying_mixin import BaselineQualifyingMixin

TEAMS = ("A", "B", "C", "D", "E", "F")
STRENGTH = {"A": 0.9, "B": 0.75, "C": 0.6, "D": 0.45, "E": 0.3, "F": 0.15}


def _gaps(slope: float, shift: float = 0.0) -> dict[str, float]:
    """Gaps to the fastest team that a team-strength slope of ``slope`` s/unit implies."""
    fastest = max(STRENGTH.values())
    return {team: slope * (fastest - STRENGTH[team]) + shift for team in TEAMS}


def test_fit_recovers_the_slope_and_ignores_each_races_offset():
    gaps = {"R1": _gaps(4.0), "R2": _gaps(4.0, shift=0.3), "R3": _gaps(4.0, shift=-0.2)}
    strength = {race: STRENGTH for race in gaps}

    assert fit_qualifying_gap_slope(gaps, strength) == pytest.approx(4.0)


def test_fit_needs_three_races_and_a_positive_slope():
    strength = {race: STRENGTH for race in ("R1", "R2", "R3")}

    assert fit_qualifying_gap_slope({"R1": _gaps(4.0), "R2": _gaps(4.0)}, strength) is None
    backwards = {race: _gaps(-1.0) for race in ("R1", "R2", "R3")}
    assert fit_qualifying_gap_slope(backwards, strength) is None


def test_apply_replaces_mapped_seconds_with_the_centred_slope():
    records = [
        {"team": "A", "team_strength": 0.9, "team_strength_seconds_delta": 1.1},
        {"team": "F", "team_strength": 0.15, "team_strength_seconds_delta": -0.9},
        {"team": "G", "team_strength": 0.5},  # no mapping: untouched
    ]

    qp.apply_team_seconds_slope(records, None)
    assert records[0]["team_strength_seconds_delta"] == 1.1

    qp.apply_team_seconds_slope(records, 4.0)
    assert records[0]["team_strength_seconds_delta"] == pytest.approx(1.6)
    assert records[1]["team_strength_seconds_delta"] == pytest.approx(-1.4)
    assert "team_strength_seconds_delta" not in records[2]


class _Predictor(BaselineQualifyingMixin):
    """The two predictor methods the slope reads, nothing else."""

    teams = {team: {} for team in TEAMS}
    artifact_store = None

    def _resolve_prediction_target_year(self) -> int:
        return 2026

    def get_blended_team_strength(self, team: str, race_name: str) -> float:
        return STRENGTH[team]


def _patch_season(monkeypatch, races: dict[str, dict[str, float]]) -> None:
    monkeypatch.setattr(
        "src.utils.weekend.get_race_order_map",
        lambda year: {race: number for number, race in enumerate(races, start=1)},
    )
    monkeypatch.setattr(
        "src.extractors.car_track_traits.load_car_track_traits",
        lambda year, store=None: {"races": {race: {"quali_gaps": g} for race, g in races.items()}},
    )


def test_slope_reads_only_races_before_the_target(monkeypatch):
    # R4 and R5 come later; their wild gaps must not move the slope for R4.
    races = {
        "R1": _gaps(4.0),
        "R2": _gaps(4.0),
        "R3": _gaps(4.0),
        "R4": _gaps(40.0),
        "R5": _gaps(40.0),
    }
    _patch_season(monkeypatch, races)
    predictor = _Predictor()

    assert predictor._qualifying_team_seconds_slope("R3") is None  # two earlier races
    assert predictor._qualifying_team_seconds_slope("R4") == pytest.approx(4.0)
    assert predictor._qualifying_team_seconds_slope("Unknown Grand Prix") is None


@pytest.mark.parametrize(("switch", "expected_a"), [(False, 1.1), (True, 1.6)])
def test_switch_decides_whether_the_driver_list_uses_the_slope(monkeypatch, switch, expected_a):
    monkeypatch.setattr(
        qp,
        "team_strength_seconds_components",
        lambda strength, session_kind: {
            "team_strength_seconds_delta": 1.1 if strength > 0.5 else -0.9
        },
    )

    class _Cfg:
        def get(self, key, default=None):
            if key == "baseline_predictor.qualifying.team_seconds_slope_from_gaps":
                return switch
            return default

    records, _ = qp.build_driver_list_with_strengths_core(
        lineups={"A": ["AAA"], "F": ["FFF"]},
        fp_performance=None,
        testing_fallback_performance=None,
        practice_like_profile_label=None,
        practice_like_blend_weight=None,
        race_name="R4",
        prediction_year=None,
        drivers={"AAA": {"skill": 0.5}, "FFF": {"skill": 0.5}},
        cfg=_Cfg(),
        short_profile_weights={},
        fp_blend_weight=0.0,
        get_blended_team_strength_fn=lambda team, race: STRENGTH[team],
        compute_testing_profile_modifier_fn=lambda **_: (0.0, False),
        blend_team_strength_fn=lambda model, other, blend_weight: model,
        apply_testing_fallback_adjustment_fn=lambda **kwargs: kwargs["model_strengths"],
        resolve_effective_experience_tier_fn=lambda data, year: "veteran",
        extract_experience_total_races_fn=lambda data: None,
        get_learned_position_adjustment_fn=lambda **_: 0.0,
        get_team_seconds_slope_fn=lambda race: 4.0,
    )
    by_team = {record["team"]: record for record in records}
    assert by_team["A"]["team_strength"] == pytest.approx(0.9)
    assert by_team["A"]["team_strength_seconds_delta"] == pytest.approx(expected_a)
