"""Tests for background warmup precompute orchestration."""

import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.pipeline import warmup


def test_resolve_warmup_targets_keeps_current_gp_until_race_window_closes(patcher):
    now_utc = datetime(2026, 6, 14, 10, 0, tzinfo=UTC)
    barcelona_race_start = datetime(2026, 6, 14, 13, 0, tzinfo=UTC)
    austria_race_start = datetime(2026, 6, 28, 13, 0, tzinfo=UTC)
    schedule = pd.DataFrame(
        {
            "EventName": ["Barcelona Grand Prix", "Austrian Grand Prix"],
            "EventFormat": ["conventional", "conventional"],
            "EventDate": [
                datetime(2026, 6, 14, 0, 0, tzinfo=UTC),
                datetime(2026, 6, 28, 0, 0, tzinfo=UTC),
            ],
            "Session5DateUtc": [barcelona_race_start, austria_race_start],
        }
    )
    patcher.setattr(warmup.fastf1, "get_event_schedule", lambda year: schedule)

    targets = warmup._resolve_warmup_targets(2026, now_utc=now_utc, horizon_races=2)

    assert targets == warmup.WarmupTargets(
        anchor_race_name="Barcelona Grand Prix",
        anchor_is_sprint=False,
        target_races=("Barcelona Grand Prix", "Austrian Grand Prix"),
    )


def test_resolve_warmup_targets_advances_after_race_window_closes(patcher):
    now_utc = datetime(2026, 6, 14, 18, 0, tzinfo=UTC)
    barcelona_race_start = now_utc - timedelta(hours=5)
    austria_race_start = datetime(2026, 6, 28, 13, 0, tzinfo=UTC)
    schedule = pd.DataFrame(
        {
            "EventName": ["Barcelona Grand Prix", "Austrian Grand Prix"],
            "EventFormat": ["conventional", "conventional"],
            "EventDate": [
                datetime(2026, 6, 14, 0, 0, tzinfo=UTC),
                datetime(2026, 6, 28, 0, 0, tzinfo=UTC),
            ],
            "Session5DateUtc": [barcelona_race_start, austria_race_start],
        }
    )
    patcher.setattr(warmup.fastf1, "get_event_schedule", lambda year: schedule)

    targets = warmup._resolve_warmup_targets(2026, now_utc=now_utc, horizon_races=1)

    assert targets == warmup.WarmupTargets(
        anchor_race_name="Austrian Grand Prix",
        anchor_is_sprint=False,
        target_races=("Austrian Grand Prix",),
    )


def test_run_warmup_precompute_cycle_is_idempotent(patcher):
    """Second warmup run should reuse existing base/prediction payloads without recompute."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry", "rain"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)

    base_cache: dict[tuple[str, str, str, str, str], dict] = {}
    prediction_cache: dict[tuple[str, str, str, str, str], dict] = {}
    base_calls = {"compute": 0}
    weather_calls = {"compute": 0}
    horizon_calls: list[dict] = []

    def _base_key(kwargs: dict) -> tuple[str, str, str, str, str]:
        return (
            str(kwargs["year"]),
            str(kwargs["race_name"]),
            str(kwargs["checkpoint"]),
            str(kwargs["artifact_hash"]),
            str(kwargs["boundary_signature"]),
        )

    def _prediction_key(kwargs: dict) -> tuple[str, str, str, str, str]:
        return (
            str(kwargs["year"]),
            str(kwargs["race_name"]),
            str(kwargs["weather"]),
            str(kwargs["artifact_hash"]),
            str(kwargs["boundary_signature"]),
        )

    patcher.setattr(
        warmup,
        "load_precomputed_base_features",
        lambda **kwargs: base_cache.get(_base_key(kwargs)),
    )
    patcher.setattr(
        warmup,
        "save_precomputed_base_features",
        lambda **kwargs: base_cache.__setitem__(_base_key(kwargs), kwargs["base_features"]),
    )
    patcher.setattr(
        warmup,
        "load_precomputed_prediction",
        lambda **kwargs: prediction_cache.get(_prediction_key(kwargs)),
    )
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: prediction_cache.__setitem__(
            _prediction_key(kwargs), kwargs["prediction_results"]
        ),
    )
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: (
            base_calls.__setitem__("compute", base_calls["compute"] + 1),
            {
                "is_sprint": False,
                "qualifying": {"grid": []},
                "qualifying_grid_for_race": [],
                "race_input_confidence": 0.7,
                "timing": {"qualifying": 0.1},
            },
        )[1],
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: (
            weather_calls.__setitem__("compute", weather_calls["compute"] + 1),
            {"qualifying": {"grid": []}, "race": {"finish_order": []}},
        )[1],
    )
    patcher.setattr(
        warmup, "save_precompute_horizon_index", lambda **kwargs: horizon_calls.append(kwargs)
    )

    first = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)
    second = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert first.status == "success"
    assert first.base_generated == 1
    assert first.predictions_generated == 2
    assert first.ready_races == ["Bahrain Grand Prix"]
    assert second.status == "success"
    assert second.base_reused == 1
    assert second.predictions_reused == 2
    assert second.base_generated == 0
    assert second.predictions_generated == 0
    assert base_calls == {"compute": 1}
    assert weather_calls == {"compute": 2}
    assert len(horizon_calls) == 2
    assert horizon_calls[0]["race_boundaries"] == {"Bahrain Grand Prix": "boundary_sig"}


def test_run_warmup_precompute_cycle_refreshes_practice_before_hashing(patcher):
    """Warmup should refresh practice artifacts before deriving the precompute hash."""
    fixed_now = datetime(2026, 3, 13, 8, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Chinese Grand Prix",
            anchor_is_sprint=True,
            target_races=("Chinese Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="FP1",
                expected_checkpoint="FP1",
                latest_ready_checkpoint="FP1",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_fp1",
            )
        ),
    )
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: True)

    call_order: list[str] = []
    artifact_versions = {"car_characteristics::2026::car_characteristics": (37, "before")}

    def _refresh_anchor_practice_characteristics(**kwargs):
        del kwargs
        call_order.append("practice_refresh")
        artifact_versions["car_characteristics::2026::car_characteristics"] = (38, "after")
        return {
            "updated": True,
            "completed_fp_sessions": ["FP1"],
            "teams_updated": 10,
        }

    patcher.setattr(
        warmup,
        "_refresh_anchor_practice_characteristics",
        _refresh_anchor_practice_characteristics,
    )
    patcher.setattr(
        warmup,
        "get_artifact_versions",
        lambda year=2026: (call_order.append("artifact_versions"), dict(artifact_versions))[1],
    )
    patcher.setattr(
        warmup,
        "compute_artifact_hash",
        lambda versions: (
            f"artifact_hash_v{versions['car_characteristics::2026::car_characteristics'][0]}"
        ),
    )
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: {
            "is_sprint": True,
            "sprint_quali": {"grid": [], "grid_source": "PREDICTED"},
            "sprint_grid_for_race": [],
            "sprint_race_input_confidence": 0.7,
            "main_quali": {"grid": [], "grid_source": "PREDICTED"},
            "main_grid_for_race": [],
            "main_race_input_confidence": 0.7,
            "timing": {"sprint_quali": 0.1, "main_quali": 0.1},
        },
    )
    saved_prediction_hashes: list[str] = []
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: {
            "sprint_quali": {"grid": []},
            "sprint_race": {"finish_order": []},
            "main_quali": {"grid": []},
            "main_race": {"finish_order": []},
        },
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: saved_prediction_hashes.append(str(kwargs["artifact_hash"])),
    )
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert call_order[:2] == ["practice_refresh", "artifact_versions"]
    assert saved_prediction_hashes == ["artifact_hash_v38"]
    assert result.practice_updated is True
    assert result.practice_completed_sessions == ["FP1"]
    assert result.practice_teams_updated == 10


def test_run_warmup_precompute_cycle_learns_completed_races_before_hashing(patcher):
    """Next-race PRE warmup should use artifacts updated from completed races."""
    fixed_now = datetime(2026, 6, 15, 9, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 1,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
            "learn_completed_races_before_warmup": True,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Austrian Grand Prix",
            anchor_is_sprint=False,
            target_races=("Austrian Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_pre",
            )
        ),
    )
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)

    call_order: list[str] = []
    artifact_versions = {"car_characteristics::2026::car_characteristics": (7, "before")}

    def _auto_update_from_races(races_to_update=None, year=2026, progress_callback=None):
        del progress_callback, year
        call_order.append(f"learn:{','.join(races_to_update or [])}")
        artifact_versions["car_characteristics::2026::car_characteristics"] = (8, "after")
        return 1

    patcher.setattr(
        "src.utils.auto_updater.needs_update", lambda year=2026: (True, ["Barcelona Grand Prix"])
    )
    patcher.setattr("src.utils.auto_updater.auto_update_from_races", _auto_update_from_races)
    patcher.setattr(
        warmup,
        "get_artifact_versions",
        lambda year=2026: (call_order.append("artifact_versions"), dict(artifact_versions))[1],
    )
    patcher.setattr(
        warmup,
        "compute_artifact_hash",
        lambda versions: (
            f"artifact_hash_v{versions['car_characteristics::2026::car_characteristics'][0]}"
        ),
    )
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: {
            "is_sprint": False,
            "qualifying": {"grid": [], "grid_source": "PREDICTED"},
            "qualifying_grid_for_race": [],
            "race_input_confidence": 0.7,
            "timing": {"qualifying": 0.1},
        },
    )
    saved_prediction_hashes: list[str] = []
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: {
            "qualifying": {"grid": []},
            "race": {"finish_order": []},
        },
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: saved_prediction_hashes.append(str(kwargs["artifact_hash"])),
    )
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert result.race_learning_updated == 1
    assert call_order[:2] == ["learn:Barcelona Grand Prix", "artifact_versions"]
    assert saved_prediction_hashes == ["artifact_hash_v8"]


def _stub_cycle(patcher, *, targets, context=None, **settings):
    """Stub one warmup cycle down to its control flow, with nothing stored yet."""
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {"horizon_races": 3, "weather_scenarios": ["dry"], **settings},
    )
    patcher.setattr(warmup, "_resolve_warmup_targets", lambda year, now_utc, horizon_races: targets)
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda **kwargs: (
            context or warmup.CheckpointContext("PRE", "PRE", "PRE", True, "ready", "sig_pre")
        ),
    )
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(warmup, "_stage_seed_season", lambda ctx: None)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "build_checkpoint_overlay_predictor", lambda **kwargs: object())
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: {"timing": {}})
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "compute_weather_predictions", lambda *args, **kwargs: {})
    patcher.setattr(warmup, "save_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)
    patcher.setattr(warmup, "_save_warmup_prediction_to_logger", lambda **kwargs: None)


_AUSTRIA = warmup.WarmupTargets("Austrian Grand Prix", False, ("Austrian Grand Prix",))


def test_a_race_that_cannot_be_learned_does_not_stop_the_forecasts(patcher):
    """One bad race used to return not_ready for every forecast, on a green run."""
    _stub_cycle(patcher, targets=_AUSTRIA, learn_completed_races_before_warmup=True)
    patcher.setattr(
        "src.utils.auto_updater.needs_update", lambda year=2026: (True, ["Barcelona Grand Prix"])
    )
    patcher.setattr("src.utils.auto_updater.auto_update_from_races", lambda **kwargs: 0)

    result = warmup.run_warmup_precompute_cycle(
        2026, now_utc=datetime(2026, 6, 15, 9, 0, tzinfo=UTC)
    )

    assert result.ready_races == ["Austrian Grand Prix"]
    assert result.predictions_generated == 1
    assert result.race_learning_pending == ["Barcelona Grand Prix"]
    assert result.status == "partial_success"
    assert any("Barcelona Grand Prix" in error for error in result.errors)


def test_a_later_race_at_an_unknown_circuit_is_skipped_alone(patcher):
    targets = warmup.WarmupTargets(
        "Austrian Grand Prix", False, ("Austrian Grand Prix", "Kyalami Grand Prix")
    )
    _stub_cycle(patcher, targets=targets)

    result = warmup.run_warmup_precompute_cycle(
        2026, now_utc=datetime(2026, 6, 15, 9, 0, tzinfo=UTC)
    )

    assert result.ready_races == ["Austrian Grand Prix"]
    assert result.status == "partial_success"
    assert any(error.startswith("Kyalami Grand Prix [circuit]") for error in result.errors)


@pytest.mark.parametrize("learned", [1, 0])
def test_a_late_last_race_is_learned_after_the_season(patcher, learned):
    """With no race left the run returned before learning, so a late result was never used."""
    _stub_cycle(patcher, targets=None, learn_completed_races_before_warmup=True)
    calls: list[str] = []
    patcher.setattr(
        "src.utils.auto_updater.needs_update",
        lambda year=2026: (bool(learned), ["Abu Dhabi Grand Prix"][:learned]),
    )
    patcher.setattr(
        "src.utils.auto_updater.auto_update_from_races",
        lambda races_to_update, year: calls.append(races_to_update[0]) or 1,
    )
    for stage in ("team_race_pace", "team_strength_mapping", "car_track_traits"):
        patcher.setattr(
            warmup, f"_stage_refresh_{stage}", lambda ctx, stage=stage: calls.append(stage)
        )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=datetime(2026, 12, 8, tzinfo=UTC))

    assert result.reason == "no_upcoming_races"
    if learned:
        assert result.status == "success"
        assert calls == [
            "Abu Dhabi Grand Prix",
            "team_race_pace",
            "team_strength_mapping",
            "car_track_traits",
        ]
    else:
        assert result.status == "nothing_to_do"
        assert calls == []


def test_an_unreachable_or_empty_calendar_is_not_a_finished_season(patcher):
    def resolve(schedule):
        patcher.setattr(warmup.fastf1, "get_event_schedule", schedule)
        return warmup._resolve_warmup_targets(
            2026, now_utc=datetime(2026, 12, 20, tzinfo=UTC), horizon_races=1
        )

    def unreachable(year):
        raise ValueError("Failed to load any schedule data.")

    past = pd.DataFrame(
        {
            "EventName": ["Abu Dhabi Grand Prix"],
            "EventFormat": ["conventional"],
            "EventDate": [datetime(2026, 12, 6, tzinfo=UTC)],
        }
    )
    with pytest.raises(ValueError, match="schedule data"):
        resolve(unreachable)
    with pytest.raises(RuntimeError, match="no dated races"):
        resolve(lambda year: past.iloc[:0])
    assert resolve(lambda year: past) is None


@pytest.mark.parametrize(("hours", "reason"), [(3, "FP1_not_ready"), (4, "FP1_overdue")])
def test_session_data_is_overdue_four_hours_after_the_start(patcher, hours, reason):
    start = datetime(2026, 6, 26, 11, 30, tzinfo=UTC)
    patcher.setattr(
        warmup,
        "build_event_boundary_snapshot",
        lambda **kwargs: {
            "has_schedule_data": True,
            "session_schedule": {"FP1": start.isoformat()},
            "session_completion": {"FP1": False},
        },
    )
    patcher.setattr(warmup, "boundary_signature", lambda snapshot: "sig")

    context = warmup._resolve_checkpoint_context(
        year=2026,
        race_name="Austrian Grand Prix",
        is_sprint=False,
        now_utc=start + timedelta(hours=hours),
        session_detector=object(),
    )

    assert (context.checkpoint_ready, context.reason) == (False, reason)


def test_the_run_saves_the_start_times_scoring_reads(patcher, tmp_path):
    """Only a Streamlit page view saved them, so scoring lost its deadline without one."""
    from src.pipeline import update_flow
    from src.utils import accuracy_targets

    state_file = tmp_path / "boundary.json"
    patcher.setattr(update_flow, "_EVENT_BOUNDARY_STATE_FILE", state_file)
    patcher.setattr(accuracy_targets, "_EVENT_BOUNDARY_STATE_PATH", state_file)
    start = datetime(2027, 3, 13, 16, 0, tzinfo=UTC)
    snapshot = {
        "has_schedule_data": True,
        "session_schedule": {"Q": start.isoformat()},
        "session_completion": {"Q": False},
    }
    patcher.setattr(warmup, "build_event_boundary_snapshot", lambda **kwargs: snapshot)

    def resolve(summary):
        warmup._resolve_checkpoint_context(
            year=2027,
            race_name="Bahrain Grand Prix",
            is_sprint=True,
            now_utc=start - timedelta(days=30),
            session_detector=object(),
            summary=summary,
        )
        return accuracy_targets._scheduled_session_start(
            year=2027, race_name="Bahrain Grand Prix", session_name="Q"
        )

    summary = warmup.WarmupSummary(year=2027, status="success")
    assert resolve(None) is None  # a dry run writes nothing
    assert resolve(summary) == start
    snapshot = {**snapshot, "session_schedule": {"Q": ""}}
    assert resolve(summary) == start  # an empty schedule keeps the saved times

    def save_fails(*args):
        raise RuntimeError("store down")

    snapshot = {**snapshot, "session_schedule": {"Q": start.isoformat()}}
    patcher.setattr(warmup, "save_event_boundary", save_fails)
    resolve(summary)
    assert summary.errors == ["Bahrain Grand Prix [session start times]: store down"]


@pytest.mark.parametrize(
    ("reason", "status"),
    [
        ("FP1_not_ready", "not_ready"),
        ("FP1_overdue", "partial_success"),
        ("schedule_unavailable", "partial_success"),
    ],
)
def test_waiting_for_a_session_is_normal_until_its_data_is_overdue(patcher, reason, status):
    context = warmup.CheckpointContext("FP1", "FP1", "PRE", False, reason, "sig")
    _stub_cycle(patcher, targets=_AUSTRIA, context=context)
    patcher.setattr(warmup, "_record_not_ready_status", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=datetime(2026, 6, 26, tzinfo=UTC))

    assert result.status == status
    assert bool(result.errors) is (status == "partial_success")


def test_a_lost_forecast_save_is_reported(patcher):
    """No page view saves the forecast any more, so the run must say when its save fails."""
    _stub_cycle(patcher, targets=_AUSTRIA)

    def save_fails(**kwargs):
        raise RuntimeError("store down")

    patcher.setattr(warmup, "_save_warmup_prediction_to_logger", save_fails)
    patcher.setattr(warmup, "record_served_forecast", lambda **kwargs: "table missing")

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=datetime(2026, 6, 15, tzinfo=UTC))

    assert result.ready_races == ["Austrian Grand Prix"]
    assert result.errors == [
        "Austrian Grand Prix [dry] forecast record: table missing",
        "Austrian Grand Prix [dry] accuracy save: store down",
    ]


def test_run_warmup_precompute_cycle_reconciles_accuracy_when_enabled(patcher):
    """Warmup should refresh completed-race accuracy after precompute writes."""
    from src.systems import session_automation

    fixed_now = datetime(2026, 5, 4, 12, 0, tzinfo=UTC)
    calls: list[dict] = []

    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
            "reconcile_accuracy_after_warmup": True,
            "accuracy_reconcile_lookback_days": 9,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Canadian Grand Prix",
            anchor_is_sprint=False,
            target_races=(),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    def _reconcile_completed_prediction_accuracy(**kwargs):
        calls.append(kwargs)
        return ["Miami Grand Prix::1"], 4

    patcher.setattr(
        session_automation,
        "reconcile_completed_prediction_accuracy",
        _reconcile_completed_prediction_accuracy,
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert result.reconciled_actuals == ["Miami Grand Prix::1"]
    assert result.accuracy_snapshots == 4
    assert len(calls) == 1
    assert calls[0]["year"] == 2026
    assert calls[0]["lookback_days"] == 9
    assert calls[0]["lookahead_days"] == 0


def test_run_warmup_precompute_cycle_reconciles_accuracy_without_upcoming_races(patcher):
    """Final-race accuracy should still refresh when the warmup horizon is empty."""
    from src.systems import session_automation

    fixed_now = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
    calls: list[dict] = []

    class _Detector:
        """Stub detector passed through to the reconciler."""

    patcher.setattr(warmup, "SessionDetector", _Detector)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "reconcile_accuracy_after_warmup": True,
            "accuracy_reconcile_lookback_days": 14,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: None,
    )

    def _reconcile_completed_prediction_accuracy(**kwargs):
        calls.append(kwargs)
        return ["Abu Dhabi Grand Prix::2"], 8

    patcher.setattr(
        session_automation,
        "reconcile_completed_prediction_accuracy",
        _reconcile_completed_prediction_accuracy,
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert result.reason == "no_upcoming_races"
    assert result.reconciled_actuals == ["Abu Dhabi Grand Prix::2"]
    assert result.accuracy_snapshots == 8
    assert isinstance(calls[0]["session_detector"], _Detector)


def test_run_warmup_precompute_cycle_skips_target_with_unknown_weekend_type(patcher):
    """Warmup should skip a target race when its weekend format cannot be resolved."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix", "Emilia Romagna Grand Prix"),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature=f"{race_name}-sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)

    def _is_sprint_weekend(year, race_name):
        if race_name == "Emilia Romagna Grand Prix":
            raise ValueError("missing schedule row")
        return False

    patcher.setattr(warmup, "is_sprint_weekend", _is_sprint_weekend)

    result = warmup.run_warmup_precompute_cycle(
        2026,
        now_utc=fixed_now,
        dry_run=True,
        verify_db_writes=False,
    )

    assert result.status == "partial_success"
    assert result.ready_races == ["Bahrain Grand Prix"]
    assert [context["race_name"] for context in result.target_contexts] == ["Bahrain Grand Prix"]
    assert any("Emilia Romagna Grand Prix [weekend_format]" in error for error in result.errors)


def test_run_warmup_precompute_cycle_returns_quickly_when_checkpoint_not_ready(patcher):
    """Warmup should skip compute work when the target checkpoint is not ready."""
    fixed_now = datetime(2026, 3, 6, 8, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry", "rain"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="FP1",
                expected_checkpoint="FP1",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=False,
                reason="FP1_not_ready",
                boundary_signature="boundary_sig",
            )
        ),
    )

    status_heartbeats: list[dict] = []
    patcher.setattr(
        warmup,
        "_record_not_ready_status",
        lambda year, anchor_race_name, context, now_utc: status_heartbeats.append(
            {
                "year": year,
                "anchor_race_name": anchor_race_name,
                "reason": context.reason,
            }
        ),
    )
    patcher.setattr(
        warmup,
        "get_artifact_versions",
        lambda year=2026: (_ for _ in ()).throw(AssertionError("Should not compute artifacts")),
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "not_ready"
    assert result.reason == "FP1_not_ready"
    assert result.base_generated == 0
    assert result.predictions_generated == 0
    assert status_heartbeats == [
        {
            "year": 2026,
            "anchor_race_name": "Bahrain Grand Prix",
            "reason": "FP1_not_ready",
        }
    ]


def test_run_warmup_precompute_cycle_uses_target_race_boundary_signatures(patcher):
    """Future race predictions should be keyed by each target race boundary state."""
    fixed_now = datetime(2026, 3, 6, 9, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix", "Saudi Arabian Grand Prix"),
        ),
    )

    def _checkpoint_context(year, race_name, is_sprint, now_utc, session_detector, summary):
        del year, is_sprint, now_utc, session_detector, summary
        if race_name == "Bahrain Grand Prix":
            return warmup.CheckpointContext(
                checkpoint="FP1",
                expected_checkpoint="FP1",
                latest_ready_checkpoint="FP1",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_anchor",
            )
        return warmup.CheckpointContext(
            checkpoint="PRE",
            expected_checkpoint="PRE",
            latest_ready_checkpoint="PRE",
            checkpoint_ready=True,
            reason="ready",
            boundary_signature="sig_future",
        )

    patcher.setattr(warmup, "_resolve_checkpoint_context", _checkpoint_context)
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: {
            "is_sprint": False,
            "qualifying": {"grid": []},
            "qualifying_grid_for_race": [],
            "race_input_confidence": 0.7,
            "timing": {"qualifying": 0.1},
        },
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: {
            "qualifying": {"grid": []},
            "race": {"finish_order": []},
        },
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})

    saved_prediction_keys: list[tuple[str, str]] = []
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: saved_prediction_keys.append(
            (kwargs["race_name"], kwargs["boundary_signature"])
        ),
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert ("Bahrain Grand Prix", "sig_anchor") in saved_prediction_keys
    assert ("Saudi Arabian Grand Prix", "sig_future") in saved_prediction_keys


def test_run_warmup_precompute_cycle_uses_checkpoint_overlay_predictor_for_target_compute(
    patcher,
):
    """Warmup should reuse one checkpoint-aware predictor across base and weather compute."""
    fixed_now = datetime(2026, 3, 6, 9, 0, tzinfo=UTC)
    base_predictor = object()
    overlay_predictor = object()
    base_predictor_calls: list[object] = []
    weather_predictor_calls: list[object] = []
    overlay_calls: list[dict[str, object]] = []

    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="FP1",
                expected_checkpoint="FP1",
                latest_ready_checkpoint="FP1",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_anchor",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: base_predictor)
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "build_checkpoint_overlay_predictor",
        lambda **kwargs: overlay_calls.append(dict(kwargs)) or overlay_predictor,
    )
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: (
            base_predictor_calls.append(kwargs["predictor"]),
            {
                "is_sprint": False,
                "qualifying": {"grid": []},
                "qualifying_grid_for_race": [],
                "race_input_confidence": 0.7,
                "timing": {"qualifying": 0.1},
            },
        )[1],
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: (
            weather_predictor_calls.append(predictor),
            {"qualifying": {"grid": []}, "race": {"finish_order": []}},
        )[1],
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert overlay_calls == [
        {
            "base_predictor": base_predictor,
            "year": 2026,
            "race_name": "Bahrain Grand Prix",
            "checkpoint_session": "FP1",
            "is_sprint": False,
        }
    ]
    assert base_predictor_calls == [overlay_predictor]
    assert weather_predictor_calls == [overlay_predictor]


def test_run_warmup_precompute_cycle_dry_run_plans_without_writes(patcher):
    """Dry-run should report planned work without compute/persistence side effects."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry", "rain"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(
        warmup,
        "_refresh_anchor_practice_characteristics",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("practice refresh should not run in dry-run")
        ),
    )
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)

    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("compute_base_features should not run in dry-run")
        ),
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("compute_weather_predictions should not run in dry-run")
        ),
    )
    patcher.setattr(
        warmup,
        "save_precomputed_base_features",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("save_precomputed_base_features should not run in dry-run")
        ),
    )
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("save_precomputed_prediction should not run in dry-run")
        ),
    )
    patcher.setattr(
        warmup,
        "save_precompute_horizon_index",
        lambda **kwargs: (_ for _ in ()).throw(
            AssertionError("save_precompute_horizon_index should not run in dry-run")
        ),
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now, dry_run=True)

    assert result.status == "dry_run"
    assert result.dry_run is True
    assert result.base_generated == 1
    assert result.predictions_generated == 2
    assert result.ready_races == ["Bahrain Grand Prix"]


def test_run_warmup_precompute_cycle_reports_db_verification_warning_on_missing_readback(patcher):
    """Warmup should report DB verification warning when read-back cannot find saved record."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "_can_verify_db_writes", lambda: True)
    patcher.setattr(warmup, "_verify_runtime_state_record", lambda namespace, state_key: False)
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: {
            "is_sprint": False,
            "qualifying": {"grid": []},
            "qualifying_grid_for_race": [],
            "race_input_confidence": 0.7,
            "timing": {"qualifying": 0.1},
        },
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: {
            "qualifying": {"grid": []},
            "race": {"finish_order": []},
        },
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert result.db_verification_warnings


def test_run_warmup_precompute_cycle_backfills_prediction_logger_from_reused_prediction(patcher):
    """Warmup should mirror reused precomputed payloads into PredictionLogger once."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    saved_predictions: list[dict[str, object]] = []
    seen_sessions: set[tuple[int, str, str]] = set()

    class _Logger:
        def has_prediction_for_session(self, year: int, race_name: str, session_name: str) -> bool:
            return (int(year), str(race_name), str(session_name).strip().upper()) in seen_sessions

        def save_prediction(self, **kwargs):
            session_key = (
                int(kwargs["year"]),
                str(kwargs["race_name"]),
                str(kwargs["session_name"]).strip().upper(),
            )
            seen_sessions.add(session_key)
            saved_predictions.append(dict(kwargs))

    patcher.setattr(warmup, "PredictionLogger", _Logger)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="FP1",
                expected_checkpoint="FP1",
                latest_ready_checkpoint="FP1",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda artifact_versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)
    patcher.setattr(
        warmup,
        "load_precomputed_base_features",
        lambda **kwargs: {
            "is_sprint": False,
            "qualifying": {"grid": []},
            "qualifying_grid_for_race": [],
            "race_input_confidence": 0.7,
            "timing": {"qualifying": 0.1},
        },
    )
    patcher.setattr(
        warmup,
        "load_precomputed_prediction",
        lambda **kwargs: {
            "qualifying": {
                "grid": [
                    {"position": 1, "driver": "RUS", "team": "Mercedes"},
                    {"position": 2, "driver": "LEC", "team": "Ferrari"},
                ],
                "result_mode": "PREDICTED",
                "grid_source": "PREDICTED",
            },
            "race": {
                "finish_order": [
                    {"position": 1, "driver": "RUS", "team": "Mercedes"},
                    {"position": 2, "driver": "LEC", "team": "Ferrari"},
                ],
                "result_mode": "PREDICTED",
                "grid_source": "PREDICTED",
            },
        },
    )
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("compute_base_features should not run when base features are cached")
        ),
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("compute_weather_predictions should not run when prediction is cached")
        ),
    )
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)
    recorded: list[dict[str, object]] = []
    patcher.setattr(warmup, "record_served_forecast", lambda **kwargs: recorded.append(kwargs))

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "success"
    assert result.predictions_reused == 1
    # A reused payload is offered to the forecast record too, so a failed write is retried.
    assert [(r["checkpoint"], r["weather"]) for r in recorded] == [("FP1", "dry")]
    assert len(saved_predictions) == 1
    assert saved_predictions[0]["session_name"] == "FP1"
    assert saved_predictions[0]["metadata"]["source"] == "warmup_precompute"
    assert saved_predictions[0]["target_predictions"]


def test_run_warmup_precompute_cycle_returns_locked_when_another_worker_holds_lock(patcher):
    """Warmup should skip compute work when a DB-backed lock is held by another worker."""
    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: True)
    patcher.setattr(
        warmup,
        "RuntimeStateStore",
        lambda: type(
            "_LockingStore",
            (),
            {
                "acquire_lock": staticmethod(
                    lambda lock_key, owner_id, ttl_seconds=900: False  # noqa: ARG005
                ),
                "release_lock": staticmethod(
                    lambda lock_key, owner_id: (_ for _ in ()).throw(
                        AssertionError("release_lock should not run when lock is not acquired")
                    )
                ),
            },
        )(),
    )
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry", "rain"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Bahrain Grand Prix",
            anchor_is_sprint=False,
            target_races=("Bahrain Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="boundary_sig",
            )
        ),
    )
    patcher.setattr(
        warmup,
        "get_artifact_versions",
        lambda year=2026: (_ for _ in ()).throw(
            AssertionError("get_artifact_versions should not run when lock is held")
        ),
    )

    result = warmup.run_warmup_precompute_cycle(2026, now_utc=fixed_now)

    assert result.status == "locked"
    assert result.reason == "another_worker_holds_lock"


def test_compute_base_features_uses_completed_q_as_race_input(patcher):
    """Warmup base features should close qualifying and use actual Q for the race."""

    class _Predictor:
        def __init__(self):
            self.qualifying_kwargs = None

        def predict_qualifying(self, **kwargs):
            self.qualifying_kwargs = kwargs
            return {
                "grid": [{"position": 1, "driver": "NOR", "team": "McLaren"}],
                "data_confidence_score": 0.9,
                "data_source": "FP3 short-stint",
            }

    predictor = _Predictor()

    patcher.setattr(
        warmup,
        "fetch_actual_competitive_results_if_completed",
        lambda year, race_name, session_name: (
            ([{"position": 1, "driver": "RUS", "team": "Mercedes"}], "ACTUAL")
            if session_name == "Q"
            else (None, "INCOMPLETE")
        ),
    )
    patcher.setattr(
        warmup,
        "fetch_grid_if_available",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("fetch_grid_if_available should not run when Q actuals are resolved")
        ),
    )

    result = warmup.compute_base_features(
        2026,
        "Australian Grand Prix",
        "Q",
        "artifact_hash",
        "boundary_signature",
        predictor=predictor,
        is_sprint=False,
    )

    assert predictor.qualifying_kwargs is None
    assert result["qualifying"]["grid_source"] == "ACTUAL"
    assert result["qualifying"]["result_mode"] == "ACTUAL"
    assert result["qualifying"]["grid"][0]["driver"] == "RUS"
    assert result["qualifying_grid_for_race"][0]["driver"] == "RUS"
    assert result["race_input_confidence"] == pytest.approx(1.0)


def test_compute_base_features_uses_stored_checkpoint_profiles_for_qualifying(patcher):
    """Warmup should pin qualifying inference to the stored checkpoint profile state."""

    class _Predictor:
        def __init__(self):
            self.qualifying_kwargs = None

        def predict_qualifying(self, **kwargs):
            self.qualifying_kwargs = kwargs
            return {
                "grid": [{"position": 1, "driver": "NOR", "team": "McLaren"}],
                "data_confidence_score": 0.9,
                "data_source": "FP3 short-stint",
            }

    predictor = _Predictor()

    patcher.setattr(
        warmup,
        "fetch_actual_competitive_results_if_completed",
        lambda year, race_name, session_name: (None, "INCOMPLETE"),
    )
    patcher.setattr(
        warmup,
        "fetch_grid_if_available",
        lambda year, race_name, session_name, predicted_grid: (predicted_grid, "PREDICTED"),
    )

    warmup.compute_base_features(
        2026,
        "Australian Grand Prix",
        "FP3",
        "artifact_hash",
        "boundary_signature",
        predictor=predictor,
        is_sprint=False,
    )

    assert predictor.qualifying_kwargs is not None
    assert predictor.qualifying_kwargs["practice_signal_mode"] == "stored_profiles"
    assert predictor.qualifying_kwargs["checkpoint_session_name"] == "FP3"


def test_compute_weather_predictions_uses_actual_sprint_race_after_completion(patcher):
    """Warmup weather overlays should not regenerate completed sprint races."""

    class _Predictor:
        def predict_sprint_race(self, **kwargs):
            raise AssertionError("predict_sprint_race should not run for completed sprint race")

        def predict_race(self, **kwargs):
            return {"finish_order": [{"position": 1, "driver": "NOR", "team": "McLaren"}]}

    patcher.setattr(
        warmup,
        "fetch_actual_competitive_results_if_completed",
        lambda year, race_name, session_name: (
            ([{"position": 1, "driver": "RUS", "team": "Mercedes"}], "ACTUAL")
            if session_name == "Sprint"
            else (None, "INCOMPLETE")
        ),
    )

    result = warmup.compute_weather_predictions(
        {
            "is_sprint": True,
            "sprint_quali": {"grid_source": "ACTUAL"},
            "sprint_grid_for_race": [{"position": 1, "driver": "RUS", "team": "Mercedes"}],
            "sprint_race_input_confidence": 1.0,
            "main_quali": {"grid_source": "PREDICTED"},
            "main_grid_for_race": [{"position": 1, "driver": "NOR", "team": "McLaren"}],
            "main_race_input_confidence": 0.7,
            "timing": {"sprint_quali": 0.1, "main_quali": 0.1},
        },
        "dry",
        predictor=_Predictor(),
        year=2026,
        target_race="Chinese Grand Prix",
    )

    assert result["sprint_race"]["result_mode"] == "ACTUAL"
    assert "no penalties applied" in result["sprint_race"]["starting_grid_note"].lower()


def test_compute_weather_predictions_passes_sprint_race_input_confidence(patcher):
    """Warmup sprint simulations should receive the stored sprint input confidence."""

    class _Predictor:
        def __init__(self):
            self.sprint_kwargs = None

        def predict_sprint_race(self, **kwargs):
            self.sprint_kwargs = kwargs
            return {"finish_order": [{"position": 1, "driver": "NOR", "team": "McLaren"}]}

        def predict_race(self, **kwargs):
            return {"finish_order": [{"position": 1, "driver": "NOR", "team": "McLaren"}]}

    predictor = _Predictor()

    patcher.setattr(
        warmup,
        "fetch_actual_competitive_results_if_completed",
        lambda year, race_name, session_name: (None, "INCOMPLETE"),
    )

    warmup.compute_weather_predictions(
        {
            "is_sprint": True,
            "sprint_quali": {"grid_source": "PREDICTED"},
            "sprint_grid_for_race": [{"position": 1, "driver": "NOR", "team": "McLaren"}],
            "sprint_race_input_confidence": 0.58,
            "main_quali": {"grid_source": "PREDICTED"},
            "main_grid_for_race": [{"position": 1, "driver": "NOR", "team": "McLaren"}],
            "main_race_input_confidence": 0.72,
            "timing": {"sprint_quali": 0.1, "main_quali": 0.1},
        },
        "dry",
        predictor=predictor,
        year=2026,
        target_race="Chinese Grand Prix",
    )

    assert predictor.sprint_kwargs is not None
    assert predictor.sprint_kwargs["input_confidence"] == pytest.approx(0.58)


def test_run_warmup_precompute_cycle_hard_fails_on_unregistered_circuit(patcher):
    """An unrecognised circuit must abort the warmup so the registry is updated first."""
    from src.data.circuit_registry import CircuitResolutionError

    fixed_now = datetime(2026, 3, 5, 12, 0, tzinfo=UTC)
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", lambda **kwargs: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 3,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="Kyalami Grand Prix",
            anchor_is_sprint=False,
            target_races=("Kyalami Grand Prix",),
        ),
    )

    with pytest.raises(CircuitResolutionError, match="Kyalami"):
        warmup.run_warmup_precompute_cycle(
            2026, now_utc=fixed_now, dry_run=True, verify_db_writes=False
        )


def test_warmup_gate_rejects_a_known_race_at_an_unregistered_venue(patcher):
    """A known GP name at an unknown venue is a moved race: stop instead of using old data."""
    from src.data.circuit_registry import CircuitResolutionError

    patcher.setattr(
        "src.utils.schedule_location.location_for_race",
        lambda year, race_name: "Somewhere New",
    )

    with pytest.raises(CircuitResolutionError, match="Somewhere New"):
        warmup._validate_target_circuits(("Qatar Grand Prix",), 2026)


def test_warmup_gate_accepts_2026_bahrain_at_sepang(patcher):
    patcher.setattr(
        "src.utils.schedule_location.location_for_race",
        lambda year, race_name: "Kuala Lumpur",
    )

    warmup._validate_target_circuits(("Bahrain Grand Prix",), 2026)


class _PreLogger:
    """Stand-in logger holding one PRE forecast."""

    def __init__(self, predicted_at: str, model_version: str):
        self.metadata = {"predicted_at": predicted_at, "model_version": model_version}

    def load_prediction(self, year, race_name, session_name):
        del year, race_name, session_name
        return {"metadata": dict(self.metadata)}


def _pre_schedule():
    import pandas as pd

    return pd.DataFrame(
        [
            {
                "EventName": "Singapore Grand Prix",
                "Session1DateUtc": pd.Timestamp("2026-10-09 08:30"),
                "Session5DateUtc": pd.Timestamp("2026-10-11 12:00"),
            },
            {
                "EventName": "United States Grand Prix",
                "Session1DateUtc": pd.Timestamp("2026-10-23 17:30"),
                "Session5DateUtc": pd.Timestamp("2026-10-25 20:00"),
            },
        ]
    )


@pytest.mark.parametrize(
    ("checkpoint", "predicted_at", "version", "now", "expected"),
    [
        # Logged before the Singapore race finished: refresh it.
        ("PRE", "2026-09-13T17:04:13+00:00", None, "2026-10-12T09:00:00+00:00", True),
        # Logged on an older model version: refresh it.
        ("PRE", "2026-10-12T09:00:00+00:00", "2.9", "2026-10-13T09:00:00+00:00", True),
        # Current version, no race since: keep it.
        ("PRE", "2026-10-12T09:00:00+00:00", None, "2026-10-13T09:00:00+00:00", False),
        # The weekend has started: PRE is frozen, however old.
        ("PRE", "2026-09-13T17:04:13+00:00", "2.9", "2026-10-23T18:00:00+00:00", False),
        # Later checkpoints are never replaced.
        ("FP1", "2026-09-13T17:04:13+00:00", "2.9", "2026-10-12T09:00:00+00:00", False),
        ("SQ", "2026-09-13T17:04:13+00:00", "2.9", "2026-10-12T09:00:00+00:00", False),
        ("Q", "2026-09-13T17:04:13+00:00", "2.9", "2026-10-12T09:00:00+00:00", False),
    ],
)
def test_logged_pre_forecast_is_refreshed_only_before_the_weekend(
    patcher, checkpoint, predicted_at, version, now, expected
):
    from datetime import datetime

    patcher.setattr(warmup.fastf1, "get_event_schedule", lambda year: _pre_schedule())
    current = warmup.get_model_version()

    stale = warmup._logged_pre_is_stale(
        _PreLogger(predicted_at, version or current),
        year=2026,
        race_name="United States Grand Prix",
        checkpoint_session=checkpoint,
        now_utc=datetime.fromisoformat(now),
    )

    assert stale is expected


@pytest.mark.parametrize(
    ("logged_hash", "now", "expected"),
    [
        # Same inputs as logged: keep it.
        ("hash_a", "2026-10-13T09:00:00+00:00", False),
        # Inputs changed (data, snapshot or prediction code): refresh it.
        ("hash_old", "2026-10-13T09:00:00+00:00", True),
        # Logged before hashes were recorded: refresh once.
        (None, "2026-10-13T09:00:00+00:00", True),
        # The weekend has started: frozen whatever changed.
        ("hash_old", "2026-10-23T18:00:00+00:00", False),
    ],
)
def test_logged_pre_forecast_is_refreshed_when_its_inputs_change(
    patcher, logged_hash, now, expected
):
    from datetime import datetime

    patcher.setattr(warmup.fastf1, "get_event_schedule", lambda year: _pre_schedule())
    logged = _PreLogger("2026-10-12T09:00:00+00:00", warmup.get_model_version())
    if logged_hash is not None:
        logged.metadata["artifact_hash"] = logged_hash

    stale = warmup._logged_pre_is_stale(
        logged,
        year=2026,
        race_name="United States Grand Prix",
        checkpoint_session="PRE",
        now_utc=datetime.fromisoformat(now),
        artifact_hash="hash_a",
    )

    assert stale is expected


def test_practice_refresh_failure_still_saves_forecasts(patcher):
    """A practice data outage (FastF1 #978, Oct 2026) must not stop the forecasts."""
    patcher.setattr(warmup, "should_write_to_db", lambda: False)
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {
            "enabled": True,
            "horizon_races": 1,
            "weather_scenarios": ["dry"],
            "max_file_entries": 2048,
        },
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="United States Grand Prix",
            anchor_is_sprint=False,
            target_races=("United States Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_pre",
            )
        ),
    )
    patcher.setattr(warmup, "is_sprint_weekend", lambda year, race_name: False)

    def _practice_outage(**kwargs):
        raise ValueError("No loadable sessions found. RateLimitExceededError: any API: 500 calls/h")

    patcher.setattr(warmup, "_refresh_anchor_practice_characteristics", _practice_outage)
    patcher.setattr(warmup, "get_artifact_versions", lambda year=2026: {"k": (1, "ts")})
    patcher.setattr(warmup, "compute_artifact_hash", lambda versions: "artifact_hash")
    patcher.setattr(warmup, "_load_predictor", lambda artifact_versions, year: object())
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "compute_base_features",
        lambda *args, **kwargs: {
            "is_sprint": False,
            "main_quali": {"grid": [], "grid_source": "PREDICTED"},
            "main_grid_for_race": [],
            "main_race_input_confidence": 0.7,
            "timing": {"main_quali": 0.1},
        },
    )
    patcher.setattr(
        warmup,
        "compute_weather_predictions",
        lambda base_features, weather, predictor, year, target_race: {
            "main_quali": {"grid": []},
            "main_race": {"finish_order": []},
        },
    )
    saved: list[str] = []
    patcher.setattr(warmup, "save_precomputed_base_features", lambda **kwargs: None)
    patcher.setattr(
        warmup,
        "save_precomputed_prediction",
        lambda **kwargs: saved.append(str(kwargs["race_name"])),
    )
    patcher.setattr(warmup, "save_precompute_horizon_index", lambda **kwargs: None)

    result = warmup.run_warmup_precompute_cycle(
        2026, now_utc=datetime(2026, 10, 17, 17, 0, tzinfo=UTC)
    )

    assert saved == ["United States Grand Prix"]
    assert result.status == "partial_success"
    assert result.practice_updated is False
    assert any("practice refresh" in error for error in result.errors)


@pytest.mark.parametrize(
    ("render_env", "expected_call"),
    [("true", "take_over_lock"), ("", "acquire_lock")],
)
def test_warmup_lock_is_taken_over_only_from_an_earlier_cron_run(
    patcher, monkeypatch, render_env, expected_call
):
    """A cancelled cron run cannot release its lock (2026-10-17 21:06 left one for 90 min).

    Render runs one cron instance at a time, so on Render a lock held by an earlier cron
    run is dead and taken over. Anywhere else the lock is respected.
    """
    monkeypatch.setenv("RENDER", render_env)
    calls: list[tuple[str, str, str]] = []

    class _Store:
        def acquire_lock(self, lock_key, owner_id, ttl_seconds=900):
            calls.append(("acquire_lock", owner_id, ""))
            return False

        def take_over_lock(self, lock_key, owner_id, *, holder_prefix, ttl_seconds=900):
            calls.append(("take_over_lock", owner_id, holder_prefix))
            return False

    patcher.setattr(warmup, "RuntimeStateStore", _Store)
    patcher.setattr(warmup, "should_write_to_db", lambda: True)
    patcher.setattr(warmup, "_validate_target_circuits", lambda races, year: {})
    patcher.setattr(
        warmup,
        "get_prediction_precompute_config",
        lambda: {"enabled": True, "horizon_races": 1, "weather_scenarios": ["dry"]},
    )
    patcher.setattr(
        warmup,
        "_resolve_warmup_targets",
        lambda year, now_utc, horizon_races: warmup.WarmupTargets(
            anchor_race_name="United States Grand Prix",
            anchor_is_sprint=False,
            target_races=("United States Grand Prix",),
        ),
    )
    patcher.setattr(
        warmup,
        "_resolve_checkpoint_context",
        lambda year, race_name, is_sprint, now_utc, session_detector, summary: (
            warmup.CheckpointContext(
                checkpoint="PRE",
                expected_checkpoint="PRE",
                latest_ready_checkpoint="PRE",
                checkpoint_ready=True,
                reason="ready",
                boundary_signature="sig_pre",
            )
        ),
    )

    result = warmup.run_warmup_precompute_cycle(
        2026, now_utc=datetime(2026, 10, 17, 21, 6, tzinfo=UTC)
    )

    assert result.status == "locked"
    assert [call[0] for call in calls] == [expected_call]
    if expected_call == "take_over_lock":
        assert calls[0][1].startswith("render-cron:")
        assert calls[0][2] == "render-cron:"
    else:
        assert not calls[0][1].startswith("render-cron:")


def test_cron_imports_load_neither_streamlit_nor_scipy():
    """The cron runs in 512 MiB; Streamlit and scipy.stats cost its imports ~80 MB."""
    code = (
        "import sys, src.pipeline.warmup; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'streamlit', 'scipy'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"


def test_a_forecast_made_while_the_database_failed_is_not_saved(patcher):
    """It could lack a grid penalty or use an old file, and would be kept as if it did not."""
    from src.persistence.artifact_store import ArtifactStore

    patcher.setattr(ArtifactStore, "failed_reads", 3)
    ctx = warmup._WarmupRunState(
        year=2027,
        run_now=datetime(2027, 3, 13, tzinfo=UTC),
        dry_run=False,
        db_verification_enabled=False,
        settings={},
        weather_scenarios=["dry"],
        targets=warmup.WarmupTargets("Bahrain Grand Prix", False, ("Bahrain Grand Prix",)),
        checkpoint_context=None,
        detector=None,
        summary=warmup.WarmupSummary(year=2027, status="success", dry_run=False),
    )
    saved: list[str] = []

    def compute(*_args, **_kwargs):
        ArtifactStore.failed_reads += 1
        return {}

    patcher.setattr(warmup, "record_alert", lambda *_args, **_kwargs: None)
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **_: None)
    patcher.setattr(warmup, "load_precomputed_prediction", lambda **_: None)
    patcher.setattr(warmup, "compute_base_features", compute)
    patcher.setattr(warmup, "compute_weather_predictions", compute)
    for name in ("save_precomputed_base_features", "save_precomputed_prediction"):
        patcher.setattr(warmup, name, lambda **_: saved.append("cache"))
    patcher.setattr(warmup, "record_served_forecast", lambda **_: saved.append("record"))
    patcher.setattr(
        warmup, "_save_warmup_prediction_to_logger", lambda **_: saved.append("accuracy")
    )

    ctx.refuse_after_a_failed_read()  # Failures before this run do not count.
    race = ("Bahrain Grand Prix", False, "FP3", "sig")
    assert warmup._ensure_base_features(ctx, *race, object()) is None
    warmup._process_weather_scenario(ctx, *race, "dry", {}, object())

    assert saved == []
    assert len(ctx.summary.errors) == 2
    assert all("the last forecast is kept" in error for error in ctx.summary.errors)


def test_a_race_that_cannot_be_computed_raises_an_alert(patcher):
    """Las Vegas 2026 failed every run after FP2 as a quiet partial_success."""
    from types import SimpleNamespace

    alerts: list[tuple[str, dict]] = []
    patcher.setattr(warmup, "record_alert", lambda name, message, **kw: alerts.append((name, kw)))
    patcher.setattr(warmup, "load_precomputed_base_features", lambda **kwargs: None)

    def fails(*args, **kwargs):
        raise ValueError("Grid penalties name drivers who are not on the grid: ['BER']")

    patcher.setattr(warmup, "compute_base_features", fails)
    ctx = SimpleNamespace(
        year=2026,
        artifact_hash="h",
        dry_run=False,
        summary=SimpleNamespace(errors=[], base_reused=0, base_generated=0),
    )

    assert (
        warmup._ensure_base_features(ctx, "Las Vegas Grand Prix", False, "FP3", "sig", object())
        is None
    )
    assert ctx.summary.errors and alerts == [
        (
            "warmup_race_failed",
            {"labels": {"race_name": "Las Vegas Grand Prix", "checkpoint": "FP3"}},
        )
    ]


def _field(cars: int = 22) -> list[dict]:
    return [
        {"driver": f"D{number:02}", "team": f"T{(number + 1) // 2}", "position": number}
        for number in range(1, cars + 1)
    ]


_PACE = SimpleNamespace(teams={f"T{n}": {"overall_performance": 0.5} for n in range(1, 12)})


@pytest.mark.full_field
def test_a_full_forecast_is_accepted():
    actual = {"finish_order": [{**row, "team": "New"} for row in _field(20)]}
    warmup.refuse_a_broken_forecast(
        {
            "main_quali": {"grid": _field(), "grid_source": "PREDICTED"},
            "main_race": {"finish_order": _field(), "result_mode": "MODEL"},
            "sprint_race": {**actual, "result_mode": "ACTUAL"},
            "race": {"finish_order": [], "results_pending": True, "result_mode": "ACTUAL"},
            "timing": {"total": 1.0},
        },
        _PACE,
    )


@pytest.mark.full_field
@pytest.mark.parametrize(
    "rows",
    [
        [],
        _field(2),
        [*_field(21), {"driver": "D01", "team": "T1", "position": 22}],
        [*_field(21), {"driver": "D22", "team": "T11", "position": 21}],
    ],
    ids=["empty", "two cars", "driver twice", "place twice"],
)
def test_a_forecast_with_a_broken_field_is_refused(rows):
    with pytest.raises(RuntimeError):
        warmup.refuse_a_broken_forecast({"race": {"finish_order": rows}}, _PACE)


@pytest.mark.full_field
@pytest.mark.parametrize("record", [{}, {"overall_performance": float("nan")}])
def test_a_forecast_for_a_car_without_a_pace_is_refused(record):
    """The model gave such a car a neutral pace, also when the grid was the real one."""
    predictor = SimpleNamespace(teams={**_PACE.teams, "T3": record})
    race = {"finish_order": _field(), "grid_source": "ACTUAL"}
    with pytest.raises(RuntimeError, match="no car pace on record for T3"):
        warmup.refuse_a_broken_forecast({"race": race}, predictor)
