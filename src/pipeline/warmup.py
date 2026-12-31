"""Background warmup helpers for precomputing dashboard predictions."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

import fastf1

from src.data.circuit_registry import CircuitResolutionError, resolve_circuit
from src.persistence.artifact_store import ArtifactStore
from src.persistence.config import should_read_db_first, should_write_to_db
from src.persistence.runtime_state_store import RuntimeStateStore
from src.pipeline.cache import construct_predictor, get_artifact_versions
from src.pipeline.checkpoint_predictor import build_checkpoint_overlay_predictor
from src.pipeline.forecast_record import record_served_forecast
from src.pipeline.precomputed_predictions import (
    build_precomputed_base_features_key,
    build_precomputed_prediction_key,
    compute_artifact_hash,
    get_prediction_precompute_config,
    load_precomputed_base_features,
    load_precomputed_prediction,
    save_precompute_horizon_index,
    save_precomputed_base_features,
    save_precomputed_prediction,
)
from src.pipeline.prediction_checkpointing import (
    prediction_model_diagnostics_for_sections,
    prediction_payload_for_session,
    prediction_sections_for_session,
    prediction_targets_for_checkpoint,
    resolve_prediction_checkpoint_session,
)
from src.pipeline.prediction_flow import (
    _derive_race_input_confidence,
    _predict_race_with_optional_confidence,
    _predict_sprint_race_with_optional_confidence,
    build_actual_qualifying_section,
    build_actual_race_section,
    build_starting_grid_note,
    fetch_actual_competitive_results_if_completed,
    fetch_grid_if_available,
    has_pending_results,
)
from src.pipeline.update_flow import (
    auto_update_practice_characteristics_if_needed,
    boundary_signature,
    build_event_boundary_snapshot,
    save_event_boundary,
)
from src.predictors.baseline.team_strength import resolve_team_data
from src.utils.accuracy_targets import legacy_target_keys_for_prediction, weekend_format_name
from src.utils.model_version import get_model_version
from src.utils.operational_observability import record_alert
from src.utils.prediction_logger import PredictionLogger
from src.utils.race_input_confidence import cap_predicted_main_race_input_confidence
from src.utils.season_calendar import season_schedule
from src.utils.session_detector import SessionDetector
from src.utils.weekend import is_sprint_weekend

from . import prediction_horizon as _prediction_horizon
from . import warmup_prediction_builders as _warmup_prediction_builders

logger = logging.getLogger(__name__)

_NOT_READY_STATUS_NAMESPACE = "prediction_precompute_not_ready"
# A race counts as finished this long after its scheduled start.
_RACE_FINISH_BUFFER = timedelta(hours=4)
_NOT_READY_MIN_WRITE_INTERVAL = timedelta(minutes=45)
# Waiting for a session is normal this long after its start; later its data is missing.
_SESSION_DATA_GRACE = timedelta(hours=4)
_STATE_NAMESPACE_PRECOMPUTED_PREDICTIONS = "precomputed_predictions"
_STATE_NAMESPACE_PRECOMPUTED_BASE_FEATURES = "precomputed_prediction_base_features"
_STATE_NAMESPACE_PRECOMPUTE_HORIZON_INDEX = "prediction_precompute_horizon_index"
_WARMUP_LOCK_KEY_PREFIX = "prediction_precompute_warmup"
_WARMUP_LOCK_TTL_SECONDS = 5400
_RENDER_CRON_LOCK_PREFIX = "render-cron:"
_DEFAULT_HORIZON_RACES = 3
_DEFAULT_WEATHER_SCENARIOS = ("dry", "rain")
_VALID_WEATHER_SCENARIOS = frozenset(_DEFAULT_WEATHER_SCENARIOS)
_WARMUP_ERRORS = (
    AttributeError,
    KeyError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
)


@dataclass(frozen=True)
class WarmupTargets:
    """Anchor race plus the races we want to warm."""

    anchor_race_name: str
    anchor_is_sprint: bool
    target_races: tuple[str, ...]


@dataclass(frozen=True)
class CheckpointContext:
    """Checkpoint state for the current warmup run."""

    checkpoint: str
    expected_checkpoint: str
    latest_ready_checkpoint: str
    checkpoint_ready: bool
    reason: str
    boundary_signature: str


@dataclass
class WarmupSummary:
    """Summary for one warmup run."""

    year: int
    status: str
    dry_run: bool = False
    anchor_race_name: str = ""
    checkpoint: str = "PRE"
    expected_checkpoint: str = "PRE"
    latest_ready_checkpoint: str = "PRE"
    reason: str = ""
    target_races: list[str] = field(default_factory=list)
    weather_scenarios: list[str] = field(default_factory=list)
    base_generated: int = 0
    base_reused: int = 0
    predictions_generated: int = 0
    predictions_reused: int = 0
    ready_races: list[str] = field(default_factory=list)
    practice_updated: bool = False
    practice_completed_sessions: list[str] = field(default_factory=list)
    practice_teams_updated: int = 0
    practice_retried_events: list[str] = field(default_factory=list)
    practice_deferred_sessions: list[str] = field(default_factory=list)
    race_learning_updated: int = 0
    race_learning_pending: list[str] = field(default_factory=list)
    reconciled_actuals: list[str] = field(default_factory=list)
    accuracy_snapshots: int = 0
    errors: list[str] = field(default_factory=list)
    target_contexts: list[dict[str, Any]] = field(default_factory=list)
    db_verification_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize summary for logs and CLI output."""
        return {
            "year": self.year,
            "status": self.status,
            "dry_run": self.dry_run,
            "anchor_race_name": self.anchor_race_name,
            "checkpoint": self.checkpoint,
            "expected_checkpoint": self.expected_checkpoint,
            "latest_ready_checkpoint": self.latest_ready_checkpoint,
            "reason": self.reason,
            "target_races": list(self.target_races),
            "weather_scenarios": list(self.weather_scenarios),
            "base_generated": int(self.base_generated),
            "base_reused": int(self.base_reused),
            "predictions_generated": int(self.predictions_generated),
            "predictions_reused": int(self.predictions_reused),
            "ready_races": list(self.ready_races),
            "practice_updated": bool(self.practice_updated),
            "practice_completed_sessions": list(self.practice_completed_sessions),
            "practice_teams_updated": int(self.practice_teams_updated),
            "practice_retried_events": list(self.practice_retried_events),
            "practice_deferred_sessions": list(self.practice_deferred_sessions),
            "race_learning_updated": int(self.race_learning_updated),
            "race_learning_pending": list(self.race_learning_pending),
            "reconciled_actuals": list(self.reconciled_actuals),
            "accuracy_snapshots": int(self.accuracy_snapshots),
            "errors": list(self.errors),
            "target_contexts": list(self.target_contexts),
            "db_verification_warnings": list(self.db_verification_warnings),
        }


def _coerce_utc_datetime(value: Any) -> datetime | None:
    """Normalize FastF1 datetime-like values to UTC-aware datetimes."""
    if value is None:
        return None

    candidate = value
    if hasattr(candidate, "to_pydatetime"):
        try:
            candidate = candidate.to_pydatetime()
        except (AttributeError, TypeError, ValueError):
            return None

    if not isinstance(candidate, datetime):
        return None

    if candidate.tzinfo is None:
        return candidate.replace(tzinfo=UTC)

    return candidate.astimezone(UTC)


def _parse_schedule_datetime(value: Any) -> datetime | None:
    """Parse serialized schedule timestamps produced by boundary snapshots."""
    if not isinstance(value, str):
        return None
    candidate = value.strip()
    if not candidate:
        return None
    try:
        parsed = datetime.fromisoformat(candidate)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _is_competitive_event(event_name: str, event_format: str) -> bool:
    """Return True when schedule row represents a race weekend."""
    normalized_name = str(event_name).strip().lower()
    normalized_format = str(event_format).strip().lower()
    if not normalized_name:
        return False
    if "testing" in normalized_name or "testing" in normalized_format:
        return False
    return True


def _normalize_weather_scenarios(raw_weather: Any) -> list[str]:
    """Normalize weather list to valid unique scenarios in deterministic order."""
    if not isinstance(raw_weather, list):
        return list(_DEFAULT_WEATHER_SCENARIOS)

    normalized: list[str] = []
    for item in raw_weather:
        value = str(item).strip().lower()
        if value in _VALID_WEATHER_SCENARIOS and value not in normalized:
            normalized.append(value)
    if normalized:
        return normalized
    return list(_DEFAULT_WEATHER_SCENARIOS)


def _resolve_warmup_targets(
    year: int, *, now_utc: datetime, horizon_races: int
) -> WarmupTargets | None:
    """Find anchor race and horizon races from the current race-window schedule.

    Returns ``None`` when every race of the season is over. Raises when the calendar is
    unreachable or empty: that run knows nothing, so it must not look like a finished season.
    """
    schedule = season_schedule(year, fastf1.get_event_schedule)

    events: list[tuple[str, str, datetime]] = []
    for _, event in schedule.iterrows():
        event_name = str(event.get("EventName", "")).strip()
        event_format = str(event.get("EventFormat", "")).strip()
        if not _is_competitive_event(event_name, event_format):
            continue
        event_cutoff = _prediction_horizon.race_window_cutoff_datetime(event)
        if event_cutoff is None:
            continue
        events.append((event_name, event_format, event_cutoff))

    if not events:
        raise RuntimeError(f"FastF1 has no dated races for {year}")

    anchor_index: int | None = None
    for index, (_, _, event_cutoff) in enumerate(events):
        if event_cutoff >= now_utc:
            anchor_index = index
            break
    if anchor_index is None:
        return None

    horizon_size = max(1, int(horizon_races))
    selected = events[anchor_index : anchor_index + horizon_size]
    if not selected:
        return None

    anchor_name, anchor_format, _ = selected[0]
    target_races = tuple(event_name for event_name, _, _ in selected if event_name)
    return WarmupTargets(
        anchor_race_name=anchor_name,
        anchor_is_sprint="sprint" in anchor_format.lower(),
        target_races=target_races,
    )


def _checkpoint_sessions(is_sprint: bool) -> tuple[tuple[str, str], ...]:
    """Return checkpoint and FastF1 session bindings for the weekend type."""
    if is_sprint:
        return (("FP1", "FP1"), ("SQ", "SQ"), ("Sprint", "Sprint"), ("Q", "Q"), ("R", "R"))
    return (("FP1", "FP1"), ("FP2", "FP2"), ("FP3", "FP3"), ("Q", "Q"), ("R", "R"))


def _resolve_checkpoint_context(
    *,
    year: int,
    race_name: str,
    is_sprint: bool,
    now_utc: datetime,
    session_detector: SessionDetector,
    summary: WarmupSummary | None = None,
) -> CheckpointContext:
    """Resolve expected and ready checkpoint labels using schedule and session readiness.

    With ``summary``, also save the race's session start times; a failed save is reported
    there and does not stop the forecasts.
    """
    snapshot = build_event_boundary_snapshot(
        year=year,
        race_name=race_name,
        is_sprint=is_sprint,
        session_detector=session_detector,
        now_utc=now_utc,
    )
    # A schedule without any start time must not replace the times already saved.
    if summary is not None and any(snapshot.get("session_schedule", {}).values()):
        try:
            save_event_boundary(year, race_name, snapshot)
        except _WARMUP_ERRORS as exc:
            summary.errors.append(f"{race_name} [session start times]: {exc}")
    has_schedule_data = bool(snapshot.get("has_schedule_data"))
    current_boundary_signature = boundary_signature(snapshot) if has_schedule_data else ""

    expected_checkpoint = "PRE"
    for checkpoint, session_name in _checkpoint_sessions(is_sprint):
        session_schedule = _parse_schedule_datetime(
            snapshot.get("session_schedule", {}).get(session_name, "")
        )
        if session_schedule is not None and now_utc >= session_schedule:
            expected_checkpoint = checkpoint

    latest_ready = "PRE"
    if not has_schedule_data:
        return CheckpointContext(
            checkpoint=expected_checkpoint,
            expected_checkpoint=expected_checkpoint,
            latest_ready_checkpoint=latest_ready,
            checkpoint_ready=False,
            reason="schedule_unavailable",
            boundary_signature=current_boundary_signature,
        )

    session_completion_raw = snapshot.get("session_completion", {})
    session_completion = session_completion_raw if isinstance(session_completion_raw, dict) else {}
    if expected_checkpoint == "PRE":
        return CheckpointContext(
            checkpoint=expected_checkpoint,
            expected_checkpoint=expected_checkpoint,
            latest_ready_checkpoint=latest_ready,
            checkpoint_ready=True,
            reason="ready",
            boundary_signature=current_boundary_signature,
        )

    for checkpoint, session_name in _checkpoint_sessions(is_sprint):
        is_completed = bool(session_completion.get(session_name, False))
        if not is_completed:
            session_start = _parse_schedule_datetime(
                snapshot.get("session_schedule", {}).get(session_name, "")
            )
            overdue = session_start is not None and now_utc >= session_start + _SESSION_DATA_GRACE
            return CheckpointContext(
                checkpoint=expected_checkpoint,
                expected_checkpoint=expected_checkpoint,
                latest_ready_checkpoint=latest_ready,
                checkpoint_ready=False,
                reason=f"{session_name}_{'overdue' if overdue else 'not_ready'}",
                boundary_signature=current_boundary_signature,
            )
        latest_ready = checkpoint
        if checkpoint == expected_checkpoint:
            break

    is_ready = expected_checkpoint == latest_ready
    return CheckpointContext(
        checkpoint=expected_checkpoint,
        expected_checkpoint=expected_checkpoint,
        latest_ready_checkpoint=latest_ready,
        checkpoint_ready=is_ready,
        reason="ready" if is_ready else "checkpoint_not_ready",
        boundary_signature=current_boundary_signature,
    )


def _load_predictor(artifact_versions: dict[str, tuple[int, str]], *, year: int) -> Any:
    """Build this run's predictor; a run builds one, so it needs no Streamlit cache."""
    _ = artifact_versions  # the caller hashes it; the build reads the store directly
    return construct_predictor(year)


def _refresh_anchor_practice_characteristics(
    *,
    year: int,
    targets: WarmupTargets,
    session_detector: SessionDetector,
) -> dict[str, Any]:
    """Refresh anchor-race practice characteristics when possible."""
    practice_update = auto_update_practice_characteristics_if_needed(
        year=int(year),
        race_name=targets.anchor_race_name,
        is_sprint=targets.anchor_is_sprint,
        force_recheck=False,
        session_detector=session_detector,
    )
    return practice_update if isinstance(practice_update, dict) else {}


def compute_base_features(
    year: int,
    target_race: str,
    checkpoint: str,
    artifact_hash: str,
    boundary_signature: str,
    *,
    predictor: Any,
    is_sprint: bool,
) -> dict[str, Any]:
    """Load race inputs once and serialize weather-invariant features for reuse."""
    try:
        history = PredictionLogger().get_all_predictions(int(year))
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not read saved predictions for the ridge order: %s", exc)
        history = None
    return _warmup_prediction_builders.compute_base_features(
        year,
        target_race,
        checkpoint,
        artifact_hash,
        boundary_signature,
        predictor=predictor,
        is_sprint=is_sprint,
        get_prediction_precompute_config_fn=get_prediction_precompute_config,
        fetch_actual_competitive_results_if_completed_fn=fetch_actual_competitive_results_if_completed,
        build_actual_qualifying_section_fn=build_actual_qualifying_section,
        fetch_grid_if_available_fn=fetch_grid_if_available,
        derive_race_input_confidence_fn=_derive_race_input_confidence,
        cap_predicted_main_race_input_confidence_fn=cap_predicted_main_race_input_confidence,
        logger_instance=logger,
        historical_predictions=history,
    )


def compute_weather_predictions(
    base_features: dict[str, Any],
    weather: str,
    *,
    predictor: Any,
    year: int,
    target_race: str,
) -> dict[str, Any]:
    """Apply weather overlay to base features and run weather-specific inference."""
    return _warmup_prediction_builders.compute_weather_predictions(
        base_features,
        weather,
        predictor=predictor,
        year=year,
        target_race=target_race,
        valid_weather_scenarios=_VALID_WEATHER_SCENARIOS,
        fetch_actual_competitive_results_if_completed_fn=fetch_actual_competitive_results_if_completed,
        build_actual_race_section_fn=build_actual_race_section,
        predict_sprint_race_with_optional_confidence_fn=_predict_sprint_race_with_optional_confidence,
        predict_race_with_optional_confidence_fn=_predict_race_with_optional_confidence,
        build_starting_grid_note_fn=build_starting_grid_note,
    )


def _record_not_ready_status(
    *,
    year: int,
    anchor_race_name: str,
    context: CheckpointContext,
    now_utc: datetime,
) -> None:
    """Write a throttled not-ready heartbeat."""
    state_key = f"{int(year)}::{anchor_race_name}"
    store = RuntimeStateStore()

    try:
        existing = store.get_record(_NOT_READY_STATUS_NAMESPACE, state_key)
    except _WARMUP_ERRORS as exc:
        logger.debug("Could not read existing warmup status heartbeat: %s", exc)
        existing = None

    if isinstance(existing, dict):
        same_reason = str(existing.get("reason", "")).strip() == context.reason
        same_checkpoint = (
            str(existing.get("expected_checkpoint", "")).strip() == context.expected_checkpoint
        )
        if same_reason and same_checkpoint:
            updated_at = _parse_schedule_datetime(existing.get("updated_at"))
            if updated_at is not None:
                try:
                    if now_utc - updated_at < _NOT_READY_MIN_WRITE_INTERVAL:
                        return
                except TypeError:
                    logger.debug(
                        "Skipping not-ready throttle due to invalid timezone value for updated_at=%s",
                        existing.get("updated_at"),
                    )

    payload = {
        "year": int(year),
        "anchor_race_name": str(anchor_race_name).strip(),
        "expected_checkpoint": context.expected_checkpoint,
        "latest_ready_checkpoint": context.latest_ready_checkpoint,
        "reason": context.reason,
        "updated_at": now_utc.isoformat(),
    }
    try:
        store.upsert_record(_NOT_READY_STATUS_NAMESPACE, state_key, payload)
    except _WARMUP_ERRORS as exc:
        logger.debug("Could not write warmup status heartbeat: %s", exc)


def _can_verify_db_writes() -> bool:
    """Return True when DB read-after-write verification is supported in current mode."""
    return should_write_to_db() and should_read_db_first()


def _logged_pre_is_stale(
    logger_inst: Any,
    *,
    year: int,
    race_name: str,
    checkpoint_session: str,
    now_utc: datetime,
    artifact_hash: str = "",
) -> bool:
    """Return whether a logged PRE forecast should be replaced before the weekend starts.

    A PRE forecast can be logged weeks ahead. It goes stale when its inputs change (the
    artifact hash covers data, snapshots and prediction code), the model version changes,
    or another race finishes in between. Once the weekend's first session has started it
    is frozen, and every later checkpoint is always kept.
    """
    if str(checkpoint_session).strip().upper() != "PRE":
        return False
    try:
        existing = logger_inst.load_prediction(year, race_name, "PRE")
        schedule = season_schedule(year, fastf1.get_event_schedule)
    except _WARMUP_ERRORS as exc:
        logger.debug("Could not check the logged PRE forecast for %s: %s", race_name, exc)
        return False
    metadata = (existing or {}).get("metadata") or {}
    predicted_at = _parse_schedule_datetime(metadata.get("predicted_at"))
    if predicted_at is None:
        return False

    first_session: datetime | None = None
    other_race_starts: list[datetime] = []
    for _, event in schedule.iterrows():
        if str(event.get("EventName", "")).strip() == str(race_name).strip():
            first_session = _coerce_utc_datetime(event.get("Session1DateUtc"))
            continue
        race_start = _coerce_utc_datetime(event.get("Session5DateUtc"))
        if race_start is not None:
            other_race_starts.append(race_start)
    if first_session is None or now_utc >= first_session:
        return False

    if str(metadata.get("model_version", "")).strip() != get_model_version():
        return True
    # A forecast logged before the hash was recorded has none, so it is replaced once.
    if artifact_hash and str(metadata.get("artifact_hash", "")).strip() != artifact_hash:
        return True
    return any(
        predicted_at < race_start and race_start + _RACE_FINISH_BUFFER < now_utc
        for race_start in other_race_starts
    )


def _save_warmup_prediction_to_logger(
    *,
    year: int,
    race_name: str,
    checkpoint_session: str,
    weather: str,
    is_sprint: bool,
    prediction_results: dict[str, Any],
    artifact_hash: str = "",
    predictor: Any = None,
) -> None:
    """Mirror one warmup payload into the prediction logger for accuracy scoring."""
    logger_inst = PredictionLogger()
    if logger_inst.has_prediction_for_session(
        year, race_name, checkpoint_session
    ) and not _logged_pre_is_stale(
        logger_inst,
        year=year,
        race_name=race_name,
        checkpoint_session=checkpoint_session,
        now_utc=datetime.now(UTC),
        artifact_hash=artifact_hash,
    ):
        return

    target_predictions = prediction_targets_for_checkpoint(
        prediction_results=prediction_results,
        is_sprint=is_sprint,
        session_name=checkpoint_session,
    )
    if not target_predictions:
        return

    qualifying_prediction, race_prediction, fp_blend_info = prediction_payload_for_session(
        prediction_results=prediction_results,
        is_sprint=is_sprint,
        session_name=checkpoint_session,
    )
    qualifying_section, race_section = prediction_sections_for_session(
        prediction_results=prediction_results,
        is_sprint=is_sprint,
        session_name=checkpoint_session,
    )
    qualifying_target, race_target = legacy_target_keys_for_prediction(
        checkpoint_session,
        is_sprint=is_sprint,
    )

    logger_inst.save_prediction(
        year=year,
        race_name=race_name,
        session_name=checkpoint_session,
        qualifying_prediction=qualifying_prediction,
        race_prediction=race_prediction,
        weather=weather,
        fp_blend_info=fp_blend_info,
        target_predictions=target_predictions,
        challenger_predictor=predictor,
        metadata={
            "source": "warmup_precompute",
            "artifact_hash": artifact_hash,
            "weekend_format": weekend_format_name(is_sprint),
            "top_level_qualifying_target": qualifying_target,
            "top_level_race_target": race_target,
            "top_level_qualifying_eligible_at_save": qualifying_target in target_predictions,
            "top_level_race_eligible_at_save": race_target in target_predictions,
            "top_level_qualifying_result_mode": qualifying_section.get("result_mode", "PREDICTED"),
            "top_level_race_result_mode": race_section.get("result_mode", "PREDICTED"),
            "top_level_qualifying_grid_source": qualifying_section.get("grid_source", "PREDICTED"),
            "top_level_race_grid_source": race_section.get("grid_source", "PREDICTED"),
            **prediction_model_diagnostics_for_sections(
                qualifying_section=qualifying_section,
                race_section=race_section,
            ),
        },
    )


def _runtime_state_record_exists(namespace: str, state_key: str) -> bool:
    """Check that a runtime-state record can be read back."""
    try:
        payload = RuntimeStateStore().get_record(namespace, state_key)
    except _WARMUP_ERRORS:
        return False
    return isinstance(payload, dict)


_verify_runtime_state_record = _runtime_state_record_exists


@dataclass
class _WarmupRunState:
    """Mutable state shared across the stages of one warmup cycle.

    Passed by reference into each stage function so they can update the
    summary, accumulate race-boundary data, and share computed intermediates
    (artifact hash, predictor, weather coverage) without a long parameter list.
    """

    year: int
    run_now: datetime
    dry_run: bool
    db_verification_enabled: bool
    settings: dict[str, Any]
    weather_scenarios: list[str]
    targets: WarmupTargets
    checkpoint_context: CheckpointContext
    detector: Any  # SessionDetector - avoid circular import type
    summary: WarmupSummary

    # Populated during the compute stage
    artifact_hash: str = ""
    artifact_versions: dict[str, tuple[int, str]] = field(default_factory=dict)
    predictor: Any = None
    race_boundaries: dict[str, str] = field(default_factory=dict)
    race_weather_coverage: dict[str, set[str]] = field(default_factory=dict)
    unmapped_races: dict[str, str] = field(default_factory=dict)
    max_file_entries: int = 2048
    failed_reads_before: int = field(default_factory=lambda: ArtifactStore.failed_reads)

    def refuse_after_a_failed_read(self) -> None:
        """Raise before a forecast is saved when any database read of this run failed.

        Readers fall back to committed files or to no penalties, and the forecast would be kept
        under the key of the real inputs, so no later run would correct it.
        """
        if ArtifactStore.failed_reads > self.failed_reads_before:
            raise RuntimeError("the database could not be read, so the last forecast is kept")


# The season has 22 cars and a few can miss a race. Fewer than this means a line-up or a
# classification that was only partly read.
_SMALLEST_FIELD = 18


def refuse_a_broken_forecast(prediction_results: dict[str, Any], predictor: Any) -> None:
    """Raise when a forecast misses cars or places, or when a car has no pace on record.

    The model fills such gaps with neutral values, so the result looks like any other forecast.
    A driver without a record is fine: a stand-in gets a profile from the teammate on purpose.
    """
    teams: set[str] = set()
    for name, section in prediction_results.items():
        if not isinstance(section, dict) or section.get("results_pending"):
            continue
        rows = section.get("finish_order", section.get("grid"))
        if rows is None:
            continue
        if len({row["driver"] for row in rows}) < max(_SMALLEST_FIELD, len(rows)):
            raise RuntimeError(f"{name} is not a full field: {len(rows)} cars")
        if section.get("result_mode") == "ACTUAL":
            continue  # A disqualification can leave a gap in a real result.
        if sorted(row["position"] for row in rows) != list(range(1, len(rows) + 1)):
            raise RuntimeError(f"{name} does not give every car its own place")
        teams.update(str(row["team"]) for row in rows)

    known = getattr(predictor, "teams", None)
    if not isinstance(known, dict):
        return
    without_pace = []
    for team in sorted(teams):
        pace = resolve_team_data(teams=known, team=team).get("overall_performance")
        if not isinstance(pace, int | float) or not math.isfinite(pace):
            without_pace.append(team)
    if without_pace:
        raise RuntimeError(f"no car pace on record for {', '.join(without_pace)}")


def _stage_seed_season(ctx: _WarmupRunState) -> None:
    """Start a new season from last season's end state, once, before anything reads it."""
    if ctx.dry_run:
        return
    from src.systems.season_rollover import seed_season_from_previous

    try:
        seed_season_from_previous(ctx.year)
    except _WARMUP_ERRORS as exc:
        # Readers still fall back to the nearest season file, so warmup can go on.
        logger.warning("Could not seed season %s from %s: %s", ctx.year, ctx.year - 1, exc)
        ctx.summary.errors.append(f"season_seed: {exc}")


def _stage_learn_completed_races(ctx: _WarmupRunState) -> None:
    """Stage 0: learn from completed races before hashing prediction artifacts."""
    if ctx.dry_run:
        return
    if not bool(ctx.settings.get("learn_completed_races_before_warmup", False)):
        return

    from src.utils.auto_updater import auto_update_from_races, needs_update

    needs_update_flag, new_races = needs_update(year=ctx.year)
    if not needs_update_flag:
        return

    normalized_new_races = [str(race).strip() for race in new_races if str(race).strip()]
    if not normalized_new_races:
        return

    updated_count = auto_update_from_races(races_to_update=normalized_new_races, year=ctx.year)
    ctx.summary.race_learning_updated += int(updated_count)
    if int(updated_count) >= len(normalized_new_races):
        return

    remaining_races = list(normalized_new_races)
    try:
        still_pending, pending_after_update = needs_update(year=ctx.year)
        if still_pending:
            remaining_races = [
                str(race).strip() for race in pending_after_update if str(race).strip()
            ]
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not re-check race-learning state after partial update: %s", exc)

    # The forecasts go on without these races. Learning them later changes the artifact
    # hash, so every forecast is then rebuilt.
    ctx.summary.race_learning_pending = remaining_races
    ctx.summary.errors.append(
        f"race_learning: not learned, reason in the log above: {', '.join(remaining_races)}"
    )


def _stage_refresh_team_race_pace(ctx: _WarmupRunState) -> None:
    """Stage 0b: measure team race pace for any completed race the artifact lacks.

    Runs every cycle, not only after new learning, so a race learned before this
    stage existed is backfilled. Failure leaves the previous pace in place.
    """
    if ctx.dry_run:
        return
    try:
        from src.extractors.team_race_pace import refresh_team_race_pace
        from src.utils.auto_updater import get_completed_races

        refresh_team_race_pace(ctx.year, get_completed_races(year=ctx.year))
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not refresh team race pace: %s", exc)
        ctx.summary.errors.append(f"team_race_pace: {exc}")


def _stage_refresh_team_strength_mapping(ctx: _WarmupRunState) -> None:
    """Stage 0c: add observations for completed Q and R sessions, refit the seconds mapping.

    Idempotent like stage 0b. A refit the guardrail rejects keeps the old mapping and
    is reported in the summary.
    """
    if ctx.dry_run:
        return
    try:
        from src.models.team_strength_refresh import refresh_team_strength_mapping
        from src.utils.auto_updater import get_completed_races

        result = refresh_team_strength_mapping(ctx.year, get_completed_races(year=ctx.year))
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not refresh the team strength mapping: %s", exc)
        ctx.summary.errors.append(f"team_strength_mapping: {exc}")
        return
    if result.get("rejected"):
        ctx.summary.errors.append(f"team_strength_mapping rejected: {result['rejected']}")


def _stage_refresh_car_track_traits(ctx: _WarmupRunState) -> None:
    """Stage 0d: measure car traits for completed races and the upcoming track's profile.

    Idempotent; the upcoming profile follows that weekend's latest dry completed session.
    """
    if ctx.dry_run:
        return
    try:
        from src.extractors.car_track_traits import refresh_car_track_traits
        from src.utils.auto_updater import get_completed_races

        refresh_car_track_traits(
            ctx.year,
            get_completed_races(year=ctx.year),
            upcoming_race=getattr(ctx.targets, "anchor_race_name", None) or None,
        )
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not refresh car track traits: %s", exc)
        ctx.summary.errors.append(f"car_track_traits: {exc}")


def _stage_refresh_practice(ctx: _WarmupRunState) -> None:
    """Stage 1: pull any completed FP sessions and update car characteristics."""
    if ctx.dry_run:
        return

    try:
        practice_update = _refresh_anchor_practice_characteristics(
            year=ctx.year,
            targets=ctx.targets,
            session_detector=ctx.detector,
        )
    except _WARMUP_ERRORS as exc:
        # A practice data outage must not stop the forecasts. They use the stored traits.
        error_message = f"practice refresh: {exc}"
        ctx.summary.errors.append(error_message)
        logger.warning("Warmup practice refresh failed, using stored traits: %s", error_message)
        return
    ctx.summary.practice_updated = bool(practice_update.get("updated"))
    completed_sessions = practice_update.get("completed_fp_sessions", [])
    if isinstance(completed_sessions, list):
        ctx.summary.practice_completed_sessions = [
            str(s).strip() for s in completed_sessions if str(s).strip()
        ]
    ctx.summary.practice_teams_updated = int(practice_update.get("teams_updated", 0) or 0)
    retried_events = practice_update.get("retried_events", [])
    if isinstance(retried_events, list):
        ctx.summary.practice_retried_events = [
            str(e).strip() for e in retried_events if str(e).strip()
        ]
    deferred_sessions = practice_update.get("deferred_sessions", [])
    if isinstance(deferred_sessions, list):
        ctx.summary.practice_deferred_sessions = [
            str(s).strip() for s in deferred_sessions if str(s).strip()
        ]


def _stage_measure_testing(ctx: _WarmupRunState) -> None:
    """Stage 1b: from testing to the season's first race, measure each testing day that has ended.

    No forecast reads the result. A live session closes OpenF1 to free users; the next run asks
    again.
    """
    if ctx.dry_run:
        return
    try:
        from src.data.openf1 import OpenF1LiveSession
        from src.extractors.testing_traits import refresh_testing_traits

        schedule = season_schedule(ctx.year, fastf1.get_event_schedule)
        testing = schedule["EventFormat"].eq("testing")
        now = ctx.run_now.astimezone(UTC).replace(tzinfo=None)
        first_day = schedule.loc[testing, "Session1DateUtc"].min()
        first_race = schedule.loc[~testing, "Session5DateUtc"].min()
        if not first_day <= now < first_race:
            return
        try:
            refresh_testing_traits(ctx.year, now=ctx.run_now)
        except OpenF1LiveSession as exc:
            logger.info("Testing is measured once the live session ends: %s", exc)
    except _WARMUP_ERRORS as exc:
        logger.warning("Could not measure testing: %s", exc)
        ctx.summary.errors.append(f"testing_traits: {exc}")


def _stage_load_predictor(ctx: _WarmupRunState) -> None:
    """Stage 2: resolve artifact hash and load the baseline predictor."""
    artifact_versions = get_artifact_versions(year=ctx.year)
    ctx.artifact_versions = artifact_versions
    ctx.artifact_hash = compute_artifact_hash(artifact_versions)
    ctx.predictor = _load_predictor(artifact_versions, year=ctx.year)
    ctx.max_file_entries = max(16, int(ctx.settings.get("max_file_entries", 2048)))
    ctx.race_weather_coverage = {
        race_name: set() for race_name in ctx.summary.target_races if race_name
    }


def _resolve_race_checkpoint(
    ctx: _WarmupRunState,
    target_race: str,
    target_is_sprint: bool,
) -> tuple[str, str] | None:
    """Resolve boundary signature and checkpoint session for one race target.

    Returns (target_boundary_signature, target_checkpoint) or None when the
    race is not yet ready to warm.
    """
    if target_race == ctx.targets.anchor_race_name:
        target_checkpoint_context = ctx.checkpoint_context
    else:
        target_checkpoint_context = _resolve_checkpoint_context(
            year=ctx.year,
            race_name=target_race,
            is_sprint=target_is_sprint,
            now_utc=ctx.run_now,
            session_detector=ctx.detector,
            summary=None if ctx.dry_run else ctx.summary,
        )

    if not target_checkpoint_context.checkpoint_ready:
        logger.info(
            "Warmup skipped race target due to checkpoint readiness: "
            "race=%s expected=%s ready=%s reason=%s",
            target_race,
            target_checkpoint_context.expected_checkpoint,
            target_checkpoint_context.latest_ready_checkpoint,
            target_checkpoint_context.reason,
        )
        return None

    target_boundary_signature = target_checkpoint_context.boundary_signature
    target_checkpoint = resolve_prediction_checkpoint_session(
        target_checkpoint_context.checkpoint,
        is_sprint=target_is_sprint,
    )
    return target_boundary_signature, target_checkpoint


def _alert_race_failed(race_name: str, checkpoint: str, message: str) -> None:
    """Alert on a race the run could not compute: the site keeps the last forecast."""
    record_alert(
        "warmup_race_failed",
        f"Warmup could not compute {race_name} at {checkpoint}; the last forecast stays served: "
        f"{message}",
        labels={"race_name": race_name, "checkpoint": checkpoint},
    )


def _ensure_base_features(
    ctx: _WarmupRunState,
    target_race: str,
    target_is_sprint: bool,
    target_checkpoint: str,
    target_boundary_signature: str,
    lazy_predictor: Any,
) -> dict[str, Any] | None:
    """Load or compute base features for one race target.

    Returns the base-features dict or None when computation failed (error
    already recorded on ctx.summary).
    """
    base_features = load_precomputed_base_features(
        year=ctx.year,
        race_name=target_race,
        checkpoint=target_checkpoint,
        artifact_hash=ctx.artifact_hash,
        boundary_signature=target_boundary_signature,
    )

    if base_features is not None:
        ctx.summary.base_reused += 1
        return base_features

    if ctx.dry_run:
        ctx.summary.base_generated += 1
        return {"is_sprint": bool(target_is_sprint), "timing": {}}

    try:
        base_features = compute_base_features(
            ctx.year,
            target_race,
            target_checkpoint,
            ctx.artifact_hash,
            target_boundary_signature,
            predictor=lazy_predictor,
            is_sprint=target_is_sprint,
        )
        ctx.refuse_after_a_failed_read()
        save_precomputed_base_features(
            year=ctx.year,
            race_name=target_race,
            checkpoint=target_checkpoint,
            artifact_hash=ctx.artifact_hash,
            boundary_signature=target_boundary_signature,
            is_sprint=target_is_sprint,
            base_features=base_features,
            metadata={
                "source_race_name": ctx.targets.anchor_race_name,
                "boundary_session_name": target_checkpoint,
            },
            max_file_entries=ctx.max_file_entries,
        )
        if ctx.db_verification_enabled:
            base_state_key = build_precomputed_base_features_key(
                year=ctx.year,
                race_name=target_race,
                checkpoint=target_checkpoint,
                artifact_hash=ctx.artifact_hash,
                boundary_signature=target_boundary_signature,
            )
            if not _runtime_state_record_exists(
                _STATE_NAMESPACE_PRECOMPUTED_BASE_FEATURES, base_state_key
            ):
                ctx.summary.db_verification_warnings.append(
                    f"Base-feature write could not be verified in DB for "
                    f"{target_race} ({target_checkpoint})."
                )
        ctx.summary.base_generated += 1
        return base_features
    except _WARMUP_ERRORS as exc:
        error_message = f"{target_race} [base_features]: {exc}"
        ctx.summary.errors.append(error_message)
        logger.warning("Warmup base-feature compute failed: %s", error_message)
        _alert_race_failed(target_race, target_checkpoint, error_message)
        return None


def _process_weather_scenario(
    ctx: _WarmupRunState,
    target_race: str,
    target_is_sprint: bool,
    target_checkpoint: str,
    target_boundary_signature: str,
    target_weather: str,
    base_features: dict[str, Any],
    lazy_predictor: Any,
) -> None:
    """Generate or reuse one (race, weather) prediction and log it."""
    record_error: str | None = None
    persisted = load_precomputed_prediction(
        year=ctx.year,
        race_name=target_race,
        weather=target_weather,
        artifact_hash=ctx.artifact_hash,
        boundary_signature=target_boundary_signature,
    )
    if has_pending_results(persisted):
        # A classification was not published when this was stored. Compute again
        # so the stored payload picks it up once it is.
        persisted = None
    if persisted is not None:
        ctx.summary.predictions_reused += 1
        ctx.race_weather_coverage.setdefault(target_race, set()).add(target_weather)
        prediction_results = persisted
        if not ctx.dry_run:
            # A record write that failed when this payload was computed gets another try
            # every run until the cutoff; an identical record is skipped by the writer.
            record_error = record_served_forecast(
                year=ctx.year,
                race_name=target_race,
                checkpoint=target_checkpoint,
                weather=target_weather,
                is_sprint=target_is_sprint,
                prediction_results=prediction_results,
                boundary_signature=target_boundary_signature,
                artifact_hash=ctx.artifact_hash,
                artifact_versions=ctx.artifact_versions,
            )
    elif ctx.dry_run:
        ctx.summary.predictions_generated += 1
        ctx.race_weather_coverage.setdefault(target_race, set()).add(target_weather)
        return
    else:
        try:
            prediction_results = compute_weather_predictions(
                base_features,
                target_weather,
                predictor=lazy_predictor,
                year=ctx.year,
                target_race=target_race,
            )
            ctx.refuse_after_a_failed_read()
            refuse_a_broken_forecast(prediction_results, lazy_predictor)
            save_precomputed_prediction(
                year=ctx.year,
                race_name=target_race,
                weather=target_weather,
                artifact_hash=ctx.artifact_hash,
                boundary_signature=target_boundary_signature,
                is_sprint=target_is_sprint,
                prediction_results=prediction_results,
                metadata={
                    "source_race_name": ctx.targets.anchor_race_name,
                    "boundary_session_name": target_checkpoint,
                    "computed_from_base_features": True,
                },
                max_file_entries=ctx.max_file_entries,
            )
            record_error = record_served_forecast(
                year=ctx.year,
                race_name=target_race,
                checkpoint=target_checkpoint,
                weather=target_weather,
                is_sprint=target_is_sprint,
                prediction_results=prediction_results,
                boundary_signature=target_boundary_signature,
                artifact_hash=ctx.artifact_hash,
                artifact_versions=ctx.artifact_versions,
            )
            if ctx.db_verification_enabled:
                prediction_state_key = build_precomputed_prediction_key(
                    year=ctx.year,
                    race_name=target_race,
                    weather=target_weather,
                    artifact_hash=ctx.artifact_hash,
                    boundary_signature=target_boundary_signature,
                )
                if not _runtime_state_record_exists(
                    _STATE_NAMESPACE_PRECOMPUTED_PREDICTIONS, prediction_state_key
                ):
                    ctx.summary.db_verification_warnings.append(
                        f"Prediction write could not be verified in DB for "
                        f"{target_race} [{target_weather}]."
                    )
            ctx.summary.predictions_generated += 1
            ctx.race_weather_coverage.setdefault(target_race, set()).add(target_weather)
        except _WARMUP_ERRORS as exc:
            error_message = f"{target_race} [{target_weather}]: {exc}"
            ctx.summary.errors.append(error_message)
            logger.warning("Warmup weather precompute failed: %s", error_message)
            _alert_race_failed(target_race, target_checkpoint, error_message)
            return

    if record_error:
        ctx.summary.errors.append(
            f"{target_race} [{target_weather}] forecast record: {record_error}"
        )

    try:
        _save_warmup_prediction_to_logger(
            year=ctx.year,
            race_name=target_race,
            checkpoint_session=target_checkpoint,
            weather=target_weather,
            is_sprint=target_is_sprint,
            prediction_results=prediction_results,
            artifact_hash=ctx.artifact_hash,
            predictor=ctx.predictor,
        )
    except _WARMUP_ERRORS as exc:
        # No other process saves this forecast for scoring, so a lost save is a failed run.
        ctx.summary.errors.append(f"{target_race} [{target_weather}] accuracy save: {exc}")
        logger.warning(
            "Could not save warmup prediction to PredictionLogger for %s %s %s: %s",
            ctx.year,
            target_race,
            target_checkpoint,
            exc,
        )


def _stage_compute_predictions(ctx: _WarmupRunState) -> None:
    """Stage 3: for each target race, build base features then generate per-weather predictions."""
    for target_race in ctx.summary.target_races:
        if target_race in ctx.unmapped_races:
            continue
        try:
            target_is_sprint = bool(is_sprint_weekend(ctx.year, target_race))
        except ValueError as exc:
            error_message = (
                f"{target_race} [weekend_format]: could not determine weekend format: {exc}"
            )
            ctx.summary.errors.append(error_message)
            logger.warning(
                "Warmup skipped race target due to unknown weekend format (%s %s): %s",
                ctx.year,
                target_race,
                exc,
            )
            continue

        resolved = _resolve_race_checkpoint(ctx, target_race, target_is_sprint)
        if resolved is None:
            continue
        target_boundary_signature, target_checkpoint = resolved

        ctx.race_boundaries[target_race] = target_boundary_signature
        ctx.summary.target_contexts.append(
            {
                "race_name": target_race,
                "is_sprint": bool(target_is_sprint),
                "checkpoint": target_checkpoint,
                "boundary_signature": target_boundary_signature,
            }
        )

        # Build lazy predictor to avoid constructing it when cache hits remove the need
        _target_predictor: Any = None

        def _lazy_predictor(
            _race=target_race,
            _checkpoint=target_checkpoint,
            _sprint=target_is_sprint,
        ) -> Any:
            nonlocal _target_predictor
            if _target_predictor is None:
                _target_predictor = build_checkpoint_overlay_predictor(
                    base_predictor=ctx.predictor,
                    year=ctx.year,
                    race_name=_race,
                    checkpoint_session=_checkpoint,
                    is_sprint=_sprint,
                )
            return _target_predictor

        base_features = _ensure_base_features(
            ctx,
            target_race,
            target_is_sprint,
            target_checkpoint,
            target_boundary_signature,
            _lazy_predictor(),
        )
        if base_features is None:
            continue

        for target_weather in ctx.weather_scenarios:
            _process_weather_scenario(
                ctx,
                target_race,
                target_is_sprint,
                target_checkpoint,
                target_boundary_signature,
                target_weather,
                base_features,
                _lazy_predictor(),
            )


def _stage_save_horizon_index(ctx: _WarmupRunState) -> None:
    """Stage 4: persist the horizon index and mark ready races."""
    expected_weather = set(ctx.weather_scenarios)
    ctx.summary.ready_races = [
        race_name
        for race_name in ctx.summary.target_races
        if expected_weather.issubset(ctx.race_weather_coverage.get(race_name, set()))
    ]

    if ctx.dry_run:
        return

    try:
        save_precompute_horizon_index(
            year=ctx.year,
            artifact_hash=ctx.artifact_hash,
            boundary_signature=ctx.checkpoint_context.boundary_signature,
            anchor_race_name=ctx.targets.anchor_race_name,
            anchor_session_name=ctx.checkpoint_context.checkpoint,
            expected_targets=ctx.summary.target_races,
            ready_races=ctx.summary.ready_races,
            weather_scenarios=ctx.weather_scenarios,
            race_boundaries=ctx.race_boundaries,
        )
        if ctx.db_verification_enabled:
            horizon_state_key = f"{ctx.year}::{str(ctx.artifact_hash).strip()}"
            if not _runtime_state_record_exists(
                _STATE_NAMESPACE_PRECOMPUTE_HORIZON_INDEX, horizon_state_key
            ):
                ctx.summary.db_verification_warnings.append(
                    "Horizon-index write could not be verified in DB."
                )
    except _WARMUP_ERRORS as exc:
        error_message = f"horizon_index: {exc}"
        ctx.summary.errors.append(error_message)
        logger.warning("Could not persist warmup horizon index: %s", exc)


def _reconcile_completed_accuracy_for_summary(
    *,
    year: int,
    settings: dict[str, Any],
    detector: Any,
    summary: WarmupSummary,
    dry_run: bool,
) -> None:
    """Update completed-race accuracy and attach counts to a warmup summary."""
    if dry_run:
        return
    if not bool(settings.get("reconcile_accuracy_after_warmup", False)):
        return

    try:
        lookback_days = max(
            1,
            int(settings.get("accuracy_reconcile_lookback_days", 14)),
        )
    except (TypeError, ValueError):
        lookback_days = 14

    try:
        from src.systems.session_automation import reconcile_completed_prediction_accuracy

        reconciled_actuals, accuracy_snapshots = reconcile_completed_prediction_accuracy(
            year=year,
            lookback_days=lookback_days,
            lookahead_days=0,
            session_detector=detector,
        )
    except _WARMUP_ERRORS as exc:
        error_message = f"accuracy_reconcile: {exc}"
        summary.errors.append(error_message)
        logger.warning("Warmup accuracy reconciliation failed: %s", exc)
        return

    summary.reconciled_actuals.extend(reconciled_actuals)
    summary.accuracy_snapshots += int(accuracy_snapshots)


def _stage_reconcile_completed_accuracy(ctx: _WarmupRunState) -> None:
    """Stage 5: update prediction accuracy after completed races."""
    _reconcile_completed_accuracy_for_summary(
        year=ctx.year,
        settings=ctx.settings,
        detector=ctx.detector,
        summary=ctx.summary,
        dry_run=ctx.dry_run,
    )


def _validate_target_circuits(target_races: tuple[str, ...], year: int) -> dict[str, str]:
    """Return the later target races that map to no known circuit, each with its reason.

    The run skips those and goes on. An unmapped first race hard-fails the warmup, because
    the whole run is anchored on it.

    Prevents an unrecognised or migrating GP name from being warmed with another
    circuit's characteristics; the circuit registry must be updated first. A schedule
    location that is not registered also fails here, even for a name that would resolve:
    a known GP name at an unknown venue is how a moved race (2026 Bahrain GP at Sepang)
    silently picks up its old circuit's data.
    """
    from src.data.circuit_registry import is_registered_location
    from src.utils.schedule_location import location_for_race

    unresolved: dict[str, str] = {}
    for race_name in target_races:
        name = str(race_name).strip()
        if not name:
            continue
        location = location_for_race(int(year), name)
        if location and not is_registered_location(location):
            unresolved[name] = f"schedule location {location!r} is not registered"
            continue
        try:
            resolve_circuit(name, year=int(year), location=location)
        except CircuitResolutionError as exc:
            unresolved[name] = str(exc)
    if target_races and str(target_races[0]).strip() in unresolved:
        raise CircuitResolutionError(
            "Warmup aborted - unrecognised circuit(s). Register them in "
            "src/data/circuit_registry.py, then re-run:\n  "
            + "\n  ".join(f"{name}: {reason}" for name, reason in unresolved.items())
        )
    return unresolved


@contextmanager
def _warmup_lock(year: int) -> Iterator[bool]:
    """Hold the season's warmup lock; yields False when another worker has it."""
    if not should_write_to_db():
        yield True
        return
    lock_key = f"{_WARMUP_LOCK_KEY_PREFIX}::{int(year)}"
    # Render runs one instance of a cron job at a time and cancels the old one, so a lock
    # held by an earlier cron run belongs to a dead process. Other holders are respected.
    on_render_cron = bool(os.environ.get("RENDER", "").strip())
    lock_owner = (_RENDER_CRON_LOCK_PREFIX if on_render_cron else "") + uuid4().hex
    state_store = RuntimeStateStore()
    if on_render_cron:
        acquired = state_store.take_over_lock(
            lock_key,
            lock_owner,
            holder_prefix=_RENDER_CRON_LOCK_PREFIX,
            ttl_seconds=_WARMUP_LOCK_TTL_SECONDS,
        )
    else:
        acquired = state_store.acquire_lock(
            lock_key, lock_owner, ttl_seconds=_WARMUP_LOCK_TTL_SECONDS
        )
    if not acquired:
        logger.info("Warmup skipped: lock already held for key=%s", lock_key)
        yield False
        return
    try:
        yield True
    finally:
        try:
            state_store.release_lock(lock_key, lock_owner)
        except _WARMUP_ERRORS as exc:
            logger.warning("Could not release warmup lock %s: %s", lock_key, exc)


def _run_season_over_cycle(ctx: _WarmupRunState) -> WarmupSummary:
    """Learn a late result and refresh accuracy once no race is left to forecast."""
    summary = ctx.summary
    summary.reason = "no_upcoming_races"
    with _warmup_lock(ctx.year) as acquired:
        if not acquired:
            summary.status = "locked"
            summary.reason = "another_worker_holds_lock"
            return summary
        _stage_learn_completed_races(ctx)
        if summary.race_learning_updated:
            _stage_refresh_team_race_pace(ctx)
            _stage_refresh_team_strength_mapping(ctx)
            _stage_refresh_car_track_traits(ctx)
        _stage_reconcile_completed_accuracy(ctx)

    if summary.errors:
        summary.status = "partial_success"
    elif not (
        summary.race_learning_updated or summary.reconciled_actuals or summary.accuracy_snapshots
    ):
        summary.status = "nothing_to_do"
    return summary


def run_warmup_precompute_cycle(
    year: int,
    *,
    now_utc: datetime | None = None,
    dry_run: bool = False,
    verify_db_writes: bool = True,
) -> WarmupSummary:
    """Run one warmup precompute cycle.

    Delegates to five stage functions in order:

    0. ``_stage_learn_completed_races`` - apply completed race learning before
       artifact hashing, when enabled.
    0b. ``_stage_refresh_team_race_pace`` - measure team race pace for completed
       races the artifact lacks.
    0c. ``_stage_refresh_team_strength_mapping`` - add completed Q and R observations
       and refit the team strength seconds mapping.
    0d. ``_stage_refresh_car_track_traits`` - measure car traits for completed races
       and the upcoming track's profile.
    1. ``_stage_refresh_practice`` - pull completed FP sessions and update
       car characteristics for the anchor race.
    1b. ``_stage_measure_testing`` - from testing to the first race, measure finished
       testing days.
    2. ``_stage_load_predictor`` - resolve artifact hash and load the baseline
       predictor.
    3. ``_stage_compute_predictions`` - for each target race, ensure base
       features exist then generate per-weather predictions.
    4. ``_stage_save_horizon_index`` - persist the horizon index and mark
       which races have full weather coverage.
    5. ``_stage_reconcile_completed_accuracy`` - attach completed-session
       actuals and rebuild accuracy snapshots for recent races when enabled.

    Each stage reads and writes shared state through a ``_WarmupRunState``
    instance. ``_warmup_lock`` is held for all of them and released on any outcome.

    Anything in ``summary.errors`` makes the status ``partial_success``, and the script then
    exits nonzero. Waiting for a running session is not an error. With no race left, only
    late learning and accuracy run.
    """
    run_now = now_utc or datetime.now(UTC)
    summary = WarmupSummary(year=int(year), status="success", dry_run=bool(dry_run))

    db_verification_enabled = bool(verify_db_writes and _can_verify_db_writes())
    if verify_db_writes and not db_verification_enabled:
        summary.db_verification_warnings.append(
            "DB write verification is disabled because storage mode does not support DB read-after-write."
        )

    settings_raw = get_prediction_precompute_config()
    settings: dict[str, Any] = settings_raw if isinstance(settings_raw, dict) else {}
    horizon_races = max(1, int(settings.get("horizon_races", _DEFAULT_HORIZON_RACES)))
    weather_scenarios = _normalize_weather_scenarios(
        settings.get("weather_scenarios", list(_DEFAULT_WEATHER_SCENARIOS))
    )
    summary.weather_scenarios = list(weather_scenarios)

    targets = _resolve_warmup_targets(int(year), now_utc=run_now, horizon_races=horizon_races)
    detector = SessionDetector()
    if targets is None:
        return _run_season_over_cycle(
            _WarmupRunState(
                year=int(year),
                run_now=run_now,
                dry_run=bool(dry_run),
                db_verification_enabled=db_verification_enabled,
                settings=settings,
                weather_scenarios=weather_scenarios,
                targets=WarmupTargets("", False, ()),
                checkpoint_context=CheckpointContext("PRE", "PRE", "PRE", False, "", ""),
                detector=detector,
                summary=summary,
            )
        )

    summary.anchor_race_name = targets.anchor_race_name
    summary.target_races = list(targets.target_races)

    # A race that maps to no known circuit is never forecast, so a migrating/unknown GP name
    # (e.g. Spanish GP -> Madrid) never inherits another circuit's data. Update the registry.
    unmapped_races = _validate_target_circuits(targets.target_races, int(year))
    for race_name, reason in unmapped_races.items():
        summary.errors.append(f"{race_name} [circuit]: {reason}")
        logger.warning("Warmup skips %s: %s", race_name, reason)

    checkpoint_context = _resolve_checkpoint_context(
        year=int(year),
        race_name=targets.anchor_race_name,
        is_sprint=targets.anchor_is_sprint,
        now_utc=run_now,
        session_detector=detector,
        summary=None if dry_run else summary,
    )
    summary.checkpoint = checkpoint_context.checkpoint
    summary.expected_checkpoint = checkpoint_context.expected_checkpoint
    summary.latest_ready_checkpoint = checkpoint_context.latest_ready_checkpoint
    summary.reason = checkpoint_context.reason

    if not checkpoint_context.checkpoint_ready:
        if checkpoint_context.reason == "schedule_unavailable" or (
            checkpoint_context.reason.endswith("_overdue")
        ):
            summary.errors.append(f"{targets.anchor_race_name}: {checkpoint_context.reason}")
        if not dry_run:
            _record_not_ready_status(
                year=int(year),
                anchor_race_name=targets.anchor_race_name,
                context=checkpoint_context,
                now_utc=run_now,
            )
            _reconcile_completed_accuracy_for_summary(
                year=int(year),
                settings=settings,
                detector=detector,
                summary=summary,
                dry_run=bool(dry_run),
            )
        summary.status = "partial_success" if summary.errors else "not_ready"
        logger.info(
            "Warmup skipped: anchor=%s expected=%s ready=%s reason=%s",
            targets.anchor_race_name,
            checkpoint_context.expected_checkpoint,
            checkpoint_context.latest_ready_checkpoint,
            checkpoint_context.reason,
        )
        return summary

    ctx = _WarmupRunState(
        year=int(year),
        run_now=run_now,
        dry_run=bool(dry_run),
        db_verification_enabled=db_verification_enabled,
        settings=settings,
        weather_scenarios=weather_scenarios,
        targets=targets,
        checkpoint_context=checkpoint_context,
        detector=detector,
        summary=summary,
        unmapped_races=unmapped_races,
    )

    with _warmup_lock(int(year)) as acquired:
        if not acquired:
            summary.status = "locked"
            summary.reason = "another_worker_holds_lock"
            return summary
        _stage_seed_season(ctx)
        _stage_learn_completed_races(ctx)
        _stage_refresh_team_race_pace(ctx)
        _stage_refresh_team_strength_mapping(ctx)
        _stage_refresh_car_track_traits(ctx)
        _stage_refresh_practice(ctx)
        _stage_measure_testing(ctx)
        _stage_load_predictor(ctx)
        _stage_compute_predictions(ctx)
        _stage_save_horizon_index(ctx)
        _stage_reconcile_completed_accuracy(ctx)

    if summary.errors:
        summary.status = "partial_success"
    elif dry_run:
        summary.status = "dry_run"
    return summary
