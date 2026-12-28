"""``qualifying_ridge``: the ML probe's stacked qualifying ridge, served since model 3.8.

``ridge_qualifying_section`` reorders the champion's predicted main qualifying grid,
and the race starts from that grid (ledger 2026-11-10). ``qualifying_ridge`` is the
same forecast as a challenger, for replay roots built before 3.8.

Ledger 2026-10-08: a ridge on seven features, one of them the champion's own forecast,
scored corr 0.935 vs 0.930 and MAE 1.64 vs 1.76 on rounds 5 to 14 (``unresolvable``).
On the leak-free replay of 3.6 this challenger beats the champion on both seeds, MAE
-0.19 and -0.18 (ledger 2026-10-31). Here it forecasts main qualifying at every checkpoint, refitted each time on earlier
events only:

- training rows: each earlier event's forecast saved at its last checkpoint before
  qualifying (FP3, or SQ on a sprint weekend), with that event's actual qualifying;
- features: the champion's position, recent qualifying form of driver and team, the
  driver's gap to his teammate, the team's measured qualifying gap in seconds, and this
  weekend's practice pace (team gap and driver delta) from the sessions run so far.

Needs at least ``MIN_TRAINING_EVENTS`` earlier events; before that it forecasts nothing.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from src.models import ml_challenger as ml
from src.utils.car_snapshot_history import snapshot_artifact_key

logger = logging.getLogger(__name__)

Rows = list[dict[str, Any]]

TARGET = "main_qualifying"
FEATURES = (
    "champion_q",
    "drv_q_mean3",
    "team_q_mean3",
    "team_quali_gap_s",
    "fp_short_gap_pct",
    "fp_driver_short_s",
    "drv_vs_mate_q",
)
MIN_TRAINING_EVENTS = 4
# Practice sessions a qualifying forecast may see, by checkpoint. Sprint and qualifying
# results never enter the practice features.
_VISIBLE_SESSIONS = {
    "PRE": (),
    "FP1": ("FP1",),
    "FP2": ("FP1", "FP2"),
    "FP3": ("FP1", "FP2", "FP3"),
    "SQ": ("FP1", "SQ"),
    "SPRINT": ("FP1", "SQ"),
}
_LAST_PRE_QUALIFYING = {"normal": "FP3", "sprint": "SQ"}
# The latest practice first; one that was called off has no order, so the one before it counts.
# SQ is not here: the champion already blends that result (``sprint_quali_result_blend_weight``).
_PRACTICE_BEFORE = {"FP1": ("FP1",), "FP2": ("FP2", "FP1"), "FP3": ("FP3", "FP2", "FP1")}


def _order(rows: Sequence[dict[str, Any]] | None) -> dict[str, int]:
    return {
        str(row["driver"]): int(row["position"])
        for row in rows or []
        if row.get("driver") and row.get("position") is not None
    }


def _champion_order(rows: Sequence[dict[str, Any]] | None) -> dict[str, int]:
    """The champion's slots; a forecast served by the ridge (3.8) keeps them in ``champion_position``."""
    return {
        str(row["driver"]): int(row.get("champion_position") or row["position"])
        for row in rows or []
        if row.get("driver") and row.get("position") is not None
    }


def _teams(rows: Sequence[dict[str, Any]] | None) -> dict[str, str]:
    return {str(row["driver"]): str(row.get("team", "")) for row in rows or [] if row.get("driver")}


class _Snapshots:
    """Practice snapshot payloads from the checkpoint predictor's artifact store."""

    def __init__(self, predictor: Any, year: int) -> None:
        self.store = getattr(predictor, "artifact_store", None)
        self.year = year
        self._cache: dict[tuple[str, str], dict[str, Any] | None] = {}

    def load(self, race: str, sessions: Sequence[str]) -> list[dict[str, Any]]:
        payloads = []
        for session in sessions:
            key = (race, session)
            if key not in self._cache:
                payload = None
                if self.store is not None:
                    try:
                        payload = self.store.load_artifact(
                            "car_characteristics_snapshot",
                            snapshot_artifact_key(self.year, race, session),
                        )
                    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                        logger.debug("No snapshot for %s %s: %s", race, session, exc)
                self._cache[key] = payload if isinstance(payload, dict) else None
            cached = self._cache[key]
            if cached is not None:
                payloads.append(cached)
        return payloads


def _quali_gaps(predictor: Any, year: int) -> dict[str, dict[str, float]]:
    """Measured qualifying gap per team per race: the store first, then the committed file."""
    from src.extractors.car_track_traits import load_car_track_traits

    races = load_car_track_traits(year, store=getattr(predictor, "artifact_store", None))["races"]
    return {race: data["quali_gaps"] for race, data in races.items() if data.get("quali_gaps")}


def _feature_rows(
    *,
    race: str,
    champion_rows: Sequence[dict[str, Any]],
    prior: Sequence[tuple[str, dict[str, int], dict[str, str]]],
    practice: list[dict[str, Any]],
    quali_gaps: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """One row per driver for one event, from earlier events and visible practice only."""
    actual = {name: order for name, order, _ in prior}
    team_of = {name: teams for name, _, teams in prior}
    names = [name for name, _, _ in prior]
    last3 = names[-3:]
    team_practice = ml.practice_features_from_payloads(practice)
    driver_practice = ml.driver_practice_deltas_from_payloads(practice)
    team_gap = ml._centred_mean(quali_gaps, [name for name in names if name in quali_gaps])
    champion = _champion_order(champion_rows)
    current_team = _teams(champion_rows)
    rows = []
    for driver, team in current_team.items():
        mates = [d for d, t in current_team.items() if t == team and d != driver]
        team_drivers = [d for d, t in current_team.items() if t == team]
        mate_gap = [
            actual[r][driver] - actual[r][mate]
            for r in names
            for mate in mates
            if driver in actual[r] and mate in actual[r] and team_of[r].get(mate) == team
        ]
        rows.append(
            {
                "race": race,
                "driver": driver,
                "team": team,
                "champion_q": champion.get(driver, np.nan),
                "drv_q_mean3": ml._mean_position(actual, [driver], last3),
                "team_q_mean3": ml._mean_position(actual, team_drivers, last3),
                "drv_vs_mate_q": float(np.mean(mate_gap)) if mate_gap else np.nan,
                "team_quali_gap_s": team_gap.get(team, np.nan),
                "fp_short_gap_pct": (
                    team_practice.at[team, "fp_short_gap_pct"]
                    if team in team_practice.index and "fp_short_gap_pct" in team_practice
                    else np.nan
                ),
                "fp_driver_short_s": (
                    driver_practice.at[driver, "fp_driver_short_s"]
                    if driver in driver_practice.index and "fp_driver_short_s" in driver_practice
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _training_events(ctx: Any) -> list[tuple[str, dict[str, Any], list[dict[str, Any]]]]:
    """Earlier events as (race, last pre-qualifying forecast, actual qualifying), in order."""
    events = []
    seen: set[str] = set()
    for prediction in ctx.prior_predictions():
        metadata = prediction.get("metadata", {})
        race = str(metadata.get("race_name", ""))
        fmt = str(metadata.get("weekend_format", "normal"))
        if race in seen or str(
            metadata.get("session_name", "")
        ).upper() != _LAST_PRE_QUALIFYING.get(fmt, "FP3"):
            continue
        actual = ((prediction.get("actuals") or {}).get("targets") or {}).get(TARGET)
        if actual:
            seen.add(race)
            events.append((race, prediction, actual))
    return events


def _earlier_events(ctx: Any) -> list[tuple[str, dict[str, Any] | None, list[dict[str, Any]]]]:
    """Earlier events with a qualifying result, in order, as (race, forecast or None, actual).

    An event without a saved last pre-qualifying forecast still counts for recent form; it
    only gives no training row. Live 2026 lost three (Japan, Mexico City, Las Vegas), and
    skipping their results built Qatar's form from Singapore, the US and São Paulo.
    """
    training = {race: (forecast, actual) for race, forecast, actual in _training_events(ctx)}
    events: dict[str, tuple[str, dict[str, Any] | None, list[dict[str, Any]]]] = {}
    for prediction in ctx.prior_predictions():
        race = str(prediction.get("metadata", {}).get("race_name", ""))
        actual = ((prediction.get("actuals") or {}).get("targets") or {}).get(TARGET)
        if race and actual and race not in events:
            events[race] = (race, *training.get(race, (None, actual)))
    return list(events.values())


def _seen_features(current: pd.DataFrame, config: Any) -> list[str]:
    """The features to fit and serve on at this checkpoint.

    The ridge trains on last pre-qualifying forecasts, which see practice. At PRE no driver
    has practice, so the median stand-in adds the same value to every score, while the
    other weights were fitted beside practice. With
    ``baseline_predictor.qualifying.ridge_drop_unseen_features`` on, a feature missing
    for every driver is left out of the fit, so the other weights are fitted without it.
    """
    from src.utils import config_loader

    cfg = config or config_loader
    if not cfg.get("baseline_predictor.qualifying.ridge_drop_unseen_features", False):
        return list(FEATURES)
    return [name for name in FEATURES if current[name].notna().any()]


def qualifying_ridge(ctx: Any) -> dict[str, list[dict[str, Any]]]:
    """Forecast main qualifying with a ridge refitted on earlier events."""
    champion_rows = ctx.champion_targets.get(TARGET)
    if not champion_rows:
        return {}
    events = _earlier_events(ctx)
    if sum(forecast is not None for _, forecast, _ in events) < MIN_TRAINING_EVENTS:
        return {}
    snapshots = _Snapshots(ctx.predictor, ctx.year)
    quali_gaps = _quali_gaps(ctx.predictor, ctx.year)

    frames: list[pd.DataFrame] = []
    prior: list[tuple[str, dict[str, int], dict[str, str]]] = []
    for race, prediction, actual_rows in events:
        actual = _order(actual_rows)
        if prediction is not None:
            rows = (prediction.get("targets") or {}).get(TARGET, {}).get("predicted_order") or []
            fmt = str(prediction.get("metadata", {}).get("weekend_format", "normal"))
            checkpoint = _LAST_PRE_QUALIFYING.get(fmt, "FP3")
            frame = _feature_rows(
                race=race,
                champion_rows=rows,
                prior=prior,
                practice=snapshots.load(race, _VISIBLE_SESSIONS[checkpoint]),
                quali_gaps=quali_gaps,
            )
            frame["y"] = frame["driver"].map(actual)
            frames.append(frame)
        prior.append((race, actual, _teams(actual_rows)))

    train = pd.concat(frames, ignore_index=True).dropna(subset=["y"])
    current = _feature_rows(
        race=ctx.race_name,
        champion_rows=champion_rows,
        prior=prior,
        practice=snapshots.load(ctx.race_name, _VISIBLE_SESSIONS.get(ctx.checkpoint_session, ())),
        quali_gaps=quali_gaps,
    )
    features = _seen_features(current, getattr(ctx.predictor, "config", None))
    model = ml.ridge_model().fit(train[features], train["y"])
    current["score"] = model.predict(current[features])
    current = current.sort_values(["score", "champion_q", "driver"])
    by_driver = {str(row["driver"]): row for row in champion_rows}
    return {
        TARGET: [
            {
                "driver": driver,
                "team": by_driver[driver].get("team"),
                "position": position,
                "champion_position": int(by_driver[driver].get("position") or 0),
                "score": round(float(score), 4),
            }
            for position, (driver, score) in enumerate(
                zip(current["driver"], current["score"], strict=True), start=1
            )
        ]
    }


def _practice_order(year: int, race_name: str, checkpoint_session: str) -> list[str]:
    """Drivers in the order of the last practice the checkpoint may see; empty without one.

    A saved practice forecast is never replaced, and OpenF1 is closed around live sessions.
    So without its order the fastest laps give it: among drivers with a time the same order
    in 43 of 53 practices of 2026, all 8 of rounds 1 to 4 included (MODEL_LEDGER 2026-12-26).
    """
    from src.data import openf1, openf1_session

    for session in _PRACTICE_BEFORE.get(checkpoint_session, ()):
        try:
            rows = openf1.fetch_session_results(year, race_name, session)
            return [str(row["driver"]) for row in rows]
        except openf1.OpenF1Unavailable as exc:
            logger.warning("No OpenF1 order for %s %s %s: %s", year, race_name, session, exc)
        try:
            laps = openf1_session.get_session(year, race_name, session).laps
            best = laps.groupby("Driver")["LapTime"].min().sort_values(kind="stable")
        except Exception as exc:  # noqa: BLE001 - the practice before, or the champion, serves
            logger.warning("No laps for %s %s %s: %s", year, race_name, session, exc)
            continue
        if best.notna().any():
            return [str(driver) for driver in best.index]  # no time set: last, as in OpenF1
    return []


def _practice_mix(grid: Sequence[dict[str, Any]], practice: Sequence[str], share: float) -> Rows:
    """The champion's grid pulled toward the practice order by ``share``.

    A driver without a practice place keeps the champion's; a tie goes to the driver the
    champion had ahead.
    """
    champion = {str(row["driver"]): int(row["position"]) for row in grid}
    place = {
        driver: number
        for number, driver in enumerate((d for d in practice if d in champion), start=1)
    }
    ranked = sorted(
        champion,
        key=lambda d: ((1 - share) * champion[d] + share * place.get(d, champion[d]), champion[d]),
    )
    return [{"driver": driver, "position": number} for number, driver in enumerate(ranked, 1)]


def _opens_the_season(year: int, race_name: str) -> bool:
    """Whether the race is in the rounds that always come before the ridge, by the calendar.

    Later in the season missing forecasts can also leave the ridge without its events. There
    the practice mix has no evidence for it, so the champion serves.
    """
    from src.utils.weekend import get_race_order_map

    number = get_race_order_map(year).get(race_name)
    if number is None:
        logger.warning("No round for %s %s, so no practice mix", year, race_name)
    return number is not None and number <= MIN_TRAINING_EVENTS


def ridge_qualifying_section(
    section: dict[str, Any],
    *,
    predictor: Any,
    historical_predictions: list[dict[str, Any]] | None,
    year: int,
    race_name: str,
    checkpoint_session: str,
) -> dict[str, Any]:
    """Return a predicted main qualifying section in the ridge's order (model 3.8).

    Each driver keeps the champion's row, with ``median_position``, ``p5`` and ``p95``
    moved by the same number of places, because the race samples its starting grid
    around them. ``champion_position`` keeps the champion's slot, which the ridge reads
    as a feature at later events. The section comes back unchanged when
    ``baseline_predictor.qualifying.ridge_order`` is off or when the ridge fails.

    Before ``MIN_TRAINING_EVENTS`` earlier events there is no ridge. Then, in as many first
    rounds of the calendar, ``baseline_predictor.qualifying.practice_order_share`` mixes in the
    order of the last practice, in the same way. At 0, in a later round, or without a practice,
    the section is unchanged.
    """
    from src.models.challengers import ChallengerContext
    from src.utils import config_loader

    cfg = getattr(predictor, "config", None) or config_loader
    grid = list(section.get("grid") or [])
    if not cfg.get("baseline_predictor.qualifying.ridge_order", False) or not grid:
        return section
    ctx = ChallengerContext(
        year=int(year),
        race_name=str(race_name).strip(),
        checkpoint_session=str(checkpoint_session).strip().upper(),
        champion_targets={TARGET: grid},
        historical_predictions=historical_predictions or [],
        predictor=predictor,
        prediction_data={"metadata": {"year": int(year), "race_name": str(race_name).strip()}},
    )
    try:
        ranked = qualifying_ridge(ctx).get(TARGET)
    except Exception as exc:  # noqa: BLE001 - the champion order serves when the ridge fails
        logger.warning("Ridge qualifying order failed for %s %s: %s", year, race_name, exc)
        return section
    source = "qualifying_ridge"
    if not ranked:
        share = float(cfg.get("baseline_predictor.qualifying.practice_order_share", 0.0))
        practice = (
            _practice_order(ctx.year, ctx.race_name, ctx.checkpoint_session)
            if share > 0 and _opens_the_season(ctx.year, ctx.race_name)
            else []
        )
        if not practice:
            return section
        ranked = _practice_mix(grid, practice, share)
        source = "practice_mix"

    champion = {str(row["driver"]): row for row in grid}
    field_size = len(grid)
    served = []
    for ranked_row in ranked:
        row = dict(champion[str(ranked_row["driver"])])
        shift = int(ranked_row["position"]) - int(row["position"])
        for key in ("median_position", "p5", "p95"):
            if isinstance(row.get(key), int | float):
                row[key] = min(field_size, max(1, row[key] + shift))
        row["champion_position"] = int(row["position"])
        row["position"] = int(ranked_row["position"])
        served.append(row)
    return {**section, "grid": served, "qualifying_order_source": source}
