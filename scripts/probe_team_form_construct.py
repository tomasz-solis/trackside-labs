"""Size plan row 14: team form from lap-time margins against the served position ranks.

Walk-forward over one season's main races. For each target race, every construct sees
the same earlier races with the served recency weights (round ** 0.3) and the served
qualifying/race blend (0.3 / 0.7):

- ``position_rank``: the served construct, ranks of classified positions from saved actuals.
- ``laptime_rank``: ranks of the stored qualifying gaps and green-flag race pace.
- ``laptime_margin``: the same gaps in seconds to the field median, sign flipped.
- ``served_strength``: the blended team strength the predictor serves for that race
  (position ranks shrunk toward the preseason prior twice), to size the double shrink.
- ``served_mapping``: served strength through the served seconds mapping's slope, to
  size the gap between the same-session mapping and the walk-forward line.

Targets at the target race: green-flag race pace gap (Pearson), team mean classified
finishing position (Spearman), qualifying gap (Pearson). A second table fits one
walk-forward line per construct on earlier races, as the seconds mapping does, and
scores it within each later race, so a construct whose spread does not track the real
spread loses there even when its order is right. Differences carry a 95% race
bootstrap interval. Reads saved predictions and stored gap artifacts; writes nothing.

Run: ``uv run python scripts/probe_team_form_construct.py --year 2026``
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from statistics import median

import numpy as np
from scipy.stats import pearsonr, spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.persistence.artifact_store import ArtifactStore  # noqa: E402
from src.predictors.baseline.data_support import (  # noqa: E402
    extract_target_actual_rows,
    row_is_dnf,
    score_teams_from_actual_rows,
)
from src.utils.env_file import load_env_file  # noqa: E402
from src.utils.team_mapping import map_team_to_characteristics  # noqa: E402
from src.utils.weekend import get_race_order_map  # noqa: E402

RECENCY_EXPONENT = 0.3
RACE_WEIGHT = 0.7
CONSTRUCTS = ("position_rank", "laptime_rank", "laptime_margin", "served_strength")
TARGETS = ("race_pace", "finish_position", "quali_gap")
BOOTSTRAP_DRAWS = 4000


def _to_median(gaps: dict[str, float]) -> dict[str, float]:
    """Gap to the field median, sign flipped so faster is larger."""
    mid = median(gaps.values())
    return {team: -(gap - mid) for team, gap in gaps.items()}


def _rank_score(gaps: dict[str, float]) -> dict[str, float]:
    """Rank on the served 1.0 (fastest) to 0.0 scale, ties averaged."""
    order = sorted(gaps.values())
    span = max(len(order) - 1, 1)
    return {
        team: 1.0 - (np.mean([i for i, v in enumerate(order) if v == gap]) / span)
        for team, gap in gaps.items()
    }


def _blend(quali: dict[str, float], race: dict[str, float]) -> dict[str, float]:
    """The served qualifying/race blend; a team with one side keeps that side."""
    out = {}
    for team in set(quali) | set(race):
        if team in quali and team in race:
            out[team] = (1 - RACE_WEIGHT) * quali[team] + RACE_WEIGHT * race[team]
        else:
            out[team] = quali.get(team, race.get(team))
    return out


def _weighted_form(history: list[tuple[int, dict[str, float]]]) -> dict[str, float]:
    """Recency-weighted mean per team over earlier races, weighted by round ** 0.3."""
    teams = {team for _, scores in history for team in scores}
    form = {}
    for team in teams:
        pairs = [(rnd, scores[team]) for rnd, scores in history if team in scores]
        weights = np.power([rnd for rnd, _ in pairs], RECENCY_EXPONENT)
        form[team] = float(np.average([v for _, v in pairs], weights=weights))
    return form


def _corr(kind: str, predictor: dict[str, float], target: dict[str, float]) -> float | None:
    """Pearson for gaps, Spearman for positions; positive means the construct orders right."""
    teams = sorted(set(predictor) & set(target))
    if len(teams) < 5:
        return None
    x = [predictor[t] for t in teams]
    y = [target[t] for t in teams]
    if kind == "finish_position":
        return float(-spearmanr(x, y).statistic)
    return float(pearsonr(x, y).statistic)


def _finish_positions(rows: list[dict[str, object]], known: set[str]) -> dict[str, float]:
    """Team mean classified finishing position, retirements excluded."""
    by_team: dict[str, list[int]] = {}
    for row in rows:
        team = map_team_to_characteristics(str(row.get("team", "")), known_teams=known)
        position = row.get("position")
        if team and isinstance(position, int) and position >= 1 and not row_is_dnf(row):
            by_team.setdefault(team, []).append(position)
    return {team: float(np.mean(p)) for team, p in by_team.items()}


def main() -> None:
    """Print per-construct mean correlations and margin-minus-served differences."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, default=2026)
    parser.add_argument("--from-race", type=int, default=5, help="first target round scored")
    args = parser.parse_args()
    logging.disable(logging.WARNING)
    load_env_file(Path(".env.local"))

    from src.predictors.baseline_2026 import Baseline2026Predictor
    from src.utils.prediction_logger import PredictionLogger

    predictor = Baseline2026Predictor(season_year=args.year)
    known = set(predictor.teams)
    order = get_race_order_map(args.year)
    store = ArtifactStore(data_root=Path("data"))
    race_pace = store.load_artifact(
        artifact_type="team_race_pace", artifact_key=f"{args.year}::team_race_pace"
    )["races"]
    traits = store.load_artifact(
        artifact_type="car_track_traits", artifact_key=f"{args.year}::car_track_traits"
    )["races"]
    quali_gaps = {
        race: data["quali_gaps"] for race, data in traits.items() if data.get("quali_gaps")
    }

    saved = PredictionLogger(
        predictions_dir=str(predictor._resolve_predictions_data_root() / "predictions")
    )
    actual_rows: dict[str, tuple[list, list]] = {}
    for payload in saved.get_all_predictions(args.year):
        race = str(payload.get("metadata", {}).get("race_name", "")).strip()
        quali_rows = extract_target_actual_rows(payload, target_key="main_qualifying")
        race_rows = extract_target_actual_rows(payload, target_key="grand_prix_race")
        if race in order and race_rows and race not in actual_rows:
            actual_rows[race] = (quali_rows, race_rows)

    races = sorted(
        (r for r in race_pace if r in quali_gaps and r in actual_rows and r in order), key=order.get
    )
    per_race: dict[str, list[tuple[str, int, float]]] = {}
    pooled: dict[str, list[tuple[int, float, float]]] = {}
    history: dict[str, list[tuple[int, dict[str, float]]]] = {c: [] for c in CONSTRUCTS[:3]}
    for race in races:
        rnd = order[race]
        quali_rows, race_rows = actual_rows[race]
        targets = {
            "race_pace": _to_median(race_pace[race]),
            "finish_position": _finish_positions(race_rows, known),
            "quali_gap": _to_median(quali_gaps[race]),
        }
        if all(history.values()):
            forms = {c: _weighted_form(h) for c, h in history.items()}
            forms["served_strength"] = {
                t: predictor.get_blended_team_strength(t, race) for t in known
            }
            for target, values in targets.items():
                for construct, form in forms.items():
                    value = _corr(target, form, values)
                    if value is not None:
                        per_race.setdefault(f"{target}|{construct}", []).append((race, rnd, value))
                    pooled.setdefault(f"{target}|{construct}", []).extend(
                        (rnd, form[t], values[t]) for t in sorted(set(form) & set(values))
                    )
        history["position_rank"].append(
            (
                rnd,
                _blend(
                    score_teams_from_actual_rows(quali_rows, known_teams=known)
                    if quali_rows
                    else {},
                    score_teams_from_actual_rows(race_rows, known_teams=known),
                ),
            )
        )
        history["laptime_rank"].append(
            (rnd, _blend(_rank_score(quali_gaps[race]), _rank_score(race_pace[race])))
        )
        history["laptime_margin"].append(
            (rnd, _blend(_to_median(quali_gaps[race]), _to_median(race_pace[race])))
        )

    rng = np.random.default_rng(42)
    print(
        f"{args.year}: {len(races)} races with gaps and saved actuals; targets from round {args.from_race}"
    )
    print(
        f"{'target':16s} {'construct':16s} {'n':>3s} {'mean corr':>9s} {'vs pos rank':>13s} {'95% CI':>18s}"
    )
    for target in TARGETS:
        base = {
            rnd: v
            for _, rnd, v in per_race.get(f"{target}|position_rank", [])
            if rnd >= args.from_race
        }
        for construct in CONSTRUCTS:
            rows = {
                rnd: v
                for _, rnd, v in per_race.get(f"{target}|{construct}", [])
                if rnd >= args.from_race
            }
            common = sorted(set(rows) & set(base))
            diffs = np.array([rows[r] - base[r] for r in common])
            mean = np.mean(list(rows.values()))
            if construct == "position_rank" or not len(diffs):
                print(f"{target:16s} {construct:16s} {len(rows):3d} {mean:9.3f}")
                continue
            draws = rng.choice(diffs, size=(BOOTSTRAP_DRAWS, len(diffs))).mean(axis=1)
            low, high = np.percentile(draws, [2.5, 97.5])
            print(
                f"{target:16s} {construct:16s} {len(rows):3d} {mean:9.3f} {diffs.mean():+13.3f} [{low:+.3f}, {high:+.3f}]"
            )

    from src.models.team_strength_mapping import load_live_team_strength_mappings

    mappings = load_live_team_strength_mappings()
    served_slopes = {
        "race_pace": mappings["race"].slope_s_per_unit,
        "quali_gap": mappings["qualifying"].slope_s_per_unit,
    }
    _print_pooled_fit(pooled, from_race=args.from_race, rng=rng, served_slopes=served_slopes)


def _print_pooled_fit(
    pooled: dict[str, list[tuple[int, float, float]]],
    *,
    from_race: int,
    rng: np.random.Generator,
    served_slopes: dict[str, float],
) -> None:
    """Walk-forward line on earlier races, R squared within each later race, pooled."""
    print()
    print("One walk-forward line per construct, R squared within each scored race")
    print(
        f"{'target':16s} {'construct':16s} {'R2':>7s} {'vs pos rank':>12s} {'95% CI':>18s} {'last slope':>11s}"
    )
    for target in TARGETS:
        sums: dict[str, dict[int, tuple[float, float]]] = {}
        slopes: dict[str, float] = {}
        trajectory: dict[int, float] = {}
        variants = [*CONSTRUCTS, "served_mapping"] if target in served_slopes else CONSTRUCTS
        for construct in variants:
            source = "served_strength" if construct == "served_mapping" else construct
            rows = np.array(pooled.get(f"{target}|{source}", []))
            per: dict[int, tuple[float, float]] = {}
            last_slope = float("nan")
            for rnd in sorted({int(r) for r in rows[:, 0]} if len(rows) else ()):
                train, test = rows[rows[:, 0] < rnd], rows[rows[:, 0] == rnd]
                if rnd < from_race or len({int(r) for r in train[:, 0]}) < 3:
                    continue
                slope, intercept = np.polyfit(train[:, 1], train[:, 2], 1)
                if construct == "served_mapping":
                    slope = served_slopes[target]
                    intercept = float(np.mean(train[:, 2] - slope * train[:, 1]))
                fitted = intercept + slope * test[:, 1]
                sse = float(np.sum((test[:, 2] - fitted) ** 2))
                sst = float(np.sum((test[:, 2] - test[:, 2].mean()) ** 2))
                per[rnd] = (sse, sst)
                last_slope = float(slope)
                if construct == "served_strength":
                    trajectory[rnd] = float(slope)
            sums[construct] = per
            slopes[construct] = last_slope
        base = sums["position_rank"]
        for construct, per in sums.items():
            if not per:
                continue
            r2 = 1 - sum(s for s, _ in per.values()) / sum(t for _, t in per.values())
            if construct == "position_rank":
                print(
                    f"{target:16s} {construct:16s} {r2:7.3f} {'':12s} {'':18s} {slopes[construct]:11.3f}"
                )
                continue
            common = np.array(sorted(set(per) & set(base)))
            draws = []
            for pick in rng.choice(common, size=(BOOTSTRAP_DRAWS, len(common))):
                own = 1 - sum(per[r][0] for r in pick) / sum(per[r][1] for r in pick)
                ref = 1 - sum(base[r][0] for r in pick) / sum(base[r][1] for r in pick)
                draws.append(own - ref)
            base_r2 = 1 - sum(base[r][0] for r in common) / sum(base[r][1] for r in common)
            low, high = np.percentile(draws, [2.5, 97.5])
            print(
                f"{target:16s} {construct:16s} {r2:7.3f} {r2 - base_r2:+12.3f} [{low:+.3f}, {high:+.3f}] {slopes[construct]:11.3f}"
            )
        steps = " ".join(f"r{rnd}:{value:.2f}" for rnd, value in sorted(trajectory.items()))
        print(f"{'':16s} served_strength walk-forward slope by round: {steps}")


if __name__ == "__main__":
    main()
