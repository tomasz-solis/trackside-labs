"""Score the models that run beside the live one, for the admin page.

Race by race, on the last forecast made from practice, as the accuracy page scores the live model.
The rule for a swap is in ``docs/MODEL_LEDGER.md`` (2027-01-01). Passing it swaps nothing by itself.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import numpy as np

from src.models.challengers import challenger_prediction_view
from src.pipeline.site_data import Forecast, RacePage, build_race_page

NAMESPACE = "contender_scores"
_SESSIONS = {"Q": "Qualifying", "R": "Race"}
_PRACTICE = ("PRE", "FP1", "FP2", "FP3")
# The rule, fixed before any result it is used on.
_FIRST_SEASON, _RACES_NEEDED, _FAR = 2027, 10, 10


def _last_from_practice(page: RacePage, session: str) -> Forecast | None:
    made = [f for f in page.forecasts if f.session == session and f.after in _PRACTICE]
    return made[-1] if made else None


def _misses(forecast: Forecast, page: RacePage) -> list[int]:
    result = {row.driver: row.position for row in page.results.get(forecast.session, [])}
    return [abs(row.position - result[row.driver]) for row in forecast.rows if row.driver in result]


def _verdict(year: int, row: Mapping[str, Any]) -> str:
    """Say in words where a contender stands against the rule."""
    if year < _FIRST_SEASON:
        return "Not counted: the rule starts in 2027"
    if row["races"] < _RACES_NEEDED:
        return f"Too early: {row['races']} of {_RACES_NEEDED} races"
    if row["low"] > 0:
        return "Too much to be chance"
    if row["high"] >= 0:
        return "Could be chance"
    if row["far"] > row["live_far"]:
        return "No pass: more misses of 10 places or more"
    return "Passes the rule"


def score_contenders(
    races: Sequence[Mapping[str, Any]], predictions: Sequence[Mapping[str, Any]], now: datetime
) -> dict[str, Any]:
    """Return one season's table: a row per session and contender, and the races it rests on.

    A race counts when both models forecast the session in the same saved forecast, so they knew
    the same. ``difference`` is contender minus live in places; below zero the contender is closer.
    """
    races = sorted((race for race in races if race.get("cars")), key=lambda race: race["round"])
    names = sorted({name for saved in predictions for name in saved.get("challengers") or {}})
    views = {
        name: [
            view
            for saved in predictions
            if (view := challenger_prediction_view(dict(saved), name)) is not None
        ]
        for name in names
    }
    pairs: dict[tuple[str, str], list[tuple[list[int], list[int]]]] = {}
    last = ""
    for race in races:
        live_page = build_race_page(race, predictions, now)
        for name in names:
            page = build_race_page(race, views[name], now)
            for session in _SESSIONS:
                live = _last_from_practice(live_page, session)
                other = _last_from_practice(page, session)
                if not live or not other or live.saved_at != other.saved_at:
                    continue
                both = (_misses(live, live_page), _misses(other, page))
                if all(both):
                    pairs.setdefault((session, name), []).append(both)
                    last = race["race"]

    year = int(races[0]["year"]) if races else 0
    rows = []
    for (session, name), found in sorted(pairs.items()):
        mine = np.array([np.mean(live) for live, _ in found])
        theirs = np.array([np.mean(other) for _, other in found])
        gap = theirs - mine
        draws = np.random.default_rng(0).integers(0, len(gap), (10_000, len(gap)))
        low, high = np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])
        row = {
            "session": _SESSIONS[session],
            "model": name,
            "races": len(found),
            "live": round(float(mine.mean()), 2),
            "contender": round(float(theirs.mean()), 2),
            "difference": round(float(gap.mean()), 2),
            "low": round(float(low), 3),
            "high": round(float(high), 3),
            "live_far": sum(miss >= _FAR for live, _ in found for miss in live),
            "far": sum(miss >= _FAR for _, other in found for miss in other),
        }
        rows.append({**row, "verdict": _verdict(year, row)})
    return {"year": year, "last_race": last, "rows": rows}
