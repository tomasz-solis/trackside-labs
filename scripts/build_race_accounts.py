"""Measure each finished race once: account, gap trace, tyres, results, team and driver pace.

Runs on its own, after the forecasts, so a failure here never touches a forecast.
``scripts/export_site_data.py`` turns these files into the public pages.

    uv run python scripts/build_race_accounts.py --year 2026 --rounds 1 2 --out data/race_accounts
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import fastf1
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.race_account import (  # noqa: E402
    account_line,
    qualifying_pace,
    race_account,
    race_trace,
    team_pace,
    teammate_gaps,
    top_speed,
)
from src.data.actual_results_fetcher import fetch_actual_session_results  # noqa: E402
from src.data.openf1_session import get_session  # noqa: E402
from src.pipeline.cache import enable_fastf1_cache  # noqa: E402
from src.utils.team_mapping import map_team_to_characteristics  # noqa: E402

logger = logging.getLogger(__name__)

_SESSIONS = {
    "Practice 1": "FP1",
    "Practice 2": "FP2",
    "Practice 3": "FP3",
    "Sprint Shootout": "SQ",
    "Sprint Qualifying": "SQ",
    "Sprint": "SPRINT",
    "Qualifying": "Q",
    "Race": "R",
}
# The two result sources spell these differently.
_NAMES = {"HUL": "Hülkenberg", "PER": "Pérez"}


def _sessions(event: pd.Series) -> dict[str, str]:
    """Return each session's scheduled start in UTC."""
    starts = {}
    for number in range(1, 6):
        code = _SESSIONS.get(str(event[f"Session{number}"]))
        start = event[f"Session{number}DateUtc"]
        if code and pd.notna(start):
            starts[code] = pd.Timestamp(start).tz_localize("UTC").isoformat()
    return starts


def _finish(result: pd.Series, total: int) -> str:
    """Return how a car's race ended, from the official classification."""
    code = str(result.get("ClassifiedPosition") or "").strip().upper()
    if code == "W" or str(result.get("Status")).lower() == "did not start":
        return "not_started"
    if code in ("D", "E"):
        return "disqualified"
    if code and not code.isdigit():
        return "retired"
    return "finished" if int(result["Laps"]) >= total else "lapped"


def _team(name: object) -> str:
    return map_team_to_characteristics(str(name)) or str(name)


def _other_results(year: int, race: str, sessions: dict[str, str]) -> dict[str, list[dict]]:
    """Return the official order of qualifying and, on sprint weekends, SQ and the sprint."""
    results = {}
    for code in ("SQ", "SPRINT", "Q"):
        if code not in sessions:
            continue
        rows = fetch_actual_session_results(year, race, "Sprint" if code == "SPRINT" else code)
        if not rows:
            raise RuntimeError(f"no {code} result for {race}")
        results[code] = [
            {
                "position": int(row["position"]),
                "driver": str(row["driver"]),
                "team": _team(row["team"]),
            }
            for row in sorted(rows, key=lambda row: int(row["position"]))
        ]
    return results


def build_race(year: int, round_number: int) -> dict:
    """Load one race's laps and results and return its account."""
    event = fastf1.get_event(year, round_number)
    race = str(event["EventName"])
    sessions = _sessions(event)
    session = get_session(year, race, "R", weather=True, messages=True)
    qualifying = get_session(year, race, "Q")
    results = session.results.copy()
    results["LastName"] = [
        _NAMES.get(code, name)
        for code, name in zip(results["Abbreviation"], results["LastName"], strict=True)
    ]
    account = race_account(session.laps, results)
    if account["winner"] is None:
        raise RuntimeError(account["reason"])
    trace = race_trace(session.laps, account)
    official = results.set_index("Abbreviation")
    for car in account["cars"]:
        car["line"] = account_line(car, red_flag=account.get("red_flag", False))
        result = official.loc[car["driver"]]
        car["team"] = _team(result["TeamName"])
        car["laps_completed"] = int(result["Laps"])
        car["finish"] = _finish(result, account["laps"])
        car.update(trace["cars"][car["driver"]])
    return {
        "year": year,
        "round": round_number,
        "race": race,
        "sessions": sessions,
        "results": _other_results(year, race, sessions),
        "neutral_laps": trace["neutral_laps"],
        "team_pace": {_team(team): gap for team, gap in team_pace(session.laps).items()},
        "qualifying_pace": {
            _team(team): gap for team, gap in qualifying_pace(qualifying.results).items()
        },
        "top_speed": {
            _team(team): speed
            for team, speed in top_speed(qualifying.laps, qualifying.results).items()
        },
        "teammates": [
            {**pair, "team": _team(pair["team"])}
            for pair in teammate_gaps(
                session.laps, session.weather_data, session.results, qualifying.results
            )
        ],
        **account,
    }


def main(argv: list[str] | None = None) -> int:
    """Build the requested races. Return 1 when any race could not be built."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--rounds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    enable_fastf1_cache()
    args.out.mkdir(parents=True, exist_ok=True)
    failed = []
    for round_number in args.rounds:
        try:
            account = build_race(args.year, round_number)
        except Exception as exc:  # noqa: BLE001 - one bad race must not stop the others
            logger.error("Round %s failed: %s", round_number, exc)
            failed.append(round_number)
            continue
        path = args.out / f"{args.year}_{round_number:02d}.json"
        path.write_text(
            json.dumps(account, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
