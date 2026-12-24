"""Write where each race was won or lost, one JSON file per race.

Runs on its own, after the forecasts, so a failure here never touches a forecast.

    uv run python scripts/build_race_accounts.py --year 2026 --rounds 1 2 --out data/race_accounts
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import fastf1

from src.analysis.race_account import account_line, race_account
from src.data.openf1_session import get_session
from src.pipeline.cache import enable_fastf1_cache

logger = logging.getLogger(__name__)


def build_race(year: int, round_number: int) -> dict:
    """Load one race's laps and results and return its account."""
    race = str(fastf1.get_event(year, round_number)["EventName"])
    session = get_session(year, race, "R")
    account = race_account(session.laps, session.results)
    names = {car["driver"]: car["name"] for car in account["cars"]}
    for car in account["cars"]:
        car["line"] = account_line(
            car, names.get(account["winner"], ""), red_flag=account.get("red_flag", False)
        )
    return {
        "year": year,
        "round": round_number,
        "race": race,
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
