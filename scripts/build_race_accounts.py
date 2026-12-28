"""Measure each finished race once: account, gap trace, tyres, results, team and driver pace.

Runs on its own, after the forecasts, so a failure here never touches a forecast.
``scripts/export_site_data.py`` turns these files into the public pages.

    uv run python scripts/build_race_accounts.py --year 2026 --rounds 1 2 --out data/race_accounts
    uv run python scripts/build_race_accounts.py --year 2027 --next --out data/race_accounts

A race measured before is left alone unless ``--rebuild`` is given. ``--next`` writes the name and
session times of the next race, so that it has a page before it is run, and of any race that has
begun and is not measured yet, so that it keeps that page until its result is in.

The hourly run (``scripts/start_cron.sh``) uses ``--finished --store --next``: every race that is over
and not measured yet, kept in the database because the disk of that run is thrown away.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import fastf1
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.lap_parts import lap_shape, qualifying_parts  # noqa: E402
from src.analysis.race_account import (  # noqa: E402
    account_line,
    completed_laps,
    driver_gaps,
    qualifying_events,
    qualifying_pace,
    race_account,
    race_trace,
    team_pace,
    teammate_gaps,
    top_speed,
)
from src.data import openf1  # noqa: E402
from src.data.actual_results_fetcher import fetch_actual_session_results  # noqa: E402
from src.data.openf1_session import get_session  # noqa: E402
from src.persistence.artifact_store import ArtifactStore  # noqa: E402
from src.persistence.config import should_read_db_first, should_write_to_db  # noqa: E402
from src.pipeline.cache import enable_fastf1_cache  # noqa: E402
from src.pipeline.site_data import replace_file  # noqa: E402
from src.utils.fastf1_resilience import (  # noqa: E402
    install_archive_guard,
    restore_f1tv_token,
    save_f1tv_token,
)
from src.utils.json_io import read_json_object  # noqa: E402
from src.utils.peak_memory import peak_memory  # noqa: E402
from src.utils.season_calendar import season_event, season_schedule  # noqa: E402
from src.utils.team_mapping import map_team_to_characteristics  # noqa: E402

logger = logging.getLogger(__name__)

ARTIFACT_TYPE = "race_account"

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
# Two hours of racing, stops included, and the half hour OpenF1 stays closed after a session.
_MEASURED_AFTER = timedelta(hours=3)
# The two result sources spell these differently.
_NAMES = {"CAM": "Câmara", "HUL": "Hülkenberg", "PER": "Pérez"}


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


def _practice_order(year: int, race: str, sessions: dict[str, str]) -> list[str]:
    """Return the drivers in the order of the last practice before qualifying.

    Empty on a sprint weekend, where sprint qualifying is the later and better guide. A practice
    that was called off has no order, so the one before it counts.
    """
    if "SQ" in sessions:
        return []
    for code in ("FP3", "FP2", "FP1"):
        try:
            rows = openf1.fetch_session_results(year, race, code)
        except openf1.OpenF1TransportError:
            raise
        except openf1.OpenF1Unavailable:
            continue
        return [row["driver"] for row in rows]
    return []


def _qualifying_laps(year: int, race: str, results: pd.DataFrame) -> dict[str, dict | None]:
    """Return where each qualifying lap was won or lost, and the shape of the track's lap."""
    session = get_session(year, race, "Q", telemetry=True)
    return {"qualifying_parts": qualifying_parts(session, results), "track": lap_shape(session)}


def build_race(year: int, round_number: int) -> dict:
    """Load one race's laps and results and return its account."""
    event = season_event(year, round_number, fastf1.get_event)
    race = str(event["EventName"])
    sessions = _sessions(event)
    session = get_session(year, race, "R", weather=True, messages=True)
    qualifying = get_session(year, race, "Q")
    results = session.results.copy()
    results["LastName"] = [
        _NAMES.get(code, name)
        for code, name in zip(results["Abbreviation"], results["LastName"], strict=True)
    ]
    laps = completed_laps(session.laps, results)
    account = race_account(laps, results)
    if account["winner"] is None:
        raise RuntimeError(account["reason"])
    trace = race_trace(laps, account)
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
        "practice_order": _practice_order(year, race, sessions),
        "qualifying_events": qualifying_events(qualifying.laps, qualifying.results),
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
        "driver_gaps": driver_gaps(session.laps, session.weather_data),
        **_qualifying_laps(year, race, qualifying.results),
        **account,
    }


def _calendar(year: int) -> list[dict]:
    """Return every race with a start time, in order. Raises ValueError without a calendar."""
    schedule = season_schedule(year, fastf1.get_event_schedule, include_testing=False)
    if schedule.empty:
        raise ValueError(f"there is no {year} calendar yet")
    races: list[dict] = [
        {
            "year": year,
            "round": int(event["RoundNumber"]),
            "race": str(event["EventName"]),
            "sessions": _sessions(event),
        }
        for _, event in schedule.iterrows()
    ]
    return [race for race in races if "R" in race["sessions"]]


def _start(race: dict) -> datetime:
    return datetime.fromisoformat(race["sessions"]["R"])


def races_to_next(year: int, now: datetime) -> list[dict]:
    """Return what the calendar knows of every race that has begun and of the one after them."""
    races = _calendar(year)
    return races[: sum(_start(race) <= now for race in races) + 1]


def finished_rounds(year: int, now: datetime) -> list[int]:
    """Return the races that are over and whose data is out."""
    return [race["round"] for race in _calendar(year) if _start(race) + _MEASURED_AFTER <= now]


def _stored_rounds(year: int) -> set[int]:
    """Return the races the database holds. Raises when it cannot be read."""
    rows = ArtifactStore().list_artifacts(
        ARTIFACT_TYPE, key_prefix=f"{year}::", limit=1000, data_fields=("round",), strict=True
    )
    return {int(row["artifact_key"].split("::")[1]) for row in rows}


def _store(race: dict) -> None:
    """Keep one race in the database, or raise: a copy on this disk alone would be lost."""
    key = f"{race['year']}::{race['round']:02d}"
    if ArtifactStore().save_artifact(ARTIFACT_TYPE, key, race).get("storage") == "file_only":
        raise RuntimeError(f"the database did not take {key}")


def _measured(path: Path) -> bool:
    """Return whether this race file holds a result, not only the times of a race to come."""
    return path.exists() and bool(read_json_object(path).get("cars"))


def _missing(race: dict) -> str:
    """Return how many qualifying laps lack each measure, or nothing when all are there."""
    laps = [row for part in race.get("qualifying_parts", {}).values() for row in part.values()]
    gaps = {name: sum(name not in lap for lap in laps) for name in ("straights", "braking")}
    return ", ".join(f"{name} in {gap} of {len(laps)}" for name, gap in gaps.items() if gap)


def _encode(race: dict) -> bytes:
    """Return one race file's content, or raise on a missing number."""
    text = json.dumps(race, indent=1, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return (text + "\n").encode("utf-8")


def main(argv: list[str] | None = None) -> int:
    """Build the requested races. Return 1 when any race could not be built, 2 without a database."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--rounds", type=int, nargs="+", default=[])
    parser.add_argument("--finished", action="store_true", help="every race that is over")
    parser.add_argument("--store", action="store_true", help="keep races in the database too")
    parser.add_argument(
        "--next", action="store_true", help="write the times of races without a result"
    )
    parser.add_argument("--rebuild", action="store_true", help="measure finished races again")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not (args.rounds or args.finished or args.next):
        parser.error("give --rounds, --finished or --next")
    if args.store and not (should_write_to_db() and should_read_db_first()):
        logger.error("--store needs USE_DB_STORAGE to name a database mode")
        return 2

    enable_fastf1_cache()
    install_archive_guard()
    token = restore_f1tv_token()
    try:
        return _run(args)
    finally:
        save_f1tv_token(token)


def _run(args: argparse.Namespace) -> int:
    """Measure what is missing, then write the races without a result. Return 1 if any failed."""
    now = datetime.now(UTC)
    try:
        rounds = args.rounds or (finished_rounds(args.year, now) if args.finished else [])
        stored = _stored_rounds(args.year) if args.store else set()
    except Exception as exc:  # noqa: BLE001 - without either list every race would look new
        logger.error("Nothing measured: %s", exc)
        return 1
    failed = []
    for round_number in rounds:
        path = args.out / f"{args.year}_{round_number:02d}.json"
        if (round_number in stored or _measured(path)) and not args.rebuild:
            logger.info("Round %s is measured already", round_number)
            continue
        try:
            race = build_race(args.year, round_number)
            content = _encode(race)
            if args.store:
                _store(race)
            replace_file(path, content)
            logger.info("Round %s is measured. Peak memory: %s", round_number, peak_memory())
            if missing := _missing(race):
                logger.warning("Round %s, qualifying laps without data: %s", round_number, missing)
        except openf1.OpenF1LiveSession:
            logger.info("Round %s waits: OpenF1 is closed during a live session", round_number)
        except Exception as exc:  # noqa: BLE001 - one bad race must not stop the others
            logger.error("Round %s failed: %s", round_number, exc)
            failed.append(round_number)
    if args.next:
        try:
            races = races_to_next(args.year, now)
        except Exception as exc:  # noqa: BLE001 - the measured races above still count
            logger.error("No next race: %s", exc)
            return 1
        for race in races:
            path = args.out / f"{args.year}_{race['round']:02d}.json"
            if race["round"] not in stored and not _measured(path):
                replace_file(path, _encode(race))
    return 1 if failed else 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    sys.exit(main())
