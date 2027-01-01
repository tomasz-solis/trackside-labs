"""Predict a whole season before it starts, or check how such predictions did on past seasons.

    python scripts/predict_season.py 2027           # title chances and points
    python scripts/predict_season.py --check        # every season since 2016, made blind

Results come from the public results service once and are kept in ``data/raw/season_results``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analysis.season_forecast import (  # noqa: E402
    TEAM_NOW,
    Entry,
    SeasonForecast,
    Settings,
    measure,
    points_of,
    rate,
    simulate,
)
from src.pipeline.site_data import _TEAMS  # noqa: E402

STORE = ROOT / "data" / "raw" / "season_results"
SERVICE = "https://api.jolpi.ca/ergast/f1"
FIRST_SEASON = 2010
FIRST_CHECKED = 2016
KINDS = {
    "results": ("race", "Results"),
    "qualifying": ("qualifying", "QualifyingResults"),
    "sprint": ("sprint", "SprintResults"),
}
TEAM_IDS = {
    "Red Bull Racing": "red_bull",
    "McLaren": "mclaren",
    "Ferrari": "ferrari",
    "Mercedes": "mercedes",
    "Aston Martin": "aston_martin",
    "Alpine": "alpine",
    "Haas F1 Team": "haas",
    "RB": "rb",
    "Williams": "williams",
    "Audi": "audi",
    "Cadillac F1": "cadillac",
}


def _get(url: str) -> dict:
    """Read one page, waiting as long as the service asks when it is busy."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-client"})
    for _ in range(100):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.load(response)["MRData"]
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(float(error.headers.get("Retry-After") or 10) + 1)
    raise RuntimeError(f"The results service stayed busy: {url}")


def _download(year: int) -> dict[str, list]:
    """Fetch the official order of every session of a season."""
    season: dict[str, list] = {}
    for kind, (_, key) in KINDS.items():
        rows: list = []
        offset, total = 0, 1
        while offset < total:
            page = _get(f"{SERVICE}/{year}/{kind}.json?limit=100&offset={offset}")
            total = int(page["total"])
            for race in page["RaceTable"]["Races"]:
                for row in race.get(key, []):
                    driver = row["Driver"]
                    rows.append(
                        [
                            int(race["round"]),
                            driver.get("code") or driver["driverId"],
                            driver["driverId"],
                            row["Constructor"]["constructorId"],
                            int(row["position"]),
                            row.get("status"),
                            row.get("positionText"),
                        ]
                    )
            offset += 100
            time.sleep(0.5)
        season[kind] = rows
    return season


def load(last: int) -> tuple[list[Entry], dict[str, str]]:
    """Return every session since 2010 and the driver id behind each current driver code."""
    STORE.mkdir(parents=True, exist_ok=True)
    entries, codes = [], {}
    for year in range(FIRST_SEASON, last + 1):
        path = STORE / f"{year}.json"
        if not path.exists():
            path.write_text(json.dumps(_download(year)), encoding="utf-8")
        for kind, rows in json.loads(path.read_text(encoding="utf-8")).items():
            for number, code, driver, team, place, _, text in rows:
                finished = kind == "qualifying" or str(text).isdigit()
                entries.append(Entry(year, number, KINDS[kind][0], driver, team, place, finished))
                codes[code] = driver
    return entries, codes


def predict(
    history: Sequence[Entry],
    year: int,
    lineup: dict[str, list[str]],
    sprints: Sequence[bool],
    settings: Settings,
    runs: int = 20000,
) -> SeasonForecast:
    """Forecast ``year`` from the seasons before it only."""
    before = [entry for entry in history if entry.year < year]
    sizes = measure(before, year - 1, settings)
    return simulate(rate(before, year - 1, settings), sizes, lineup, sprints, year=year, runs=runs)


def _start_of(history: Sequence[Entry], year: int) -> tuple[dict[str, list[str]], list[bool]]:
    """Return the line-up of a season's first race and which of its races had a sprint."""
    season = [entry for entry in history if entry.year == year]
    lineup: dict[str, list[str]] = {}
    for entry in season:
        if entry.round == 1 and entry.session == "race":
            lineup.setdefault(TEAM_NOW.get(entry.team, entry.team), []).append(entry.driver)
    held = {(entry.round, entry.session) for entry in season}
    rounds = sorted({number for number, kind in held if kind == "race"})
    return lineup, [(number, "sprint") in held for number in rounds]


def check(history: Sequence[Entry], settings: Settings, runs: int = 4000) -> dict[str, float]:
    """Forecast every past season blind and return how the chances and points held up."""
    rows = []
    lines = []
    for year in range(FIRST_CHECKED, max(e.year for e in history) + 1):
        lineup, sprints = _start_of(history, year)
        forecast = predict(history, year, lineup, sprints, settings, runs)
        actual = points_of([e for e in history if e.year == year])
        before = points_of([e for e in history if e.year == year - 1])
        line = f"{year}"
        for names, points, titles, real, old, label in (
            (
                forecast.drivers,
                forecast.driver_points,
                forecast.driver_title,
                actual[0],
                before[0],
                "driver",
            ),
            (
                forecast.teams,
                forecast.team_points,
                forecast.team_title,
                actual[1],
                before[1],
                "team",
            ),
        ):
            champion = max(real, key=lambda name: real[name])
            favourite = max(titles, key=lambda name: titles[name])
            low, high = np.percentile(points, [10, 90], axis=0)
            truth = np.array([real.get(name, 0) for name in names])
            last = np.array([old.get(name, 0) for name in names])
            chances = np.array([titles[name] for name in names])
            won = np.array([name == champion for name in names])
            rows.append(
                {
                    f"{label} log": -np.log(max(titles.get(champion, 0.0), 1 / runs)),
                    f"{label} brier": float(np.sum((chances - won) ** 2)),
                    f"{label} favourite chance": titles[favourite],
                    f"{label} favourite won": float(favourite == champion),
                    f"{label} last champion won": float(
                        max(old, key=lambda name: old[name]) == champion
                    ),
                    f"{label} in 80% range": float(np.mean((truth >= low) & (truth <= high))),
                    f"{label} points off": float(np.mean(np.abs(points.mean(axis=0) - truth))),
                    f"{label} points off, last season": float(np.mean(np.abs(last - truth))),
                }
            )
            line += (
                f" | {label}: {favourite} {titles[favourite]:.0%}, "
                f"won {champion} {titles.get(champion, 0.0):.0%}"
            )
        lines.append(line)
    print("\n".join(lines))
    keys = [key for row in rows[:2] for key in row]
    return {key: float(np.mean([row[key] for row in rows if key in row])) for key in keys}


def report(forecast: SeasonForecast, names: dict[str, str]) -> str:
    """Return the forecast as two tables, the highest expected points first."""
    text = []
    for title, who, points, chance in (
        ("Drivers", forecast.drivers, forecast.driver_points, forecast.driver_title),
        ("Teams", forecast.teams, forecast.team_points, forecast.team_title),
    ):
        low, high = np.percentile(points, [10, 90], axis=0)
        mean = points.mean(axis=0)
        text.append(f"{title:<14}{'title':>7}{'points':>8}{'80% range':>13}")
        for i in np.argsort(-mean):
            text.append(
                f"{names.get(who[i], who[i]):<14}{chance[who[i]]:>7.1%}{mean[i]:>8.0f}"
                f"{f'{low[i]:.0f} to {high[i]:.0f}':>13}"
            )
        text.append("")
    return "\n".join(text)


def save(
    forecast: SeasonForecast, names: dict[str, str], year: int, made: str, folder: Path
) -> None:
    """Write what the site draws to a file named by its date. A saved forecast is never replaced."""

    def rows(who: Sequence[str], points: np.ndarray, chance: dict[str, float]) -> list[dict]:
        low, high = np.percentile(points, [10, 90], axis=0)
        mean = points.mean(axis=0)
        return [
            {
                "name": names[who[i]],
                "title": round(chance[who[i]], 3),
                "points": round(float(mean[i])),
                "low": round(float(low[i])),
                "high": round(float(high[i])),
            }
            for i in np.argsort(-mean)
        ]

    page = {
        "year": year,
        "made": made,
        "seasons": len(forecast.driver_points),
        "drivers": rows(forecast.drivers, forecast.driver_points, forecast.driver_title),
        "teams": rows(forecast.teams, forecast.team_points, forecast.team_title),
    }
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{made}.json").open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(page, indent=1, sort_keys=True) + "\n")


def main() -> None:
    """Run the forecast or the check."""
    parser = argparse.ArgumentParser(description="Predict a whole season before it starts.")
    parser.add_argument("year", type=int, nargs="?", default=datetime.now().year + 1)
    parser.add_argument("--check", action="store_true", help="score blind forecasts since 2016")
    parser.add_argument("--runs", type=int, default=20000)
    parser.add_argument(
        "--out", type=Path, help="also save the forecast, dated today, in this folder"
    )
    args = parser.parse_args()
    history, codes = load(args.year - 1)
    if args.check:
        for key, value in check(history, Settings(), args.runs).items():
            print(f"{key:<34}{value:7.3f}")
        return
    lineups = json.loads((ROOT / "data" / "current_lineups.json").read_text(encoding="utf-8"))
    calendar = json.loads(
        (ROOT / "data" / "calendars" / f"{args.year}.json").read_text(encoding="utf-8")
    )
    lineup = {
        TEAM_IDS[team]: [codes.get(code, code) for code in drivers]
        for team, drivers in lineups["current_lineups"].items()
    }
    names = {codes.get(c, c): c for pair in lineups["current_lineups"].values() for c in pair}
    names |= {team_id: _TEAMS.get(team, team) for team, team_id in TEAM_IDS.items()}
    sprints = [bool(race["sprint"]) for race in calendar["races"]]
    before = [entry for entry in history if entry.year < args.year]
    print(measure(before, args.year - 1, Settings()), Counter(sprints), "\n")
    forecast = predict(history, args.year, lineup, sprints, Settings(), args.runs)
    print(report(forecast, names))
    if args.out:
        save(forecast, names, args.year, datetime.now().date().isoformat(), args.out)


if __name__ == "__main__":
    main()
