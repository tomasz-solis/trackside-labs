"""Turn measured races and saved forecasts into the files the public site reads (plan row 31).

``build_site`` is pure: the same races and forecasts give the same bytes. ``write_site``
names every file by its content and replaces ``manifest.json`` last, so a run that dies
leaves the previous site whole and a run with nothing new changes nothing.

Every published field is named in a model below and unknown fields are refused. A value
that may not be shown (confidence, retirement risk, skill scores) has no field to land in.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import statistics
import unicodedata
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from pydantic import BaseModel, ConfigDict

from src.utils.accuracy_targets import (
    CHECKPOINT_ORDER,
    TARGET_GRAND_PRIX_RACE,
    TARGET_SESSION_BY_KEY,
    target_checkpoint_sequence,
    target_deadline_session,
)
from src.utils.forecast_timing import is_reconstruction

SCHEMA_VERSION = 1
# After five races the season gap is off by 0.27 s a lap on average, after one by 0.45 s (2026).
SEASON_ORDER_FROM_RACE = 5
# Fewer races than this cannot give a 95% range for their median.
_MIDDLE_FROM_RACE = 6
_ON_TIME = timedelta(hours=4)
_BOOTSTRAP_DRAWS = 4000

_PLACES = {
    "Australian": "Australia",
    "Chinese": "China",
    "Japanese": "Japan",
    "Canadian": "Canada",
    "Austrian": "Austria",
    "British": "Britain",
    "Belgian": "Belgium",
    "Hungarian": "Hungary",
    "Dutch": "Netherlands",
    "Italian": "Italy",
    "Spanish": "Spain",
}
_TEAMS = {
    "Red Bull Racing": "Red Bull",
    "RB": "Racing Bulls",
    "Haas F1 Team": "Haas",
    "Cadillac F1": "Cadillac",
}

Session = Literal["SQ", "SPRINT", "Q", "R"]
Checkpoint = Literal["PRE", "FP1", "FP2", "FP3", "SQ", "SPRINT", "Q"]
Part = Literal["opening", "stops", "racing"]
Range = Literal["half_of_past_results", "ninety_percent_of_simulations"]
State = Literal["final", "fresh", "waiting", "stale", "withheld"]


class _Published(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class TyreSet(_Published):
    """One set of tyres, first and last lap included."""

    compound: Literal["SOFT", "MEDIUM", "HARD", "INTERMEDIATE", "WET"] | None
    from_lap: int
    to_lap: int


class Split(_Published):
    """Seconds lost to the winner; negative is time gained. ``added`` is from the stewards."""

    opening: float
    stops: float
    racing: float
    added: float


class Car(_Published):
    """One car's race. ``split`` is missing when the parts cannot be trusted; ``why_not`` says why."""

    driver: str
    name: str
    team: str
    position: int
    grid: int | None
    after_lap_1: int | None
    finish: Literal["finished", "lapped", "retired", "not_started", "disqualified"]
    laps_completed: int
    gap: float | None
    split: Split | None
    biggest_loss: Part | None
    why_not: str | None
    line: str
    gaps: list[float | None] | None
    neutral_laps: list[int]
    pit_laps: list[int]
    tyres: list[TyreSet]


class ResultRow(_Published):
    """One place in an official session result."""

    position: int
    driver: str
    team: str


class ForecastRow(_Published):
    """One driver as forecast. Odds are whole percent, as saved."""

    position: int
    driver: str
    team: str
    low: int | None
    high: int | None
    win: float | None
    podium: float | None


class Forecast(_Published):
    """One saved forecast, with its average miss in places once the result is in."""

    session: Session
    after: Checkpoint
    saved_at: str
    model_version: str | None
    weather: str
    range: Range | None
    rows: list[ForecastRow]
    places_missed: float | None


class TeammateGap(_Published):
    """One pair in one race: the first driver's gap to the second, seconds a lap, minus is faster."""

    team: str
    first: str
    second: str
    race: float | None
    race_laps: int
    qualifying: float | None


class RacePage(_Published):
    """Everything one race page shows."""

    schema_version: int
    year: int
    round: int
    race: str
    place: str
    slug: str
    state: State
    state_reason: str
    sessions: dict[str, str]
    laps: int | None
    red_flag: bool
    neutral_laps: list[int]
    winner: str | None
    cars: list[Car]
    results: dict[Session, list[ResultRow]]
    team_pace: dict[str, float]
    qualifying_pace: dict[str, float]
    top_speed: dict[str, float]
    teammates: list[TeammateGap]
    forecasts: list[Forecast]
    no_forecast_reason: str | None


class SeasonRace(_Published):
    """One line in the list of races."""

    round: int
    place: str
    slug: str
    date: str
    winner: str | None
    second: str | None
    margin: float | None
    biggest_loss: Part | None
    favourite: str | None
    favourite_won: bool | None


class Middle(_Published):
    """The median over races, with the range that holds it at least 95% of the time."""

    median: float
    low: float
    high: float
    races: int


class Pair(_Published):
    """Two teammates over a season: the first driver's gap to the second, by round."""

    first: str
    second: str
    rounds: list[int]
    race: dict[str, float]
    qualifying: dict[str, float]
    race_middle: Middle | None
    qualifying_middle: Middle | None


class TeamPace(_Published):
    """A team's gap to the fastest car, seconds a lap, by round; the season part from race 5.

    Top speed is km/h above the middle car. The pair with the most races together comes first.
    """

    team: str
    by_round: dict[str, float]
    qualifying: dict[str, float]
    top_speed: dict[str, float]
    median: float | None
    low: float | None
    high: float | None
    qualifying_middle: Middle | None
    top_speed_middle: Middle | None
    pairs: list[Pair]


class SeasonPage(_Published):
    """Everything the home page and the season review show."""

    schema_version: int
    year: int
    races: list[SeasonRace]
    names: dict[str, str]
    wins: dict[str, int]
    favourites_won: int
    favourites_named: int
    season_order_from_race: int
    team_pace: list[TeamPace]


def _place(race: str) -> str:
    short = race.removesuffix(" Grand Prix")
    return _PLACES.get(short, short)


def _slug(year: int, race: str) -> str:
    plain = unicodedata.normalize("NFKD", _place(race)).encode("ascii", "ignore").decode()
    return f"{year}-{plain.lower().replace(' ', '-')}"


def _team(name: str) -> str:
    return _TEAMS.get(name, name)


def _time(text: str) -> datetime:
    value = datetime.fromisoformat(text)
    return value if value.tzinfo else value.replace(tzinfo=UTC)


def _weekend(sessions: Mapping[str, str]) -> str:
    return "sprint" if "SPRINT" in sessions else "normal"


def _saved_in_time(metadata: Mapping[str, Any], target: str, sessions: Mapping[str, str]) -> bool:
    """Return whether a forecast was saved before the next session could inform it."""
    after = str(metadata["session_name"]).upper()
    deadline = target_deadline_session(target, _weekend(sessions), after)
    start = sessions.get(deadline or "")
    return start is not None and _time(str(metadata["predicted_at"])) < _time(start)


def _forecast_rows(rows: Sequence[Mapping[str, Any]]) -> tuple[list[ForecastRow], Range | None]:
    likely = all(row.get("likely_lo") is not None for row in rows)
    simulated = all(row.get("p5") is not None for row in rows)
    low, high = ("likely_lo", "likely_hi") if likely else ("p5", "p95")
    kind: Range | None = (
        "half_of_past_results" if likely else "ninety_percent_of_simulations" if simulated else None
    )
    published = [
        ForecastRow(
            position=int(row["position"]),
            driver=row["driver"],
            team=_team(row["team"]),
            low=int(row[low]) if kind else None,
            high=int(row[high]) if kind else None,
            win=row.get("win_probability"),
            podium=row.get("podium_probability"),
        )
        for row in sorted(rows, key=lambda row: int(row["position"]))
    ]
    return published, kind


def _places_missed(rows: Sequence[ForecastRow], result: Mapping[str, int]) -> float | None:
    misses = [abs(row.position - result[row.driver]) for row in rows if row.driver in result]
    return round(statistics.fmean(misses), 2) if misses else None


def _forecasts(
    race: Mapping[str, Any],
    predictions: Sequence[Mapping[str, Any]],
    official: Mapping[Session, Sequence[ResultRow]],
) -> list[Forecast]:
    """Return the race's forecasts that were made in time, oldest checkpoint first."""
    sessions = race["sessions"]
    newest: dict[tuple[str, str], tuple[datetime, Forecast]] = {}
    for prediction in predictions:
        metadata = prediction["metadata"]
        if (int(metadata["year"]), metadata["race_name"]) != (race["year"], race["race"]):
            continue
        if is_reconstruction(dict(prediction)):
            continue
        after = str(metadata["session_name"]).upper()
        for target, forecast in (prediction.get("targets") or {}).items():
            if (
                after not in target_checkpoint_sequence(target, _weekend(sessions))
                or forecast.get("result_mode") != "PREDICTED"
                or forecast.get("eligible_at_save") is False
                or not forecast.get("predicted_order")
                or not _saved_in_time(metadata, target, sessions)
            ):
                continue
            session = cast(Session, TARGET_SESSION_BY_KEY[target])
            rows, kind = _forecast_rows(forecast["predicted_order"])
            saved = _time(str(metadata["predicted_at"]))
            result = {row.driver: row.position for row in official.get(session, [])}
            published = Forecast(
                session=session,
                after=cast(Checkpoint, after),
                saved_at=saved.astimezone(UTC).isoformat(timespec="seconds"),
                model_version=metadata.get("model_version"),
                weather=metadata.get("weather") or "dry",
                range=kind,
                rows=rows,
                places_missed=_places_missed(rows, result),
            )
            key = (session, after)
            if key not in newest or saved > newest[key][0]:
                newest[key] = (saved, published)
    return [
        forecast
        for _, forecast in sorted(
            newest.values(),
            key=lambda item: (
                CHECKPOINT_ORDER[item[1].session],
                CHECKPOINT_ORDER[item[1].after],
            ),
        )
    ]


def _state(
    sessions: Mapping[str, str], forecasts: Sequence[Forecast], finished: bool, now: datetime
) -> tuple[State, str]:
    """Return how current a race page is, with one plain sentence."""
    if finished:
        return "final", "The race is over."
    begun = [code for code, start in sessions.items() if _time(start) <= now]
    last = max(begun, key=CHECKPOINT_ORDER.__getitem__, default="PRE")
    if last == "R":
        return "waiting", "The result is not in yet."
    race_forecasts = [forecast for forecast in forecasts if forecast.session == "R"]
    newest = max((CHECKPOINT_ORDER[item.after] for item in race_forecasts), default=None)
    usable = target_checkpoint_sequence(TARGET_GRAND_PRIX_RACE, _weekend(sessions))
    due = max(
        (CHECKPOINT_ORDER[code] for code in ["PRE", *begun] if code in usable),
        default=0,
    )
    if newest is not None and newest >= due:
        return "fresh", "This forecast uses every session so far."
    if last != "PRE" and now < _time(sessions[last]) + _ON_TIME:
        return "waiting", f"The forecast after {last} is on its way."
    if newest is None:
        return "withheld", "No forecast was saved in time."
    return "stale", f"The forecast after {last} is late. This one is older."


def _car(car: Mapping[str, Any]) -> Car:
    split = car["status"] == "split"
    loss = car.get("headline")
    return Car(
        **{
            key: car[key]
            for key in (
                "driver",
                "name",
                "position",
                "after_lap_1",
                "finish",
                "laps_completed",
                "line",
                "gaps",
                "neutral_laps",
                "pit_laps",
                "tyres",
            )
        },
        team=_team(car["team"]),
        # The feeds write a pit lane start as grid place 0.
        grid=car["grid"] or None,
        gap=0.0 if car["status"] == "winner" else car.get("gap"),
        split=Split(
            opening=car["opening"],
            stops=car["stops_s"],
            racing=car["racing"],
            added=car["added"],
        )
        if split
        else None,
        biggest_loss="stops" if loss == "stops_s" else loss,
        why_not=car.get("reason"),
    )


def build_race_page(
    race: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]], now: datetime
) -> RacePage:
    """Return one race's page from its measurements and every saved forecast.

    Args:
        race: One file written by ``scripts/build_race_accounts.py``. Before the race,
            only ``year``, ``round``, ``race`` and ``sessions`` are needed.
        predictions: Saved forecasts of any race.
        now: Decides only how current a forecast is before the result.
    """
    cars = race.get("cars") or []
    places = {**race.get("results", {}), **({"R": cars} if cars else {})}
    official = {
        cast(Session, code): [
            ResultRow(position=row["position"], driver=row["driver"], team=_team(row["team"]))
            for row in rows
        ]
        for code, rows in places.items()
    }
    forecasts = _forecasts(race, predictions, official)
    state, reason = _state(race["sessions"], forecasts, bool(cars), now)
    return RacePage(
        schema_version=SCHEMA_VERSION,
        year=race["year"],
        round=race["round"],
        race=race["race"],
        place=_place(race["race"]),
        slug=_slug(race["year"], race["race"]),
        state=state,
        state_reason=reason,
        sessions=race["sessions"],
        laps=race.get("laps"),
        red_flag=race.get("red_flag", False),
        neutral_laps=race.get("neutral_laps", []),
        winner=race.get("winner"),
        cars=[_car(car) for car in cars],
        results=official,
        team_pace={_team(team): round(gap, 3) for team, gap in race.get("team_pace", {}).items()},
        qualifying_pace={_team(team): gap for team, gap in race.get("qualifying_pace", {}).items()},
        top_speed={_team(team): speed for team, speed in race.get("top_speed", {}).items()},
        teammates=[
            TeammateGap(**{**pair, "team": _team(pair["team"])})
            for pair in race.get("teammates", [])
        ],
        forecasts=forecasts,
        no_forecast_reason=None if forecasts else "No forecast was saved before this race.",
    )


def _middle(values: Mapping[str, float]) -> Middle | None:
    """Return the median and its exact 95% range, from the order of the values alone.

    No random draws, so a close pair cannot change sides between two runs on the same races.
    """
    ordered = sorted(values.values())
    races = len(ordered)
    if races < _MIDDLE_FROM_RACE:
        return None
    outside, below = 0, 0.0
    while (below := below + math.comb(races, outside) / 2**races) <= 0.025:
        outside += 1
    return Middle(
        median=round(statistics.median(ordered), 3),
        low=ordered[outside - 1],
        high=ordered[races - outside],
        races=races,
    )


def _pairs(pages: Sequence[RacePage], team: str) -> list[Pair]:
    """Return a team's driver pairs, the one with the most races together first."""
    together: dict[tuple[str, str], list[tuple[int, TeammateGap]]] = {}
    for page in pages:
        for gap in page.teammates:
            if gap.team == team:
                together.setdefault((gap.first, gap.second), []).append((page.round, gap))
    pairs = []
    for (first, second), gaps in together.items():
        race = {str(number): gap.race for number, gap in gaps if gap.race is not None}
        qualifying = {
            str(number): gap.qualifying for number, gap in gaps if gap.qualifying is not None
        }
        pairs.append(
            Pair(
                first=first,
                second=second,
                rounds=[number for number, _ in gaps],
                race=race,
                qualifying=qualifying,
                race_middle=_middle(race),
                qualifying_middle=_middle(qualifying),
            )
        )
    return sorted(pairs, key=lambda pair: (-len(pair.rounds), pair.rounds))


def _by_round(pages: Sequence[RacePage], measure: str, team: str) -> dict[str, float]:
    return {
        str(page.round): getattr(page, measure)[team]
        for page in pages
        if team in getattr(page, measure)
    }


def _team_pace(pages: Sequence[RacePage]) -> list[TeamPace]:
    by_team: dict[str, dict[str, float]] = {}
    for page in pages:
        for team, gap in page.team_pace.items():
            by_team.setdefault(team, {})[str(page.round)] = gap
    draws = np.random.default_rng(0)
    season = sum(bool(page.team_pace) for page in pages) >= SEASON_ORDER_FROM_RACE
    teams = []
    for team, by_round in sorted(by_team.items()):
        gaps = list(by_round.values())
        median = low = high = None
        if season and len(gaps) >= SEASON_ORDER_FROM_RACE:
            sampled = np.median(draws.choice(gaps, (_BOOTSTRAP_DRAWS, len(gaps))), axis=1)
            median = round(statistics.median(gaps), 3)
            low, high = (round(float(value), 3) for value in np.percentile(sampled, [2.5, 97.5]))
        qualifying = _by_round(pages, "qualifying_pace", team)
        speed = _by_round(pages, "top_speed", team)
        teams.append(
            TeamPace(
                team=team,
                by_round=by_round,
                qualifying=qualifying,
                top_speed=speed,
                median=median,
                low=low,
                high=high,
                qualifying_middle=_middle(qualifying),
                top_speed_middle=_middle(speed),
                pairs=_pairs(pages, team),
            )
        )
    return sorted(teams, key=lambda team: (team.median is None, team.median or 0.0, team.team))


def _season_race(page: RacePage) -> SeasonRace:
    by_position = {car.position: car for car in page.cars}
    second = by_position.get(2)
    favourite = next(
        (
            forecast.rows[0].driver
            for forecast in page.forecasts
            if (forecast.session, forecast.after) == ("R", "Q")
        ),
        None,
    )
    return SeasonRace(
        round=page.round,
        place=page.place,
        slug=page.slug,
        date=page.sessions["R"][:10],
        winner=page.winner,
        second=second.driver if second else None,
        margin=second.gap if second else None,
        biggest_loss=second.biggest_loss if second else None,
        favourite=favourite,
        favourite_won=favourite == page.winner if favourite and page.winner else None,
    )


def build_season_page(pages: Sequence[RacePage]) -> SeasonPage:
    """Return the season page from every race page."""
    races = [_season_race(page) for page in pages]
    wins: dict[str, int] = {}
    for race in races:
        if race.winner:
            wins[race.winner] = wins.get(race.winner, 0) + 1
    return SeasonPage(
        schema_version=SCHEMA_VERSION,
        year=pages[0].year,
        races=races,
        names={car.driver: car.name for page in pages for car in page.cars},
        wins=wins,
        favourites_won=sum(race.favourite_won is True for race in races),
        favourites_named=sum(race.favourite_won is not None for race in races),
        season_order_from_race=SEASON_ORDER_FROM_RACE,
        team_pace=_team_pace(pages),
    )


def build_site(
    races: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    now: datetime,
) -> dict[str, BaseModel]:
    """Return every page of one season, by its path on the site."""
    if len({race["year"] for race in races}) != 1:
        raise ValueError("build one season at a time, with at least one race")
    pages = [
        build_race_page(race, predictions, now)
        for race in sorted(races, key=lambda race: race["round"])
    ]
    site: dict[str, BaseModel] = {f"races/{page.slug}": page for page in pages}
    site[f"seasons/{pages[0].year}"] = build_season_page(pages)
    return site


def _encode(value: Any) -> bytes:
    text = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return (text + "\n").encode("utf-8")


def _replace(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    os.replace(partial, path)


def write_site(site: Mapping[str, BaseModel], out: Path) -> bool:
    """Write the pages and then the manifest. Return whether anything changed."""
    files = {}
    for name, page in site.items():
        content = _encode(page.model_dump(mode="json"))
        digest = hashlib.sha256(content).hexdigest()
        path = f"{name}.{digest[:16]}.json"
        if not (out / path).exists():
            _replace(out / path, content)
        files[name] = {"path": path, "sha256": digest}
    manifest = _encode({"schema_version": SCHEMA_VERSION, "files": files})
    target = out / "manifest.json"
    if target.exists() and target.read_bytes() == manifest:
        return False
    _replace(target, manifest)
    return True


def json_schema() -> dict[str, Any]:
    """Return the JSON Schema of both page kinds, for the site's own checks."""
    return {"race": RacePage.model_json_schema(), "season": SeasonPage.model_json_schema()}
