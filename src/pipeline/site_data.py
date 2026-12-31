"""Turn measured races and saved forecasts into the files the public site reads (plan row 31).

``build_site`` is pure: the same races and forecasts give the same bytes. ``pack_site`` names
every file by its content and ``write_site`` replaces ``manifest.json`` last, so a run that dies
leaves the previous site whole and a run with nothing new changes nothing. ``losses`` says
what a new site would take away from the one before it.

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
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, cast, get_args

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
MANIFEST = "manifest.json"
# After five races the season gap is off by 0.27 s a lap on average, after one by 0.45 s (2026).
SEASON_ORDER_FROM_RACE = 5
# Fewer races than this cannot give a 95% range for their median.
_MIDDLE_FROM_RACE = 6
_ON_TIME = timedelta(hours=4)
_BOOTSTRAP_DRAWS = 4000
_RACE_POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
_SPRINT_POINTS = (8, 7, 6, 5, 4, 3, 2, 1)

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
Corner = Literal["slow", "medium", "fast"]
QualifyingPart = Literal["Q1", "Q2", "Q3"]
Checkpoint = Literal["PRE", "FP1", "FP2", "FP3", "SQ", "SPRINT", "Q"]
Part = Literal["opening", "stops", "racing"]
Range = Literal["half_of_past_results", "ninety_percent_of_simulations"]
State = Literal["final", "fresh", "waiting", "stale", "withheld"]

# A sprint session tells as much about the next one as its full-length twin, so a guess may use both.
_SAME_KIND: dict[Session, tuple[Session, Session]] = {"Q": ("SQ", "Q"), "R": ("SPRINT", "R")}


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


class QualifyingEvents(_Published):
    """What disturbed qualifying. ``no_time`` set no time in the last part they took part in."""

    red_flag: bool
    wet_cars: int
    no_time: list[str]


class Track(_Published):
    """What a qualifying lap of the track is made of, whichever car drives it.

    Corners and straights are percent of the lap time and add up to 100. Braking and full throttle
    are percent of the same lap. Top speed is km/h.
    """

    slow: float
    medium: float
    fast: float
    straights: float
    braking: float
    full_throttle: float
    top_speed: int
    corners: dict[Corner, int]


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
    practice_order: list[str]
    qualifying_events: QualifyingEvents | None
    team_pace: dict[str, float]
    qualifying_pace: dict[str, float]
    top_speed: dict[str, float]
    corners: dict[Corner, dict[str, float]]
    track: Track | None
    teammates: list[TeammateGap]
    forecasts: list[Forecast]
    no_forecast_reason: str | None


class SeasonRace(_Published):
    """One line in the list of races."""

    round: int
    place: str
    slug: str
    date: str
    sprint: bool
    winner: str | None
    second: str | None
    margin: float | None
    no_margin_reason: str | None
    biggest_loss: Part | None
    fastest_in_qualifying: str | None
    favourite: str | None
    favourite_won: bool | None
    no_forecast_reason: str | None
    track: Track | None
    wet_qualifying: bool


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


class CornerSpeed(_Published):
    """How much slower a team was than the fastest in one kind of corner, percent, by round."""

    by_round: dict[str, float]
    middle: Middle | None


class Corners(_Published):
    """Corners by the field's speed at the apex: under 140, 140 to 210 and over 210 km/h."""

    slow: CornerSpeed
    medium: CornerSpeed
    fast: CornerSpeed


class TeamPace(_Published):
    """A team's gap to the fastest car, seconds a lap, by round; the season part from race 5.

    Top speed is km/h slower than the fastest team. The pair with the most races together comes first.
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
    corners: Corners
    pairs: list[Pair]


class Miss(_Published):
    """One driver our forecast got wrong. ``practice`` is their place in the session before qualifying."""

    driver: str
    predicted: int
    position: int
    practice: int | None


class Out(Miss):
    """A car without a finish, and how it ended: these are three different things to a reader."""

    finish: Literal["retired", "not_started", "disqualified"]


class ScoredForecast(_Published):
    """Our last forecast of a session, and what happened in it.

    ``misses`` holds the three biggest among cars that finished. ``out`` holds the cars that did
    not, in the order we predicted, and ``out_percent`` their share of all places missed. Both are
    empty for qualifying, as ``neutral_laps`` is; ``no_time`` is empty for the race.
    """

    after: Checkpoint
    model_version: str | None
    misses: list[Miss]
    out: list[Out]
    out_percent: int | None
    neutral_laps: int | None
    red_flag: bool
    wet_cars: int
    no_time: list[str]


class Accuracy(_Published):
    """Our last forecast before a session beside guesses anyone could make as it started.

    Everything is places off, the mean over drivers, by round. ``qualifying_order`` is empty
    for qualifying itself and ``last_practice`` for the race; on a sprint weekend that is sprint
    qualifying. ``by_checkpoint`` has every forecast we could score, whenever in the weekend it
    was made.
    """

    ours: dict[str, float]
    qualifying_order: dict[str, float]
    last_practice: dict[str, float]
    last_five: dict[str, float]
    last_one: dict[str, float]
    by_checkpoint: dict[Checkpoint, dict[str, float]]
    forecasts: dict[str, ScoredForecast]


class Standing(_Published):
    """A driver or a team in the championship: wins, and the points after each round."""

    name: str
    wins: int
    points: dict[str, int]


class SeasonPage(_Published):
    """Everything the home page and the season review show.

    ``races`` have a result. ``upcoming`` have none yet, so nothing is counted over them.
    """

    schema_version: int
    year: int
    races: list[SeasonRace]
    upcoming: list[SeasonRace]
    names: dict[str, str]
    wins: dict[str, int]
    driver_points: list[Standing]
    team_points: list[Standing]
    favourites_won: int
    favourites_named: int
    season_order_from_race: int
    team_pace: list[TeamPace]
    race_accuracy: Accuracy
    qualifying_accuracy: Accuracy


class Seat(_Published):
    """The races a driver drove for one team."""

    driver: str
    team: str
    rounds: list[int]


class LapSplit(_Published):
    """A driver's best lap in one part of qualifying, seconds behind the best of that part.

    ``gap`` is official. The others are where it went, by the same zero for every driver, so
    between two drivers they add up to the difference of their gaps. Empty without a clear trace.
    ``braking`` and ``full_throttle`` are percent of that lap.
    """

    gap: float
    slow: float | None = None
    medium: float | None = None
    fast: float | None = None
    straights: float | None = None
    braking: float | None = None
    full_throttle: float | None = None


class DriversPage(_Published):
    """What it takes to compare any two drivers of a season.

    ``qualifying`` is by round, part and driver. ``race`` is seconds a lap between two drivers on
    laps driven alike, by pair and round: minus means the first one was faster.
    """

    schema_version: int
    year: int
    seats: list[Seat]
    qualifying: dict[str, dict[QualifyingPart, dict[str, LapSplit]]]
    race: dict[str, dict[str, float]]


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


def _places(rows: Sequence[ForecastRow | ResultRow]) -> dict[str, int]:
    return {row.driver: row.position for row in rows}


def _places_missed(guess: Mapping[str, int], result: Mapping[str, int]) -> float | None:
    misses = [abs(place - result[driver]) for driver, place in guess.items() if driver in result]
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
            result = _places(official.get(session, []))
            published = Forecast(
                session=session,
                after=cast(Checkpoint, after),
                saved_at=saved.astimezone(UTC).isoformat(timespec="seconds"),
                model_version=metadata.get("model_version"),
                weather=metadata.get("weather") or "dry",
                range=kind,
                rows=rows,
                places_missed=_places_missed(_places(rows), result),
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


_NOTHING_YET = "No prediction has been saved yet."


def _no_forecast(race: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]]) -> str:
    """Return why a race has no forecast to show."""
    if not race.get("cars"):
        return _NOTHING_YET
    rebuilt = any(
        prediction["metadata"]["race_name"] == race["race"]
        and int(prediction["metadata"]["year"]) == race["year"]
        and is_reconstruction(dict(prediction))
        for prediction in predictions
    )
    if rebuilt:
        return "Only a prediction rebuilt after the race is left. It had hindsight, so it does not count."
    return "No prediction was saved before this race."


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
        if last == "PRE":
            return "fresh", "This prediction was made before the race weekend."
        return "fresh", "This prediction uses every session so far."
    if last != "PRE" and now < _time(sessions[last]) + _ON_TIME:
        return "waiting", f"The prediction after {last} is on its way."
    if newest is None:
        return "withheld", _NOTHING_YET
    return "stale", f"The prediction after {last} is late. This one is older."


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


def _to_fastest(speeds: Mapping[str, float]) -> dict[str, float]:
    """Return how much slower each team was than the fastest one."""
    best = max(speeds.values(), default=0.0)
    return {_team(team): round(best - speed, 2) for team, speed in speeds.items()}


def build_race_page(
    race: Mapping[str, Any], predictions: Sequence[Mapping[str, Any]], now: datetime
) -> RacePage:
    """Return one race's page from its measurements and every saved forecast.

    Args:
        race: One file written by ``scripts/build_race_accounts.py``, with the race's car
            ``traits`` when they are measured. Before the race, only ``year``, ``round``,
            ``race`` and ``sessions`` are needed.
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
        practice_order=race.get("practice_order", []),
        qualifying_events=race.get("qualifying_events"),
        team_pace={_team(team): round(gap, 3) for team, gap in race.get("team_pace", {}).items()},
        qualifying_pace={_team(team): gap for team, gap in race.get("qualifying_pace", {}).items()},
        top_speed=_to_fastest(race.get("top_speed", {})),
        corners={
            kind: _to_fastest(
                {
                    team: value
                    for team, row in race.get("traits", {}).items()
                    # Not measured: missing, or NaN from the traits file.
                    if (value := row.get(f"{kind}_pct")) is not None and math.isfinite(value)
                }
            )
            for kind in get_args(Corner)
        },
        track=race.get("track"),
        teammates=[
            TeammateGap(**{**pair, "team": _team(pair["team"])})
            for pair in race.get("teammates", [])
        ],
        forecasts=forecasts,
        no_forecast_reason=None if forecasts else _no_forecast(race, predictions),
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


def _corners(pages: Sequence[RacePage], team: str) -> Corners:
    speeds = {}
    for kind in get_args(Corner):
        by_round = {
            str(page.round): page.corners[kind][team]
            for page in pages
            if team in page.corners[kind]
        }
        speeds[kind] = CornerSpeed(by_round=by_round, middle=_middle(by_round))
    return Corners(**speeds)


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
                corners=_corners(pages, team),
                pairs=_pairs(pages, team),
            )
        )
    return sorted(teams, key=lambda team: (team.median is None, team.median or 0.0, team.team))


def _standings(pages: Sequence[RacePage], who: Literal["driver", "team"]) -> list[Standing]:
    """Return the championship in its official order: points, then wins, second places and so on.

    ponytail: every race pays full points. One stopped before three quarters of its distance pays
    fewer, and the race files do not hold the planned distance. Compare with the official table then.
    """
    names = {
        getattr(row, who) for page in pages for row in (*page.cars, *page.results.get("SPRINT", []))
    }
    total = dict.fromkeys(names, 0)
    places: dict[str, Counter[int]] = {name: Counter() for name in names}
    points: dict[str, dict[str, int]] = {name: {} for name in names}
    for page in pages:
        sprint = page.results.get("SPRINT", [])
        for paid, rows in ((_SPRINT_POINTS, sprint), (_RACE_POINTS, page.cars)):
            for row in rows:
                if row.position <= len(paid):
                    total[getattr(row, who)] += paid[row.position - 1]
        for car in page.cars:
            places[getattr(car, who)][car.position] += 1
        for name in names:
            points[name][str(page.round)] = total[name]

    def rank(name: str) -> tuple[int, list[int], str]:
        return -total[name], [-places[name][place] for place in range(1, 23)], name

    return [
        Standing(name=name, wins=places[name][1], points=points[name])
        for name in sorted(names, key=rank)
    ]


def _season_race(page: RacePage) -> SeasonRace:
    by_position = {car.position: car for car in page.cars}
    second = by_position.get(2)
    named = [forecast.rows[0].driver for forecast in page.forecasts if forecast.session == "R"]
    favourite = named[-1] if named else None
    events = page.qualifying_events
    return SeasonRace(
        round=page.round,
        place=page.place,
        slug=page.slug,
        date=page.sessions["R"][:10],
        sprint="SPRINT" in page.sessions,
        winner=page.winner,
        second=second.driver if second else None,
        margin=second.gap if second else None,
        no_margin_reason=second.why_not if second and second.gap is None else None,
        biggest_loss=second.biggest_loss if second else None,
        fastest_in_qualifying=next(
            (row.driver for row in page.results.get("Q", []) if row.position == 1), None
        ),
        favourite=favourite,
        favourite_won=favourite == page.winner if favourite and page.winner else None,
        no_forecast_reason=page.no_forecast_reason,
        track=page.track,
        wet_qualifying=events is not None and 2 * events.wet_cars > len(page.results.get("Q", [])),
    )


def _guess(ours: Mapping[str, int], sessions: Sequence[Mapping[str, int]]) -> dict[str, int]:
    """Rank our drivers by their mean place in these sessions; new ones follow in our order."""
    known = {
        driver: [session[driver] for session in sessions if driver in session] for driver in ours
    }
    ranked = sorted(
        ours,
        key=lambda driver: (
            statistics.fmean(known[driver]) if known[driver] else math.inf,
            ours[driver],
        ),
    )
    return {driver: place for place, driver in enumerate(ranked, start=1)}


def _last_practice(page: RacePage) -> dict[str, int]:
    """Return the order of the last session before qualifying that shows a car's pace."""
    if "SQ" in page.results:
        return _places(page.results["SQ"])
    return {driver: place for place, driver in enumerate(page.practice_order, start=1)}


def _scored(forecast: Forecast, page: RacePage) -> ScoredForecast:
    race = forecast.session == "R"
    result = _places(page.results[forecast.session])
    practice = {} if race else _last_practice(page)
    rows = [
        Miss(
            driver=row.driver,
            predicted=row.position,
            position=result[row.driver],
            practice=practice.get(row.driver),
        )
        for row in forecast.rows
        if row.driver in result
    ]
    gone = {
        car.driver: car.finish
        for car in page.cars
        if race and car.finish not in ("finished", "lapped")
    }
    out = [
        Out.model_validate({**row.model_dump(), "finish": gone[row.driver]})
        for row in rows
        if row.driver in gone
    ]
    total = sum(abs(row.predicted - row.position) for row in rows)
    events = page.qualifying_events
    wet = sum(any(s.compound in ("INTERMEDIATE", "WET") for s in car.tyres) for car in page.cars)
    return ScoredForecast(
        after=forecast.after,
        model_version=forecast.model_version,
        misses=sorted(
            (row for row in rows if row.driver not in gone and row.predicted != row.position),
            key=lambda row: -abs(row.predicted - row.position),
        )[:3],
        out=out,
        out_percent=round(100 * sum(abs(row.predicted - row.position) for row in out) / total)
        if race and total
        else None,
        neutral_laps=len(page.neutral_laps) if race else None,
        red_flag=page.red_flag if race else bool(events and events.red_flag),
        wet_cars=wet if race else events.wet_cars if events else 0,
        no_time=[] if race or not events else events.no_time,
    )


def _accuracy(pages: Sequence[RacePage], session: Literal["Q", "R"]) -> Accuracy:
    """Score our last forecast before each session and the simple guesses on the same races.

    A guess uses every result known when the session starts. Ours may be older, when no
    later forecast was saved; ``forecasts`` says after which session it was made.
    """
    scored = Accuracy(
        ours={},
        qualifying_order={},
        last_practice={},
        last_five={},
        last_one={},
        by_checkpoint={},
        forecasts={},
    )
    known: list[dict[str, int]] = []
    sprint = _SAME_KIND[session][0]
    for page in pages:
        number = str(page.round)
        places = {code: _places(rows) for code, rows in page.results.items()}
        if sprint in places:
            known.append(places[sprint])
        last = None
        for forecast in page.forecasts:
            if forecast.session == session and forecast.places_missed is not None:
                scored.by_checkpoint.setdefault(forecast.after, {})[number] = forecast.places_missed
                last = forecast
        if last and last.places_missed is not None:
            ours = _places(last.rows)
            scored.ours[number] = last.places_missed
            scored.forecasts[number] = _scored(last, page)
            grid = [places["Q"]] if session == "R" and "Q" in places else []
            practice = [_last_practice(page)] if session == "Q" and _last_practice(page) else []
            for missed, sessions in (
                (scored.qualifying_order, grid),
                (scored.last_practice, practice),
                (scored.last_five, known[-5:]),
                (scored.last_one, known[-1:]),
            ):
                miss = _places_missed(_guess(ours, sessions), places[session])
                if sessions and miss is not None:
                    missed[number] = miss
        if session in places:
            known.append(places[session])
    return scored


def build_season_page(pages: Sequence[RacePage]) -> SeasonPage:
    """Return the season page from every race page."""
    year = pages[0].year
    upcoming = [_season_race(page) for page in pages if not page.cars]
    pages = [page for page in pages if page.cars]
    races = [_season_race(page) for page in pages]
    wins: dict[str, int] = {}
    for race in races:
        if race.winner:
            wins[race.winner] = wins.get(race.winner, 0) + 1
    return SeasonPage(
        schema_version=SCHEMA_VERSION,
        year=year,
        races=races,
        upcoming=upcoming,
        names={car.driver: car.name for page in pages for car in page.cars},
        wins=wins,
        driver_points=_standings(pages, "driver"),
        team_points=_standings(pages, "team"),
        favourites_won=sum(race.favourite_won is True for race in races),
        favourites_named=sum(race.favourite_won is not None for race in races),
        season_order_from_race=SEASON_ORDER_FROM_RACE,
        team_pace=_team_pace(pages),
        race_accuracy=_accuracy(pages, "R"),
        qualifying_accuracy=_accuracy(pages, "Q"),
    )


def build_drivers_page(races: Sequence[Mapping[str, Any]]) -> DriversPage:
    """Return the comparison data of every driver, from the race files."""
    seats: dict[tuple[str, str], list[int]] = {}
    gaps: dict[str, dict[str, float]] = {}
    for race in races:
        for car in race.get("cars") or []:
            seats.setdefault((car["driver"], _team(car["team"])), []).append(race["round"])
        for pair, gap in race.get("driver_gaps", {}).items():
            gaps.setdefault(pair, {})[str(race["round"])] = gap
    return DriversPage(
        schema_version=SCHEMA_VERSION,
        year=races[0]["year"],
        seats=[
            Seat(driver=driver, team=team, rounds=rounds)
            for (driver, team), rounds in sorted(seats.items())
        ],
        qualifying={
            str(race["round"]): race["qualifying_parts"]
            for race in races
            if race.get("qualifying_parts")
        },
        race=gaps,
    )


def build_site(
    races: Sequence[Mapping[str, Any]],
    predictions: Sequence[Mapping[str, Any]],
    now: datetime,
) -> dict[str, BaseModel]:
    """Return every page of one season, by its path on the site."""
    if len({race["year"] for race in races}) != 1:
        raise ValueError("build one season at a time, with at least one race")
    races = sorted(races, key=lambda race: race["round"])
    pages = [build_race_page(race, predictions, now) for race in races]
    site: dict[str, BaseModel] = {f"races/{page.slug}": page for page in pages}
    site[f"seasons/{pages[0].year}"] = build_season_page(pages)
    site[f"drivers/{pages[0].year}"] = build_drivers_page(races)
    return site


def _encode(value: Any) -> bytes:
    text = json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )
    return (text + "\n").encode("utf-8")


def replace_file(path: Path, content: bytes) -> None:
    """Write a file whole or not at all: whoever reads it never sees half of it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    partial.write_bytes(content)
    os.replace(partial, path)


def _held(name: str, page: Mapping[str, Any]) -> dict[str, int]:
    """Count what a page holds of races with a result. Those only ever gain data."""
    if name.startswith("drivers/"):
        return {
            f"{page['year']} round {number}, qualifying laps split": sum(
                lap["straights"] is not None for laps in parts.values() for lap in laps.values()
            )
            for number, parts in page["qualifying"].items()
        }
    if not name.startswith("races/") or not page["cars"]:
        return {}
    cars = page["cars"]
    held = {
        "cars": len(cars),
        "laps": sum(gap is not None for car in cars for gap in car["gaps"] or []),
        "cars with a split": sum(car["split"] is not None for car in cars),
        "session results": len(page["results"]),
        "predictions": len(page["forecasts"]),
        "teams with race pace": len(page["team_pace"]),
        "teams with corner speeds": sum(map(len, page["corners"].values())),
        "track shape": int(page.get("track") is not None),
    }
    return {f"{page['place']} {page['year']}, {what}": count for what, count in held.items()}


class Store(Protocol):
    """Where the site's files live: a folder here, or the bucket the public site is built from."""

    def read(self, path: str) -> bytes | None:
        """Return a file, or None when there is none. Raises when it cannot tell."""

    def write(self, path: str, content: bytes) -> None:
        """Add or replace a file, whole or not at all."""


class Folder:
    """The site's files in a folder on this computer."""

    def __init__(self, root: Path) -> None:
        """Use ``root``, which need not exist yet."""
        self._root = root

    def read(self, path: str) -> bytes | None:
        """Return a file, or None when there is none."""
        target = self._root / path
        return target.read_bytes() if target.exists() else None

    def write(self, path: str, content: bytes) -> None:
        """Add or replace a file, whole or not at all."""
        replace_file(self._root / path, content)


def pack_site(site: Mapping[str, BaseModel]) -> dict[str, bytes]:
    """Return every file of the site by its path. The manifest, which names the others, is last."""
    files, named = {}, {}
    for name, page in site.items():
        content = _encode(page.model_dump(mode="json"))
        digest = hashlib.sha256(content).hexdigest()
        path = f"{name}.{digest[:16]}.json"
        files[path] = content
        named[name] = {"path": path, "sha256": digest}
    files[MANIFEST] = _encode({"schema_version": SCHEMA_VERSION, "files": named})
    return files


def _named(manifest: bytes) -> dict[str, str]:
    """Return the path of each page a manifest names."""
    return {name: entry["path"] for name, entry in json.loads(manifest)["files"].items()}


def losses(files: Mapping[str, bytes], store: Store) -> list[str]:
    """Return what the site in ``store`` holds of finished races and this one would lose.

    A database that is down, a feed that returns half a race or a missing season all look like a
    normal export otherwise. Empty when there is no site yet. Only pages that change are read.
    """
    last = store.read(MANIFEST)
    if last is None:
        return []
    before: dict[str, int] = {}
    for name, path in _named(last).items():
        if path in files:
            continue
        page = store.read(path)
        if page is None:
            raise RuntimeError(f"the last site names {path}, which is gone")
        before |= _held(name, json.loads(page))
    now: dict[str, int] = {}
    for name, path in _named(files[MANIFEST]).items():
        now |= _held(name, json.loads(files[path]))
    return [
        f"{what}: {count} before, {now.get(what, 0)} now"
        for what, count in before.items()
        if now.get(what, 0) < count
    ]


def write_site(files: Mapping[str, bytes], store: Store, *, everything: bool = False) -> bool:
    """Write the new pages and then the manifest. Return whether anything was written.

    Until the manifest is replaced, the last site stays as it was. ``everything`` also writes the
    pages the last manifest names, in case one is gone.
    """
    last = None if everything else store.read(MANIFEST)
    if last == files[MANIFEST]:
        return False
    kept = set(_named(last).values()) if last else set()
    for path, content in files.items():
        if path not in kept:
            store.write(path, content)
    return True


def json_schema() -> dict[str, Any]:
    """Return the JSON Schema of every page kind, for the site's own checks."""
    kinds: dict[str, type[BaseModel]] = {
        "race": RacePage,
        "season": SeasonPage,
        "drivers": DriversPage,
    }
    return {kind: page.model_json_schema() for kind, page in kinds.items()}
