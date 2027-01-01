"""Forecast a whole season before it starts: title chances and points for drivers and teams.

It uses official results only. A car's performance in a session is its place turned into a normal
score, so 0 is the middle of the field and +1 is about sixth from the front of 22. That score is a team part, a
driver part and noise. A season is then simulated many times, and in each run every team first gets
one winter change that lasts all season, then a slow drift, and only then the luck of each race.
The size of each is measured on earlier seasons. Leaving the winter out would make the favourites
look far too certain.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np

RACE_POINTS = (25, 18, 15, 12, 10, 8, 6, 4, 2, 1)
SPRINT_POINTS = (8, 7, 6, 5, 4, 3, 2, 1)

# Seasons whose cars were built to new technical rules, so last season says less about them.
NEW_RULES = frozenset({2014, 2017, 2022, 2026})

# The same team under an earlier name.
TEAM_NOW = {
    "toro_rosso": "rb",
    "alphatauri": "rb",
    "force_india": "aston_martin",
    "racing_point": "aston_martin",
    "lotus_f1": "alpine",
    "renault": "alpine",
    "sauber": "audi",
    "alfa": "audi",
    "virgin": "manor",
    "marussia": "manor",
    "lotus_racing": "caterham",
}


@dataclass(frozen=True)
class Entry:
    """One car in one session. ``finished`` is always true in qualifying."""

    year: int
    round: int
    session: str  # "race", "sprint" or "qualifying"
    driver: str
    team: str
    place: int
    finished: bool = True


@dataclass(frozen=True)
class Settings:
    """Choices that are not measured. ``scripts/predict_season.py --check`` compares them."""

    qualifying_share: float = 0.5
    half_life: float = 8.0  # races, for a team's level at the end of a season
    driver_half_life: float = 0.5  # seasons, for a driver against teammates
    driver_ridge: float = 10.0  # as many sessions as pull a driver halfway to the average
    rookie_share: float = 0.5  # what a team's season counts for when one driver is in their first


@dataclass(frozen=True)
class Sizes:
    """How much things move, in normal scores, measured on earlier seasons."""

    keep: float  # share of a team's lead or deficit that survives a winter
    winter: float
    winter_new_rules: float
    drift: float  # per race
    weekend: float  # shared by both cars of a team
    car: float
    driver: float  # how wrong a driver's rating can be
    out: float  # chance that a car does not finish


@dataclass(frozen=True)
class Ratings:
    """Where every team and driver stood at the end of a season."""

    year: int
    team: dict[str, float]
    driver: dict[str, float]
    newcomer: float


@dataclass(frozen=True)
class SeasonForecast:
    """Points of every simulated season, one row a run."""

    drivers: tuple[str, ...]
    teams: tuple[str, ...]
    driver_points: np.ndarray
    team_points: np.ndarray
    driver_title: dict[str, float]
    team_title: dict[str, float]


def _scores(entries: Sequence[Entry]) -> dict[str, float]:
    """Turn the order of the cars that finished one session into normal scores by driver."""
    order = sorted((e for e in entries if e.finished), key=lambda e: e.place)
    n = len(order)
    normal = NormalDist()
    return {e.driver: normal.inv_cdf((n - i - 0.375) / (n + 0.25)) for i, e in enumerate(order)}


def performances(
    history: Sequence[Entry], settings: Settings
) -> dict[tuple[int, int], dict[str, tuple[str, float]]]:
    """Return each driver's team and score for every weekend, qualifying and race blended."""
    sessions: dict[tuple[int, int, str], list[Entry]] = defaultdict(list)
    for entry in history:
        sessions[entry.year, entry.round, entry.session].append(entry)
    weekends: dict[tuple[int, int], dict[str, tuple[str, float]]] = {}
    for year, number in sorted({(y, r) for y, r, _ in sessions}):
        found = {
            kind: _scores(sessions.get((year, number, kind), [])) for kind in ("race", "qualifying")
        }
        team = {
            e.driver: TEAM_NOW.get(e.team, e.team)
            for kind in found
            for e in sessions.get((year, number, kind), [])
        }
        weekend = {}
        for driver, name in team.items():
            race, qualifying = found["race"].get(driver), found["qualifying"].get(driver)
            if race is None and qualifying is None:
                continue
            if race is None or qualifying is None:
                score = race if qualifying is None else qualifying
            else:
                share = settings.qualifying_share
                score = share * qualifying + (1 - share) * race
            assert score is not None
            weekend[driver] = (name, score)
        weekends[year, number] = weekend
    return weekends


def rate(history: Sequence[Entry], year: int, settings: Settings) -> Ratings:
    """Rate teams and drivers from everything up to the end of ``year``.

    Drivers are compared with their teammates only, over several seasons, by one ridge regression
    with a level for each team in each season. A team's level is then what its cars did in its last
    races once the drivers are taken out.
    """
    weekends = {k: v for k, v in performances(history, settings).items() if k[0] <= year}
    drivers = sorted({d for weekend in weekends.values() for d in weekend})
    cars = sorted({(y, t) for (y, _), weekend in weekends.items() for t, _ in weekend.values()})
    at_driver = {d: i for i, d in enumerate(drivers)}
    at_car = {c: len(drivers) + i for i, c in enumerate(cars)}
    size = len(drivers) + len(cars)
    left, right = np.zeros((size, size)), np.zeros(size)
    first: dict[str, int] = {}
    for (y, _), weekend in sorted(weekends.items()):
        for driver in weekend:
            first.setdefault(driver, y)
    began = min(first.values())
    for (y, _), weekend in weekends.items():
        recent = 0.5 ** ((year - y) / settings.driver_half_life)
        learning = {team for driver, (team, _) in weekend.items() if first[driver] == y > began}
        for driver, (team, score) in weekend.items():
            weight = recent * (settings.rookie_share if team in learning else 1.0)
            i, j = at_driver[driver], at_car[y, team]
            left[i, i] += weight
            left[j, j] += weight
            left[i, j] += weight
            left[j, i] += weight
            right[i] += weight * score
            right[j] += weight * score
    left[np.arange(len(drivers)), np.arange(len(drivers))] += settings.driver_ridge
    left[np.arange(len(drivers), size), np.arange(len(drivers), size)] += 1e-6
    solved = np.linalg.solve(left, right)
    rating = {d: float(solved[i]) for d, i in at_driver.items()}

    last = max(r for y, r in weekends if y == year)
    total: dict[str, float] = defaultdict(float)
    weights: dict[str, float] = defaultdict(float)
    for (y, number), weekend in weekends.items():
        if y != year:
            continue
        weight = 0.5 ** ((last - number) / settings.half_life)
        for driver, (team, score) in weekend.items():
            total[team] += weight * (score - rating[driver])
            weights[team] += weight
    level = {t: total[t] / weights[t] for t in total}
    centre = float(np.mean(list(level.values())))

    fresh = [rating[d] for d, y in first.items() if began < y]
    return Ratings(
        year,
        {t: v - centre for t, v in level.items()},
        rating,
        float(np.mean(fresh)) if fresh else 0.0,
    )


def _team_weekends(
    history: Sequence[Entry], year: int, ratings: Ratings, settings: Settings
) -> dict[str, dict[int, dict[str, float]]]:
    """Return what each car of a team did in each race of a season, the drivers taken out."""
    found: dict[str, dict[int, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    season = [e for e in history if e.year == year]
    for (_, number), weekend in performances(season, settings).items():
        for driver, (team, score) in weekend.items():
            found[team][number][driver] = score - ratings.driver.get(driver, ratings.newcomer)
    return found


def measure(history: Sequence[Entry], until: int, settings: Settings) -> Sizes:
    """Measure how much teams, cars and races vary, on seasons up to and including ``until``."""
    years = [y for y in sorted({e.year for e in history}) if y <= until]
    ends = {y: rate(history, y, settings) for y in years}
    before: list[float] = []
    after: list[float] = []
    new_rules: list[bool] = []
    near: list[float] = []
    far: list[float] = []
    shared: list[float] = []
    alone: list[float] = []
    weight: list[int] = []
    race_only = replace(settings, qualifying_share=0.0)
    for y in years:
        cars = _team_weekends(history, y, ends[y], settings)
        level = {
            t: float(np.mean([np.mean(list(v.values())) for v in runs.values()]))
            for t, runs in cars.items()
        }
        if y - 1 in ends:
            for team in level.keys() & ends[y - 1].team.keys():
                before.append(ends[y - 1].team[team])
                after.append(level[team])
                new_rules.append(y in NEW_RULES)
        for runs in cars.values():
            means = {number: float(np.mean(list(v.values()))) for number, v in runs.items()}
            for gap, moved in ((1, near), (10, far)):
                moved += [(means[r + gap] - means[r]) ** 2 for r in means if r + gap in means]
        # Points come from the race alone, so its luck is measured on the race alone.
        for runs in _team_weekends(history, y, ends[y], race_only).values():
            middle = {r: float(np.mean(list(v.values()))) for r, v in runs.items() if len(v) == 2}
            gaps: dict[tuple[str, ...], list[float]] = defaultdict(list)
            for v in runs.values():
                if len(v) == 2:
                    one, two = sorted(v)
                    gaps[one, two].append(v[one] - v[two])
            # A gap that lasts all season is the drivers, not luck, and is measured on its own.
            alone += [float(np.var(gap, ddof=1)) / 2 for gap in gaps.values() if len(gap) > 4]
            weight += [len(gap) for gap in gaps.values() if len(gap) > 4]
            for r, mean in middle.items():
                around = [middle[q] for q in (r - 1, r + 1) if q in middle]
                if len(around) == 2:
                    shared.append((mean - float(np.mean(around))) ** 2 / 1.5)
    x, z, new = np.array(before), np.array(after), np.array(new_rules)
    keep = float(x @ z / (x @ x))
    miss = z - keep * x
    # What a mean of two cars moves between two races is luck; more over ten races is drift.
    drift = max(0.0, (float(np.mean(far)) - float(np.mean(near))) / 9)
    car = float(np.average(alone, weights=weight))
    weekend = max(0.0, float(np.mean(shared)) - car / 2)
    races = [e for e in history if e.session == "race" and until - 3 <= e.year <= until]
    calm = miss[~new] if (~new).any() else miss
    rough = miss[new] if new.any() else miss
    return Sizes(
        keep=keep,
        winter=float(np.sqrt(np.mean(calm**2))),
        winter_new_rules=float(max(np.sqrt(np.mean(rough**2)), np.sqrt(np.mean(calm**2)))),
        drift=float(np.sqrt(drift)),
        weekend=float(np.sqrt(weekend)),
        car=float(np.sqrt(car)),
        driver=_driver_error(history, years, ends, settings),
        out=float(np.mean([not e.finished for e in races])),
    )


def _driver_error(
    history: Sequence[Entry], years: Sequence[int], ends: Mapping[int, Ratings], settings: Settings
) -> float:
    """Return how far a driver's rating is off a season later, from the gaps between teammates."""
    square, luck = [], []
    for y in years:
        if y - 1 not in ends:
            continue
        gaps: dict[tuple[str, str], list[float]] = defaultdict(list)
        for weekend in performances([e for e in history if e.year == y], settings).values():
            teams: dict[str, list[tuple[str, float]]] = defaultdict(list)
            for driver, (team, score) in weekend.items():
                teams[team].append((driver, score))
            for pair in teams.values():
                if len(pair) == 2:
                    (a, one), (b, two) = sorted(pair)
                    gaps[a, b].append(one - two)
        rated = ends[y - 1]
        for (a, b), values in gaps.items():
            if len(values) < 5:
                continue
            expected = rated.driver.get(a, rated.newcomer) - rated.driver.get(b, rated.newcomer)
            square.append((float(np.mean(values)) - expected) ** 2)
            luck.append(float(np.var(values, ddof=1)) / len(values))
    if not square:
        return 0.0
    return float(np.sqrt(max(0.0, float(np.mean(square)) - float(np.mean(luck))) / 2))


def simulate(
    ratings: Ratings,
    sizes: Sizes,
    lineup: Mapping[str, Sequence[str]],
    sprints: Sequence[bool],
    *,
    year: int,
    runs: int = 20000,
    seed: int = 42,
) -> SeasonForecast:
    """Simulate the season ``runs`` times. ``sprints`` says for each race if it has a sprint."""
    rng = np.random.default_rng(seed)
    teams = tuple(lineup)
    drivers = tuple(d for team in teams for d in lineup[team])
    of = np.array([i for i, team in enumerate(teams) for _ in lineup[team]])
    slowest = min(ratings.team.values())
    start = np.array([ratings.team.get(TEAM_NOW.get(t, t), slowest) for t in teams])
    skill = np.array([ratings.driver.get(d, ratings.newcomer) for d in drivers])
    winter = sizes.winter_new_rules if year in NEW_RULES else sizes.winter

    level = sizes.keep * start + rng.normal(0, winter, (runs, len(teams)))
    # The winter was measured against a whole season's average, so the drift runs around its middle.
    walk = rng.normal(0, sizes.drift, (len(sprints), runs, len(teams))).cumsum(axis=0)
    walk -= walk.mean(axis=0)
    skill = skill + rng.normal(0, sizes.driver, (runs, len(drivers)))
    points = np.zeros((runs, len(drivers)))
    wins = np.zeros((runs, len(drivers)))
    for number, sprint in enumerate(sprints):
        car = level + walk[number]
        for table in (RACE_POINTS, SPRINT_POINTS) if sprint else (RACE_POINTS,):
            shown = (
                (car + rng.normal(0, sizes.weekend, car.shape))[:, of]
                + skill
                + rng.normal(0, sizes.car, skill.shape)
            )
            # A sprint is a third of the distance, so a car breaks down a third as often.
            chance = sizes.out if table is RACE_POINTS else sizes.out / 3
            shown[rng.random(shown.shape) < chance] = -np.inf
            order = np.argsort(-shown, axis=1)
            for place, worth in enumerate(table):
                points[np.arange(runs), order[:, place]] += worth
            if table is RACE_POINTS:
                wins[np.arange(runs), order[:, 0]] += 1
    team_points = np.zeros((runs, len(teams)))
    team_wins = np.zeros((runs, len(teams)))
    for i, team in enumerate(of):
        team_points[:, team] += points[:, i]
        team_wins[:, team] += wins[:, i]
    return SeasonForecast(
        drivers,
        teams,
        points,
        team_points,
        _titles(drivers, points, wins),
        _titles(teams, team_points, team_wins),
    )


def _titles(names: Sequence[str], points: np.ndarray, wins: np.ndarray) -> dict[str, float]:
    """Return how often each finishes the season first. Equal points go to the most wins."""
    first = (points + wins / 100).argmax(axis=1)
    return {name: float(np.mean(first == i)) for i, name in enumerate(names)}


def points_of(entries: Sequence[Entry]) -> tuple[dict[str, int], dict[str, int]]:
    """Return the points of a finished season by today's tables, by driver and by team."""
    drivers: dict[str, int] = defaultdict(int)
    teams: dict[str, int] = defaultdict(int)
    for entry in entries:
        table = {"race": RACE_POINTS, "sprint": SPRINT_POINTS}.get(entry.session)
        if table is None:
            continue
        worth = table[entry.place - 1] if entry.place <= len(table) else 0
        drivers[entry.driver] += worth
        teams[TEAM_NOW.get(entry.team, entry.team)] += worth
    return dict(drivers), dict(teams)
