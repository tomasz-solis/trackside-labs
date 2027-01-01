"""Season forecast: the sizes it measures, the seasons it simulates, the points it counts."""

import numpy as np
import pytest
from scripts.predict_season import save

from src.analysis import season_forecast
from src.analysis.season_forecast import (
    RACE_POINTS,
    SPRINT_POINTS,
    Entry,
    Ratings,
    SeasonForecast,
    Settings,
    Sizes,
    measure,
    points_of,
    rate,
    simulate,
)

TEAMS = 10
LINEUP = {f"t{i}": [f"d{2 * i}", f"d{2 * i + 1}"] for i in range(TEAMS)}
STILL = Sizes(1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def _ratings(gap: float = 0.2) -> Ratings:
    """Rate t0 the best team and the first driver of each pair slightly the better."""
    team = {f"t{i}": gap * (TEAMS / 2 - i) for i in range(TEAMS)}
    driver = {f"d{i}": 0.01 if i % 2 == 0 else -0.01 for i in range(2 * TEAMS)}
    return Ratings(2025, team, driver, 0.0)


@pytest.fixture(scope="module")
def made_up() -> tuple[list[Entry], np.ndarray, float]:
    """Twelve seasons drawn from known sizes: winter 0.35, one car's luck 0.45.

    A finishing order always spreads the same, so scores stretch every size by one factor, the
    third thing returned.
    """
    rng = np.random.default_rng(3)
    level = np.linspace(0.9, -0.9, TEAMS)
    history = []
    spread = []
    for year in range(2010, 2022):
        level = 0.85 * level + rng.normal(0, 0.35, TEAMS)
        level -= level.mean()
        spread.append(np.hypot(level.std(), 0.45))
        for number in range(1, 19):
            for kind in ("qualifying", "race"):
                shown = np.repeat(level, 2) + rng.normal(0, 0.45, 2 * TEAMS)
                for place, car in enumerate(np.argsort(-shown), 1):
                    history.append(Entry(year, number, kind, f"d{car}", f"t{car // 2}", place))
    return history, level, 0.96 / float(np.mean(spread))


def test_sizes_and_order_are_found_again(made_up, monkeypatch):
    """The measured winter and luck come back near the ones the seasons were made with."""
    monkeypatch.setattr(season_forecast, "NEW_RULES", frozenset())
    history, level, stretch = made_up
    sizes = measure(history, 2021, Settings())
    assert sizes.winter == pytest.approx(0.35 * stretch, rel=0.2)
    assert sizes.car == pytest.approx(0.45 * stretch, rel=0.15)
    assert sizes.drift < 0.05
    found = rate(history, 2021, Settings()).team
    assert np.corrcoef(level, [found[f"t{i}"] for i in range(TEAMS)])[0, 1] > 0.97


def test_a_season_after_the_one_asked_for_changes_nothing(made_up):
    """A forecast cannot read the season it forecasts."""
    history, _, _ = made_up
    before = [e for e in history if e.year <= 2020]
    assert measure(history, 2020, Settings()) == measure(before, 2020, Settings())
    assert rate(history, 2020, Settings()) == rate(before, 2020, Settings())


def test_every_simulated_season_hands_out_all_points():
    """Two sprints and three races are worth the same whoever scores."""
    sizes = Sizes(0.9, 0.3, 0.4, 0.05, 0.1, 0.5, 0.1, 0.0)
    forecast = simulate(_ratings(), sizes, LINEUP, [True, False, True], year=2027, runs=200, seed=1)
    total = 3 * sum(RACE_POINTS) + 2 * sum(SPRINT_POINTS)
    assert (forecast.driver_points.sum(axis=1) == total).all()
    assert (forecast.team_points.sum(axis=1) == total).all()
    assert sum(forecast.driver_title.values()) == pytest.approx(1)
    assert sum(forecast.team_title.values()) == pytest.approx(1)


def test_without_any_luck_the_best_car_wins_everything():
    """With every size at zero the season is the order itself."""
    forecast = simulate(_ratings(), STILL, LINEUP, [False] * 4, year=2027, runs=10)
    assert forecast.driver_title["d0"] == 1
    assert (forecast.driver_points[:, 0] == 100).all()


def test_a_winter_makes_the_favourite_less_certain():
    """Race luck alone averages out over a season; a winter change does not."""
    luck = Sizes(1.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.1)
    winter = Sizes(1.0, 0.4, 0.6, 0.0, 0.0, 0.5, 0.0, 0.1)
    sure = simulate(_ratings(), luck, LINEUP, [False] * 24, year=2027, runs=500)
    open_ = simulate(_ratings(), winter, LINEUP, [False] * 24, year=2027, runs=500)
    assert sure.team_title["t0"] > open_.team_title["t0"] + 0.2


def test_a_new_team_and_a_new_driver_are_forecast():
    """A team without a past starts as the slowest one; a rookie as the average newcomer."""
    lineup = LINEUP | {"fresh": ["rookie", "d99"]}
    forecast = simulate(_ratings(), STILL, lineup, [False], year=2027, runs=5)
    assert forecast.team_title["fresh"] == 0
    assert len(forecast.drivers) == 22


def test_points_follow_todays_tables_and_team_names():
    """A sprint counts, qualifying does not, and a renamed team keeps its points."""
    drivers, teams = points_of(
        [
            Entry(2026, 1, "race", "a", "sauber", 1),
            Entry(2026, 1, "sprint", "a", "sauber", 8),
            Entry(2026, 1, "qualifying", "b", "sauber", 1),
            Entry(2026, 1, "race", "b", "sauber", 11),
        ]
    )
    assert drivers == {"a": 26, "b": 0}
    assert teams == {"audi": 26}


def test_a_rookie_season_counts_for_less():
    """A driver beaten as a rookie and ahead a year later is rated above that teammate."""
    history = [Entry(2023, 1, "race", "old", "a", 1), Entry(2023, 1, "race", "other", "a", 2)]
    for year, order in ((2024, ("old", "rookie")), (2025, ("rookie", "old"))):
        for number in range(1, 11):
            history += [
                Entry(year, number, "race", driver, "a", place)
                for place, driver in enumerate(order, 1)
            ]

    def lead(share: float) -> float:
        driver = rate(history, 2025, Settings(rookie_share=share)).driver
        return driver["rookie"] - driver["old"]

    assert lead(0.5) > lead(1.0) > 0


def test_a_saved_forecast_is_never_replaced(tmp_path):
    """The second save on the same day fails and the first file stays as it was."""
    forecast = SeasonForecast(
        ("d",), ("t",), np.ones((2, 1)), np.ones((2, 1)), {"d": 1.0}, {"t": 1.0}
    )
    save(forecast, {"d": "D", "t": "T"}, 2027, "2027-01-01", tmp_path)
    before = (tmp_path / "2027-01-01.json").read_bytes()
    with pytest.raises(FileExistsError):
        save(forecast, {"d": "X", "t": "Y"}, 2027, "2027-01-01", tmp_path)
    assert (tmp_path / "2027-01-01.json").read_bytes() == before
