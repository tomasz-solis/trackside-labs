"""Give a driver who raced without a saved profile one, so their season can be learned.

Teammate gaps update both cars, and a pair with an unknown driver was skipped: Câmara raced the
last four rounds of 2026 without teaching the model anything about either Haas.
"""

from __future__ import annotations

import json
import logging
from collections.abc import MutableMapping
from typing import Any

import pandas as pd

from src.models.driver_seconds_state import DriverSecondsState, write_driver_seconds_state
from src.predictors.baseline.race.preparation_flow import build_missing_driver_fallback
from src.utils.data_paths import resolve_repo_data_path

logger = logging.getLogger(__name__)

_ROOKIE_FALLBACK_FILE = "data/processed/driver_seconds_rookie_fallback/latest.json"


def add_new_drivers(
    drivers_payload: MutableMapping[str, Any],
    aggregate_rows: pd.DataFrame | None,
    *,
    season_year: int,
) -> list[str]:
    """Add a profile for every driver in the teammate gaps who has none, and return their codes.

    Pace, racecraft and retirement risk are what the forecast already assumed for a driver
    without a profile, from the teammate. The seconds start at the usual rookie gap with a wide
    uncertainty, so the first races decide.
    """
    if aggregate_rows is None or aggregate_rows.empty:
        return []

    added: list[str] = []
    for row in aggregate_rows.itertuples(index=False):
        pair = (str(row.reference_driver_code), str(row.comparison_driver_code))
        for code, teammate in (pair, pair[::-1]):
            if code in drivers_payload or teammate not in drivers_payload:
                continue
            drivers_payload[code] = _new_profile(
                code, teammate, drivers_payload[teammate], season_year
            )
            added.append(code)
            logger.info("Added a profile for new driver %s, from teammate %s", code, teammate)
    return added


def _new_profile(
    code: str, teammate: str, teammate_entry: dict[str, Any], season_year: int
) -> dict[str, Any]:
    """Build the starting profile of one rookie."""
    profile = build_missing_driver_fallback(
        code,
        "",
        config=None,
        infer_missing_driver_experience_tier_fn=lambda _code: "rookie",
        get_teammate_driver_data_fn=lambda _code, _team: (teammate, teammate_entry),
        logger=logger,
    )
    profile["experience"]["debut_year"] = season_year
    profile["prior_source"] = "new_driver"

    fallback = json.loads(resolve_repo_data_path(_ROOKIE_FALLBACK_FILE).read_text(encoding="utf-8"))
    race, qualifying = fallback["race"], fallback["qualifying"]
    write_driver_seconds_state(
        profile,
        DriverSecondsState(
            race_rating_mu_s=float(race["mu_s"]),
            race_rating_sigma_s=float(race["sigma_s"]),
            quali_rating_mu_s=float(qualifying["mu_s"]),
            quali_rating_sigma_s=float(qualifying["sigma_s"]),
        ),
    )
    return profile
