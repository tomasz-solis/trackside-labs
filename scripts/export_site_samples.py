"""Write the sample data the public site builds from when ``SITE_DATA`` is not set.

    uv run python scripts/export_site_samples.py

Six real races of 2026 (a normal one, sprints, one without a gap chart) and a made-up next race with
a real older prediction on it, so that every kind of page is in every build. Also renews
``site/schema.json``. Reads forecasts as ``scripts/export_site_data.py`` does.
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_site_data import RACES, read_races, saved_forecasts  # noqa: E402

from src.pipeline.site_data import (  # noqa: E402
    Folder,
    build_site,
    json_schema,
    pack_site,
    write_site,
)

SITE = PROJECT_ROOT / "site"
ROUNDS = (1, 4, 8, 14, 19, 23)
NOW = datetime(2027, 3, 10, tzinfo=UTC)
# Made up: the real times come from the 2027 calendar.
NEXT = {
    "year": 2027,
    "round": 1,
    "race": "Bahrain Grand Prix",
    "sessions": {
        "FP1": "2027-03-12T11:30:00+00:00",
        "SQ": "2027-03-12T15:30:00+00:00",
        "SPRINT": "2027-03-13T12:00:00+00:00",
        "Q": "2027-03-13T16:00:00+00:00",
        "R": "2027-03-14T15:00:00+00:00",
    },
}


def _next_forecast(forecasts: list[dict]) -> dict:
    """Return the newest sprint-weekend prediction from before practice, moved to the next race."""
    forecast = copy.deepcopy(
        max(
            (
                one
                for one in forecasts
                if one["metadata"]["session_name"] == "PRE"
                and one["metadata"].get("weekend_format") == "sprint"
            ),
            key=lambda one: one["metadata"]["predicted_at"],
        )
    )
    forecast["metadata"] |= {
        "year": NEXT["year"],
        "race_name": NEXT["race"],
        "predicted_at": "2027-03-09T10:00:00+00:00",
    }
    return forecast


def main(argv: list[str] | None = None) -> int:
    """Replace the sample data and the schema."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args(argv)
    forecasts = saved_forecasts(2026, args.predictions)
    races = [race for race in read_races(2026, RACES) if race["round"] in ROUNDS]
    site = build_site(races, forecasts, NOW)
    site |= build_site([NEXT], [_next_forecast(forecasts)], NOW)
    out = SITE / "fixtures"
    for folder in ("races", "seasons", "drivers"):
        shutil.rmtree(out / folder, ignore_errors=True)
    write_site(pack_site(site), Folder(out), everything=True)
    (SITE / "schema.json").write_text(
        json.dumps(json_schema(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
