"""Measure pre-season testing by how the cars are driven, and print the rough order of the pack.

The hourly job does this by itself before the first race. Run it by hand to see the order, or for
an older season. Days measured before are left alone.

    uv run python scripts/measure_testing.py --year 2027
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.openf1 import OpenF1Unavailable  # noqa: E402
from src.extractors.testing_traits import refresh_testing_traits  # noqa: E402


def main() -> int:
    """Measure the finished testing days of one season; return 1 when there is nothing to show."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--year", type=int, required=True)
    year = parser.parse_args().year
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        saved = refresh_testing_traits(year)
    except OpenF1Unavailable as exc:
        print(f"Testing could not be read: {exc}")
        return 1
    if not saved.get("order"):
        print(f"No finished testing day of {year} yet")
        return 1
    print(f"Speed in medium corners, {len(saved['days'])} testing days of {year}")
    print("Rough: last season's standings guessed the first races of 2023 to 2026 a bit better")
    print(f"{'':>3} {'team':<18} {'km/h behind':>11} {'places':>8} {'laps':>5}")
    for row in saved["order"]:
        places = f"{row['best_place']}-{row['worst_place']}" if row["best_place"] else "?"
        print(
            f"{row['place']:>3} {row['team']:<18} {row['behind_kph']:>11.1f} {places:>8}"
            f" {row['laps']:>5}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
