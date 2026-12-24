"""Write the public site's data files for one season.

    uv run python scripts/export_site_data.py --year 2026 --out data/site

Reads the race files from ``scripts/build_race_accounts.py`` and the saved forecasts from the
configured store, or from ``--predictions`` (a JSON list). Changes no forecast and no store.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline.site_data import build_site, json_schema, write_site  # noqa: E402
from src.utils.json_io import read_json_object  # noqa: E402

logger = logging.getLogger(__name__)


def _saved_forecasts(year: int, path: Path | None) -> list[dict]:
    if path is not None:
        return json.loads(path.read_text(encoding="utf-8"))
    from src.utils.prediction_logger import PredictionLogger

    return PredictionLogger().get_all_predictions(year)


def main(argv: list[str] | None = None) -> int:
    """Export one season. Return 1 when there is no measured race to export."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument(
        "--races", type=Path, default=PROJECT_ROOT / "data" / "processed" / "race_accounts"
    )
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    races = [read_json_object(path) for path in sorted(args.races.glob(f"{args.year}_*.json"))]
    if not races:
        logger.error("No race files for %s in %s", args.year, args.races)
        return 1
    site = build_site(races, _saved_forecasts(args.year, args.predictions), datetime.now(UTC))
    changed = write_site(site, args.out)
    (args.out / "schema.json").write_text(
        json.dumps(json_schema(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    logger.info("%s: %d pages, %s", args.out, len(site), "changed" if changed else "nothing new")
    return 0


if __name__ == "__main__":
    sys.exit(main())
