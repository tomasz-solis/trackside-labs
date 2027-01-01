"""Write the public site's data files: every season it shows, in one go.

    uv run python scripts/export_site_data.py --year 2026 2027 --out data/site
    python scripts/export_site_data.py --year 2026 2027 --publish

Reads the race files from ``scripts/build_race_accounts.py`` and the committed corner speeds; the
configured store fills in the races they lack. The saved forecasts come from that store, or from
``--predictions`` (a JSON list), plus the recovered ones in ``data/processed/recovered_forecasts``.
Changes no forecast.

Stops and leaves the last site in place when the store cannot be read, or when a finished race would
hold less than before: fewer laps, results, predictions or cars. ``--force`` accepts the loss.

``--publish`` writes to the public bucket ``SITE_BUCKET`` instead of a folder, then asks the site's
host for a new build through ``SITE_DEPLOY_HOOK``, once for each change. That address is a secret:
whoever has it can start builds. A later run checks that the public site shows the data. Last, it
saves how the models beside the live one score, for the admin page only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests  # type: ignore[import-untyped,unused-ignore]
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extractors.car_track_traits import committed_path, load_car_track_traits  # noqa: E402
from src.persistence.artifact_store import ArtifactStore  # noqa: E402
from src.persistence.config import should_read_db_first  # noqa: E402
from src.persistence.runtime_state_store import RuntimeStateStore  # noqa: E402
from src.pipeline import contender_scores  # noqa: E402
from src.pipeline.site_data import (  # noqa: E402
    MANIFEST,
    Folder,
    Store,
    build_site,
    losses,
    pack_site,
    write_site,
)
from src.utils.json_io import read_json_object  # noqa: E402
from src.utils.peak_memory import peak_memory  # noqa: E402

logger = logging.getLogger(__name__)

RACES = PROJECT_ROOT / "data" / "processed" / "race_accounts"
# Forecasts made in time that a later rebuild overwrote in the store, as Git history has them.
RECOVERED = PROJECT_ROOT / "data" / "processed" / "recovered_forecasts"
# Holds the manifest the host was last asked to build.
_ASKED = "asked.json"
# The manifest the public site was built from, which `npm run build:live` puts there.
_LIVE = "https://www.tracksidelabs.com/data.json"
_BUILD_TIME = timedelta(minutes=15)
# Answers of a host that does not let this visitor in, whatever the page holds.
_TURNED_AWAY = {401, 403, 429}


def saved_forecasts(year: int, path: Path | None) -> list[dict]:
    """Return a season's saved forecasts with the recovered ones. Raises when the store is down."""
    if path is not None:
        saved = json.loads(path.read_text(encoding="utf-8"))
    else:
        from src.utils.prediction_logger import PredictionLogger

        saved = PredictionLogger().get_all_predictions(year, strict=True)
    return saved + [read_json_object(path) for path in sorted(RECOVERED.glob(f"{year}_*.json"))]


def _stored_races(year: int) -> list[dict]:
    """Return the races the hourly run measured, oldest version first. Raises when it cannot."""
    if not should_read_db_first():
        return []
    rows = ArtifactStore().list_artifacts(
        "race_account", key_prefix=f"{year}::", limit=1000, strict=True
    )
    return [row["data"] for row in sorted(rows, key=lambda row: row["version"])]


def read_races(year: int, folder: Path) -> list[dict]:
    """Return a season's races, each with its corner speeds. Files win over the store."""
    path = committed_path(year)
    committed = read_json_object(path)["races"] if path.exists() else {}
    speeds = {**load_car_track_traits(year)["races"], **committed}
    files = [read_json_object(path) for path in sorted(folder.glob(f"{year}_*.json"))]
    # A file may hold only the times of a race that has been run since.
    files.sort(key=lambda race: bool(race.get("cars")))
    ahead = [race for race in files if not race.get("cars")]
    races = {race["round"]: race for race in [*ahead, *_stored_races(year), *files[len(ahead) :]]}
    return [
        {**race, "traits": speeds.get(race["race"], {}).get("traits", {})}
        for _, race in sorted(races.items())
    ]


def _call_hook(hook: str) -> None:
    try:
        answer = requests.post(hook, timeout=30, allow_redirects=False)
    except requests.RequestException as exc:
        # The library puts the address in its messages, and the address is a secret.
        raise RuntimeError(f"the deploy hook gave no answer: {type(exc).__name__}") from None
    if not 200 <= answer.status_code < 300:
        raise RuntimeError(f"the deploy hook answered {answer.status_code}")


def _site_shows(manifest: bytes) -> bool:
    """Return whether the public site was built from this manifest, or refuses to tell.

    Its host may turn a visitor from a data centre away (401, 403 or 429). That says nothing about
    the data, so it asks for no build and fails no run.
    """
    try:
        answer = requests.get(_LIVE, params={"at": time.time_ns()}, timeout=30)
    except requests.RequestException as exc:
        logger.error("The public site gave no answer: %s", type(exc).__name__)
        return False
    if answer.status_code in _TURNED_AWAY:
        logger.warning(
            "Could not check the public site: it turned this job away with %s", answer.status_code
        )
        return True
    if answer.status_code != 200:
        logger.error("The public site answered %s", answer.status_code)
    return answer.status_code == 200 and answer.content == manifest


def ask_for_build(manifest: bytes, store: Store, hook: str) -> bool:
    """Ask the host to build the site from this manifest. Return whether it had to be asked.

    The store remembers the last manifest that was asked for, so a call that fails is made again by
    the next run even when no data has changed since. Raises when the call fails, and when a build
    asked for earlier never reached the public site; that one is asked for again first.
    """
    now = datetime.now(UTC)
    wanted = hashlib.sha256(manifest).hexdigest()
    last = json.loads(store.read(_ASKED) or b"{}")
    asked_before = last.get("manifest_sha256") == wanted
    if asked_before:
        asked_at = datetime.fromisoformat(last.get("asked_at", "2026-01-01T00:00:00+00:00"))
        if now - asked_at < _BUILD_TIME or _site_shows(manifest):
            return False
    _call_hook(hook)
    asked = {"manifest_sha256": wanted, "asked_at": now.isoformat(timespec="seconds")}
    store.write(_ASKED, json.dumps(asked).encode())
    if asked_before:
        raise RuntimeError(
            "the public site does not show the last data; asked for a new build. If this repeats, "
            "read the build log in Cloudflare"
        )
    return True


def main(argv: list[str] | None = None) -> int:
    """Export the seasons. Return 1, changing nothing, without races or with data lost.

    Return 1 as well when the site went out but the other models could not be scored, and 2 when
    ``--publish`` lacks a setting.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--year", type=int, nargs="+", required=True)
    parser.add_argument("--races", type=Path, default=RACES)
    parser.add_argument("--predictions", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--out", type=Path, help="write to this folder")
    target.add_argument("--publish", action="store_true", help="write to the public bucket")
    parser.add_argument("--force", action="store_true", help="publish even if data would be lost")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    bucket, hook = (os.getenv(name, "").strip() for name in ("SITE_BUCKET", "SITE_DEPLOY_HOOK"))
    store: Store
    if args.publish:
        if not bucket or not hook.startswith("https://"):
            logger.error("--publish needs SITE_BUCKET, and SITE_DEPLOY_HOOK with an https address")
            return 2
        from src.persistence.site_bucket import SiteBucket

        store = SiteBucket(bucket)
    else:
        store = Folder(args.out)

    site: dict[str, BaseModel] = {}
    scores: dict[str, dict] = {}
    unscored = False
    for year in args.year:
        races = read_races(year, args.races)
        if races:
            saved, now = saved_forecasts(year, args.predictions), datetime.now(UTC)
            site |= build_site(races, saved, now)
            if args.publish:
                try:
                    scores[str(year)] = contender_scores.score_contenders(races, saved, now)
                except Exception:  # noqa: BLE001 - a private table must not hold up the site
                    logger.exception("Could not score the other models of %s", year)
                    unscored = True
        else:
            logger.warning("No race files for %s in %s", year, args.races)
    if not site:
        logger.error("Nothing to export")
        return 1
    files = pack_site(site)
    lost = [] if args.force else losses(files, store)
    if lost:
        logger.error("Kept the last site, this one would lose:\n  %s", "\n  ".join(lost))
        return 1
    changed = write_site(files, store, everything=args.force)
    logger.info("%d pages, %s", len(site), "changed" if changed else "nothing new")
    if args.publish:
        if ask_for_build(files[MANIFEST], store, hook):
            logger.info("Asked for a new build of the site")
        RuntimeStateStore().upsert_many(contender_scores.NAMESPACE, scores)
        logger.info("Peak memory: %s", peak_memory())
    return int(unscored)


if __name__ == "__main__":
    sys.exit(main())
