"""Copy the database to a file on this computer, or put lost rows back from one.

    python scripts/backup_database.py --env-file .env.local
    python scripts/backup_database.py --env-file .env.local --restore FILE
    python scripts/backup_database.py --env-file .env.local --restore FILE --write

A backup holds the forecasts, results and learned state, and the record of issued forecasts. It
leaves out event logs, visits and locks. It only reads the database.

``--restore`` counts the rows the database lacks, and ``--write`` adds them. A row that is there is
never changed. The forecast record is in the file but is not put back: the database stamps a new
issue time on every row, which would be false.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.persistence.config import is_db_enabled  # noqa: E402
from src.persistence.db import get_supabase_client  # noqa: E402
from src.utils.env_file import load_env_file  # noqa: E402

logger = logging.getLogger(__name__)

# Each table with the columns that name a row, and how many rows to ask for at once.
TABLES: dict[str, tuple[tuple[str, ...], int]] = {
    "artifacts": (("id",), 50),
    "runtime_state": (("namespace", "state_key"), 500),
    "forecast_record": (("id",), 500),
}
RESTORED = ("artifacts", "runtime_state")
# Outside the repository, which is public.
FOLDER = Path.home() / "trackside-labs-backups"

Rows = dict[tuple[Any, ...], dict[str, Any]]


def read_table(client: Any, table: str, columns: str = "*") -> Rows:
    """Return every row of a table by its name. Raises when rows changed while reading."""
    names, size = TABLES[table]
    rows: Rows = {}
    read, total = 0, None
    while total is None or read < total:
        query = client.table(table).select(columns, count="exact")
        for name in names:
            query = query.order(name)
        answer = query.range(read, read + size - 1).execute()
        total = answer.count
        if not answer.data:
            break
        read += len(answer.data)
        rows |= {tuple(row[name] for name in names): row for row in answer.data}
    if len(rows) != total:
        raise RuntimeError(f"{table} changed while it was read: {len(rows)} of {total} rows")
    return rows


def back_up(client: Any, folder: Path) -> Path:
    """Write every table to one new file, read it back and return its path."""
    tables = {table: list(read_table(client, table).values()) for table in TABLES}
    if not tables["artifacts"]:
        raise RuntimeError("the database holds no artifacts, so there is nothing to back up")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{datetime.now(UTC):%Y-%m-%d-%H%M%S}.json.gz"
    part = path.with_suffix(".part")
    with gzip.open(part, "wt", encoding="utf-8") as file:
        json.dump(tables, file, sort_keys=True)
    if read_backup(part) != tables:
        raise RuntimeError(f"{part} does not hold what the database holds")
    part.replace(path)
    return path


def read_backup(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Return the tables in a backup."""
    with gzip.open(path, "rt", encoding="utf-8") as file:
        tables: dict[str, list[dict[str, Any]]] = json.load(file)
    return tables


def restore(client: Any, path: Path, *, write: bool) -> dict[str, int]:
    """Count the rows the database lacks, by table, and add them when ``write`` is set."""
    saved = read_backup(path)
    counts = {}
    for table in RESTORED:
        names, size = TABLES[table]
        there = read_table(client, table, ",".join(names))
        lost = [row for row in saved[table] if tuple(row[name] for name in names) not in there]
        counts[table] = len(lost)
        for start in range(0, len(lost) if write else 0, size):
            client.table(table).upsert(
                lost[start : start + size], on_conflict=",".join(names), ignore_duplicates=True
            ).execute()
    return counts


def main(argv: list[str] | None = None) -> int:
    """Back up or restore. Return 2 without a database."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--out", type=Path, default=FOLDER, help=f"folder, default {FOLDER}")
    parser.add_argument("--restore", type=Path, metavar="FILE")
    parser.add_argument("--write", action="store_true", help="add the lost rows")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    if args.write and not args.restore:
        parser.error("--write needs --restore")
    if args.env_file:
        load_env_file(args.env_file)
    if not is_db_enabled():
        logger.error("No database: set USE_DB_STORAGE, SUPABASE_URL and SUPABASE_KEY")
        return 2
    if PROJECT_ROOT in [args.out.resolve(), *args.out.resolve().parents]:
        parser.error("--out must be outside this repository, which is public")

    client = get_supabase_client()
    if args.restore:
        for table, count in restore(client, args.restore, write=args.write).items():
            logger.info("%s: %d lost rows%s", table, count, " put back" if args.write else "")
        return 0
    path = back_up(client, args.out)
    for table, rows in read_backup(path).items():
        logger.info("%s: %d rows", table, len(rows))
    logger.info("Saved %s, %.1f MB", path, os.path.getsize(path) / 1e6)
    return 0


if __name__ == "__main__":
    sys.exit(main())
