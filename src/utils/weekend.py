"""Resolve sprint vs conventional weekends from FastF1 with a local fallback."""

import json
import logging
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from src.utils.season_calendar import season_schedule

logger = logging.getLogger(__name__)
_EXCLUDED_SCHEDULE_EVENT_NAMES: dict[int, frozenset[str]] = {
    # Bahrain returned on 2026-10-04 as a round at Sepang; only Saudi Arabia stays cancelled.
    # "Malaysian Grand Prix" is Sepang's track-data key, not a 2026 event.
    2026: frozenset({"saudi arabian grand prix", "malaysian grand prix"})
}


def _fastf1_module() -> Any:
    """Import FastF1 only when schedule data is requested."""
    import fastf1 as fastf1_module

    return fastf1_module


def __getattr__(name: str) -> Any:
    """Backwards-compatible lazy access for tests and callers patching FastF1."""
    if name == "fastf1":
        module = _fastf1_module()
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def should_skip_schedule_event(year: int, event_name: str) -> bool:
    """Return True for non-race placeholders or canceled season entries."""
    normalized_name = str(event_name).strip().lower()
    if not normalized_name:
        return True
    if "testing" in normalized_name:
        return True
    return normalized_name in _EXCLUDED_SCHEDULE_EVENT_NAMES.get(int(year), frozenset())


@lru_cache(maxsize=8)
def _load_fallback_schedule_rows(year: int) -> tuple[tuple[str, str], ...]:
    """Load fallback `(EventName, EventFormat)` rows from local track data."""
    rows: list[tuple[str, str]] = []
    fallback_file = (
        Path("data/processed/track_characteristics") / f"{year}_track_characteristics.json"
    )
    if not fallback_file.exists():
        return tuple()

    try:
        with open(fallback_file) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("Could not load fallback schedule from %s: %s", fallback_file, exc)
        return tuple()

    tracks = data.get("tracks", {})
    for race_name, track_data in tracks.items():
        if should_skip_schedule_event(year, race_name):
            continue
        has_sprint = bool(isinstance(track_data, dict) and track_data.get("has_sprint", False))
        rows.append((race_name, "sprint" if has_sprint else "conventional"))

    return tuple(rows)


def _merge_schedule_rows(
    primary_rows: tuple[tuple[str, str], ...],
    fallback_rows: tuple[tuple[str, str], ...],
    *,
    year: int,
) -> tuple[tuple[str, str], ...]:
    """Append fallback races that are missing from the primary schedule snapshot."""
    merged = list(primary_rows)
    seen_names = {event_name.lower() for event_name, _ in primary_rows}
    supplemented: list[str] = []

    for race_name, event_format in fallback_rows:
        if should_skip_schedule_event(year, race_name):
            continue
        normalized_name = race_name.lower()
        if normalized_name in seen_names:
            continue
        merged.append((race_name, event_format))
        seen_names.add(normalized_name)
        supplemented.append(race_name)

    if supplemented:
        logger.info(
            "Supplemented %s schedule with local fallback races: %s",
            year,
            supplemented,
        )

    return tuple(merged)


_SCHEDULE_ARTIFACT_TYPE = "season_schedule"


def _schedule_artifact_key(year: int) -> str:
    return f"{int(year)}::season_schedule"


def _save_schedule_snapshot(year: int, rows: tuple[tuple[str, str], ...]) -> None:
    """Save FastF1's calendar order in DB modes, only when it changed. Never raises."""
    from src.persistence.config import should_write_to_db

    if not should_write_to_db():
        return
    try:
        from src.persistence.artifact_store import ArtifactStore

        store = ArtifactStore()
        stored = store.load_artifact(_SCHEDULE_ARTIFACT_TYPE, _schedule_artifact_key(year))
        payload = {"year": int(year), "rows": [list(row) for row in rows]}
        if isinstance(stored, dict) and stored.get("rows") == payload["rows"]:
            return
        store.save_artifact(_SCHEDULE_ARTIFACT_TYPE, _schedule_artifact_key(year), payload)
    except Exception as exc:  # noqa: BLE001 - a lost snapshot must not break schedule reads
        logger.warning("Could not save the %s calendar snapshot: %s", year, exc)


def _load_saved_schedule_rows(year: int) -> tuple[tuple[str, str], ...]:
    """Return the last saved FastF1 calendar in DB modes, or an empty tuple."""
    from src.persistence.config import should_read_db_first

    if not should_read_db_first():
        return tuple()
    try:
        from src.persistence.artifact_store import ArtifactStore

        stored = ArtifactStore().load_artifact(
            _SCHEDULE_ARTIFACT_TYPE, _schedule_artifact_key(year)
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load the saved %s calendar: %s", year, exc)
        return tuple()
    raw_rows = stored.get("rows") if isinstance(stored, dict) else None
    if not isinstance(raw_rows, list):
        return tuple()
    return tuple(
        (str(row[0]), str(row[1]))
        for row in raw_rows
        if isinstance(row, list | tuple) and len(row) == 2 and str(row[0]).strip()
    )


@lru_cache(maxsize=8)
def _get_schedule_rows(year: int) -> tuple[tuple[str, str], ...]:
    """Load schedule rows from FastF1 and fill missing races from local data."""
    rows: list[tuple[str, str]] = []

    try:
        schedule = season_schedule(year, _fastf1_module().get_event_schedule)
        if "EventName" in schedule.columns and "EventFormat" in schedule.columns:
            for _, event in schedule.iterrows():
                event_name = str(event.get("EventName", "")).strip()
                event_format = str(event.get("EventFormat", "")).strip().lower()
                if not event_name or "testing" in event_name.lower():
                    continue
                # FastF1 is the source of truth: it drops cancelled races itself, and a
                # hand-kept cancelled list must not hide one that comes back (2026 Bahrain).
                if should_skip_schedule_event(year, event_name):
                    logger.warning(
                        "FastF1 lists %r for %s although it is on the cancelled list; "
                        "keeping it. Update _EXCLUDED_SCHEDULE_EVENT_NAMES.",
                        event_name,
                        year,
                    )
                rows.append((event_name, event_format))
    except Exception as exc:
        logger.warning("Could not load FastF1 schedule for %s: %s", year, exc)

    if rows:
        _save_schedule_snapshot(year, tuple(rows))
    else:
        # The track file has no calendar order, so round numbers from it are wrong.
        # Prefer the last calendar FastF1 gave us.
        saved_rows = _load_saved_schedule_rows(year)
        if saved_rows:
            logger.info("Using the saved %s calendar because FastF1 returned no rows.", year)
            return saved_rows

    fallback_rows = _load_fallback_schedule_rows(year)
    if rows and fallback_rows:
        return _merge_schedule_rows(tuple(rows), fallback_rows, year=year)

    if rows:
        return tuple(rows)

    if fallback_rows:
        logger.info("Using local fallback schedule for %s because FastF1 returned no rows.", year)
        return fallback_rows

    return tuple()


def refresh_schedule_cache() -> None:
    """Clear cached schedule rows so the next lookup refetches them."""
    _get_schedule_rows.cache_clear()
    _load_fallback_schedule_rows.cache_clear()


def get_schedule_rows(year: int) -> tuple[tuple[str, str], ...]:
    """Return cached `(EventName, EventFormat)` rows for a season."""
    return _get_schedule_rows(year)


def get_race_order_map(year: int) -> dict[str, int]:
    """Return each race's 1-based order in the season, testing excluded; empty if unknown."""
    try:
        schedule_rows = get_schedule_rows(year)
    except Exception as exc:
        logger.debug("Could not load schedule rows for %s: %s", year, exc)
        return {}
    race_order_map: dict[str, int] = {}
    race_index = 0
    for raw_race_name, raw_event_format in schedule_rows:
        race_name = str(raw_race_name).strip()
        event_format = str(raw_event_format).strip().lower()
        if not race_name or "testing" in race_name.lower() or "testing" in event_format:
            continue
        race_index += 1
        race_order_map.setdefault(race_name, race_index)
    return race_order_map


def get_fallback_schedule_rows(year: int) -> tuple[tuple[str, str], ...]:
    """Return local fallback schedule rows without importing FastF1."""
    return _load_fallback_schedule_rows(year)


def _find_event_format(year: int, race_name: str) -> str | None:
    """Look up one race's EventFormat, or ``None`` if it is missing."""
    race_name_lower = race_name.lower()
    for event_name, event_format in _get_schedule_rows(year):
        if event_name == race_name or event_name.lower() == race_name_lower:
            return event_format
    return None


def get_weekend_type(year: int, race_name: str) -> Literal["sprint", "conventional"]:
    """Resolve whether a race weekend is sprint or conventional."""
    event_format = _find_event_format(year, race_name)
    if event_format is None:
        refresh_schedule_cache()
        event_format = _find_event_format(year, race_name)

    if event_format is None:
        available_races = [event_name for event_name, _ in _get_schedule_rows(year)]
        raise ValueError(
            f"Race '{race_name}' not found in {year} schedule. Available races: {available_races}"
        )

    return "sprint" if "sprint" in event_format else "conventional"


def is_sprint_weekend(year: int, race_name: str) -> bool:
    """Return True for sprint weekends and raise when the race cannot be resolved."""
    return get_weekend_type(year, race_name) == "sprint"


def get_all_sprint_races(year: int) -> list[str]:
    """Return all sprint weekends in the season."""
    return [
        event_name
        for event_name, event_format in _get_schedule_rows(year)
        if "sprint" in event_format
    ]


def get_all_conventional_races(year: int) -> list[str]:
    """Return all non-sprint weekends in the season."""
    return [
        event_name
        for event_name, event_format in _get_schedule_rows(year)
        if "sprint" not in event_format
    ]
