"""What the admin page shows and saves: the race, its penalties and stand-ins, runs and health.

No web code here. Every function blocks on the database or the Render API, so the server calls
them from a worker thread. Several run side by side, so everything they use is imported here: two
threads importing the same module for the first time can deadlock, and one read then comes back empty.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any, NamedTuple

import fastf1

import src.persistence.artifact_store  # noqa: F401 - the penalty and stand-in readers import it late
from src.persistence.runtime_state_store import RuntimeStateStore
from src.pipeline import render_ops
from src.pipeline.cache import get_artifact_versions
from src.pipeline.precomputed_predictions import (
    compute_artifact_hash,
    load_precompute_horizon_index,
)
from src.utils.driver_name_mapper import DriverNameMapper
from src.utils.driver_substitutions import load_configured_substitutions, save_substitutions
from src.utils.grid_penalties import load_configured_penalties, save_penalties
from src.utils.lineups import get_lineups, load_current_lineups
from src.utils.operational_observability import count_recent_events
from src.utils.season_calendar import season_schedule

logger = logging.getLogger(__name__)

_NAMES = {**DriverNameMapper.DRIVER_MAP, "CAM": "Câmara", "HUL": "Hülkenberg", "PER": "Pérez"}
_TEAMS = {
    "Red Bull Racing": "Red Bull",
    "RB": "Racing Bulls",
    "Haas F1 Team": "Haas",
    "Cadillac F1": "Cadillac",
}
_MOST_PLACES = 20
_WEEKEND_DAYS = 3
_LINEUP_SECONDS = 600
_lineups: dict[tuple[int, str, str], tuple[float, dict[str, list[str]]]] = {}
PENALTIES = [
    *[(str(n), f"{n} place{'' if n == 1 else 's'}") for n in range(1, _MOST_PLACES + 1)],
    ("back", "Back of the grid"),
    ("pit", "Pit lane start"),
]
_PENALTY_LABELS = dict(PENALTIES)
_MODELS = {
    "previous_event_order": "Last race repeated",
    "qualifying_laptime": "Lap times",
    "qualifying_ridge": "Ridge, now part of the live model",
    "recent_average": "Recent form",
    "recent_mix": "Half live, half recent form",
}
# The hourly job's schedule in render.yaml: minute 5, Thursday to Sunday, UTC.
_JOB_MINUTE, _JOB_DAYS = 5, {3, 4, 5, 6}
_JOB_GRACE = timedelta(minutes=20)
_MISSED_RUNS = 3  # This many missed in a row is a problem; fewer can be a late start.
_MANY_REFUSED = 10  # Refused sign-ins in a week. One or two are usually the owner's own.
_OK, _REVIEW, _PROBLEM = "ok", "review", "problem"
_WORDS = {_OK: "OK", _REVIEW: "Review", _PROBLEM: "Problem"}
# Render's words for how a run ended, in plain ones.
_CAUSES = {"oomKilled": "it ran out of memory", "nonZeroExit": "it stopped with an error"}


class Race(NamedTuple):
    """One race of the season."""

    name: str
    round: int
    day: date

    @property
    def short(self) -> str:
        """The name without "Grand Prix", for lists."""
        return self.name.removesuffix(" Grand Prix")


class Season(NamedTuple):
    """The season the page works on and its races still to come, the next one first.

    A race that has been run is left out: its entries are part of the record.
    """

    year: int
    races: list[Race]

    @property
    def next(self) -> Race:
        """The race the page opens with."""
        return self.races[0]

    def race(self, name: str) -> Race | None:
        """Return the race with this exact name, or None. Input from a browser goes through here."""
        return next((race for race in self.races if race.name == name), None)


class Changed(Exception):
    """Somebody saved this race's inputs after the page was opened."""


def driver_name(code: str) -> str:
    """The driver's surname, or the code when the name is not known."""
    return _NAMES.get(code, code)


def penalty_label(penalty: Any) -> str:
    """Say a stored penalty in words."""
    text = str(penalty).strip().lower()
    return _PENALTY_LABELS.get(text, f"{text} places")


def _races(year: int) -> list[Race]:
    schedule = season_schedule(year, fastf1.get_event_schedule)
    races = [
        Race(str(row["EventName"]).strip(), int(row["RoundNumber"]), row["EventDate"].date())
        for _, row in schedule.iterrows()
        if int(row["RoundNumber"] or 0) > 0 and "testing" not in str(row["EventName"]).lower()
    ]
    return sorted(races, key=lambda race: race.round)


def load_season(today: date | None = None) -> Season:
    """Return the season with the next race. After the last race that is next year's season.

    Raises ``RuntimeError`` when no calendar with a coming race can be read.
    """
    day = today or datetime.now(UTC).date()
    for year in (day.year, day.year + 1):
        try:
            races = _races(year)
        except Exception as exc:  # noqa: BLE001 - next year's calendar may not exist yet
            logger.warning("Could not read the %s calendar: %s", year, exc)
            continue
        ahead = [race for race in races if race.day >= day]
        if ahead:
            return Season(year, ahead)
    raise RuntimeError("No calendar with a coming race could be read.")


def _base_lineups(year: int) -> dict[str, list[str]]:
    return load_current_lineups(year=year) or {}


def _race_lineups(year: int, race: Race, swaps: Mapping[str, str]) -> dict[str, list[str]]:
    """The season's line-up with this race's stand-ins, and the entry list once there is one.

    Asking for an entry list loads up to five sessions. That waits until the race weekend, and
    the answer is kept for ten minutes. ``swaps`` are the saved stand-ins; new ones ask again.
    """
    key = (year, race.name, _seen(swaps))
    kept = _lineups.get(key)
    if kept and time.monotonic() - kept[0] < _LINEUP_SECONDS:
        return kept[1]
    weekend = (race.day - datetime.now(UTC).date()).days <= _WEEKEND_DAYS
    try:
        found = get_lineups(year, race.name, checkpoint_session="Q" if weekend else None)
    except Exception as exc:  # noqa: BLE001 - the season's line-up still lets the page work
        logger.warning("Could not read the %s %s line-up: %s", year, race.name, exc)
        return _base_lineups(year)
    _lineups[key] = (time.monotonic(), found)
    return found


def _by_name(codes: Sequence[str]) -> list[tuple[str, str]]:
    return sorted(((code, driver_name(code)) for code in codes), key=lambda pair: pair[1])


def _seen(saved: Mapping[str, Any]) -> str:
    """One line for what is saved, so a form can say what its page showed."""
    return ",".join(f"{key}:{value}" for key, value in sorted(saved.items()))


def race_inputs(year: int, race: Race) -> dict[str, Any]:
    """Return one race's line-up, penalties and stand-ins, ready for the page.

    Raises when the store cannot be read: "no penalties" would be a guess.
    """
    base = _base_lineups(year)
    penalties = load_configured_penalties(race_name=race.name, year=year, strict=True)
    swaps = load_configured_substitutions(race_name=race.name, year=year, strict=True)
    now = _race_lineups(year, race, swaps)

    teams = []
    for team, regular in base.items():
        seats = []
        for index, code in enumerate(now.get(team, regular)):
            usual = regular[index] if index < len(regular) else code
            seats.append(
                {
                    "name": driver_name(code),
                    "instead_of": driver_name(usual) if usual != code else "",
                    "penalty": penalty_label(penalties[code]) if code in penalties else "",
                }
            )
        teams.append({"name": _TEAMS.get(team, team), "seats": seats})

    regulars = [code for drivers in base.values() for code in drivers]
    racing = [code for drivers in now.values() for code in drivers]
    return {
        "teams": teams,
        "racing": _by_name(racing),
        "regulars": _by_name(regulars),
        "others": _by_name(sorted((set(_NAMES) | set(racing)) - set(regulars))),
        "penalties": [
            (code, driver_name(code), penalty_label(value))
            for code, value in sorted(penalties.items(), key=lambda item: driver_name(item[0]))
        ],
        "penalties_seen": _seen(penalties),
        "swaps": sorted(swaps.items()),
        "swaps_seen": _seen(swaps),
    }


def change_penalties(
    year: int, race: Race, *, seen: str, driver: str = "", penalty: str = "", clear: bool = False
) -> None:
    """Add or replace one penalty, remove it when ``penalty`` is empty, or clear them all.

    ``seen`` is what the page showed. When the store holds something else, or cannot be read,
    nothing is saved: the other penalties would be wiped.
    Raises ``ValueError`` for bad input and ``Changed`` for a stale page.
    """
    stored = load_configured_penalties(race_name=race.name, year=year, strict=True)
    if _seen(stored) != seen:
        raise Changed
    if clear:
        save_penalties(race_name=race.name, year=year, penalties={})
        return
    if not driver:
        raise ValueError("Choose a driver.")
    if not penalty:
        if driver not in stored:
            raise ValueError("That driver has no penalty for this race.")
        left = {code: value for code, value in stored.items() if code != driver}
        save_penalties(race_name=race.name, year=year, penalties=left)
        return
    if penalty not in _PENALTY_LABELS:
        raise ValueError("Choose a penalty from the list.")
    swaps = load_configured_substitutions(race_name=race.name, year=year, strict=True)
    racing = {code for drivers in _race_lineups(year, race, swaps).values() for code in drivers}
    if driver not in racing:
        raise ValueError("That driver is not racing this weekend.")
    save_penalties(race_name=race.name, year=year, penalties={**stored, driver: penalty})


def change_stand_ins(
    year: int, race: Race, *, seen: str, pairs: Sequence[tuple[str, str]], other: str = ""
) -> None:
    """Replace this race's stand-ins with ``pairs`` of who is out and who drives.

    ``other`` is the code of a driver the page's list does not have; a pair names them "other".
    Rows with neither are skipped. Raises ``ValueError`` for bad input and ``Changed`` for a stale
    page.
    """
    swaps: dict[str, str] = {}
    for out, into in pairs:
        out, into = out.strip().upper(), into.strip().upper()
        if not out and not into:
            continue
        if into == "OTHER":
            into = other.strip().upper()
            if not re.fullmatch(r"[A-Z]{3}", into):
                raise ValueError("Enter the three-letter code of the other driver.")
        if not out or not into:
            raise ValueError("Each row needs both: who is out, and who drives instead.")
        if out in swaps:
            raise ValueError(f"{driver_name(out)} is out in two rows. Keep one of them.")
        swaps[out] = into
    if _seen(load_configured_substitutions(race_name=race.name, year=year, strict=True)) != seen:
        raise Changed

    regulars = {code for drivers in _base_lineups(year).values() for code in drivers}
    seated = [swaps.get(code, code) for code in regulars]
    twice = sorted({driver_name(code) for code in seated if seated.count(code) > 1})
    if twice:
        raise ValueError(
            f"{twice[0]} would drive two cars. Add a row for who takes that driver's usual seat."
        )
    save_substitutions(race_name=race.name, year=year, substitutions=swaps)


def _stamp(text: Any) -> datetime | None:
    try:
        moment = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


def _said(moment: datetime | None) -> str:
    if moment is None:
        return "at an unknown time"
    moment = moment.astimezone(UTC)
    return f"{moment.day} {moment:%B}, {moment:%H:%M} UTC"


def health(year: int) -> dict[str, Any]:
    """Return which races have a forecast that matches the saved data and the live code."""
    result: dict[str, Any] = {"state": "unknown", "races": [], "made": "", "refused": None}
    result["refused"] = count_recent_events("admin_access_denied", days=7)
    try:
        saved = load_precompute_horizon_index(
            year=year, artifact_hash=compute_artifact_hash(get_artifact_versions(year))
        )
    except Exception as exc:  # noqa: BLE001 - the page must open when the store does not answer
        logger.warning("Could not read the forecast status for %s: %s", year, exc)
        return result
    if not saved:
        result["state"] = "outdated"
        return result
    ready = saved.get("ready_races") or []
    expected = saved.get("expected_targets") or ready
    result["races"] = [(str(race), race in ready) for race in expected]
    result["made"] = _said(_stamp(saved.get("updated_at")))
    result["state"] = "ready" if all(done for _, done in result["races"]) else "partial"
    return result


def model_scores(year: int) -> dict[str, Any]:
    """Return how the other models score, for this season or, before its first result, the last.

    The hourly run saves the table (``src/pipeline/contender_scores.py``).
    """
    result: dict[str, Any] = {"known": False, "year": year, "last_race": "", "sessions": []}
    try:
        store = RuntimeStateStore()
        tables = [store.get_record("contender_scores", str(one)) for one in (year, year - 1)]
    except Exception as exc:  # noqa: BLE001 - the page must open when the store does not answer
        logger.warning("Could not read the model scores for %s: %s", year, exc)
        return result
    result["known"] = True
    table = next((one for one in tables if one and one.get("rows")), None)
    if table is None:
        return result
    for session in ("Qualifying", "Race"):
        rows = [
            {
                **row,
                "name": _MODELS.get(row["model"], row["model"]),
                "gap": _gap(row["difference"]),
                "light": _model_light(row),
            }
            for row in table["rows"]
            if row["session"] == session
        ]
        result["sessions"].append((session, rows))
    return {**result, "year": table["year"], "last_race": table["last_race"]}


def _model_light(row: Mapping[str, Any]) -> str:
    """Return the state of the live model against one other: is there something to decide?

    Only a lead beyond chance counts. Losing to "last race repeated" is a problem, because that
    model knows nothing but the previous result.
    """
    if not str(row["verdict"]).startswith(("Passes the rule", "No pass")):
        return _OK
    return _PROBLEM if row["model"] == "previous_event_order" else _REVIEW


def _gap(places: float) -> str:
    """Say a difference to the live model in words: "0.12 closer"."""
    if abs(places) < 0.005:
        return "Level"
    return f"{abs(places):.2f} {'closer' if places < 0 else 'further off'}"


def runs(env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Return the last updates, newest first, and whether one is running now."""
    rows, error = render_ops.precompute_run_events(env, limit=10)
    if error:
        logger.warning("Could not read the update runs: %s", error)
        return {"known": False, "running": False, "failed": False, "last": None, "rows": []}
    listed: list[dict[str, str]] = []
    ended: dict[str, str] | None = None
    for row in rows:  # Newest first, so an end comes before its start.
        if row["type"].endswith("ended"):
            if ended:
                listed.append(ended)
            words = row["outcome"].split(", ")
            good = words[0].lower().startswith("succe")
            cause = next((text for key, text in _CAUSES.items() if key in words), "")
            result = "Finished" if good else ("Failed" + (f": {cause}" if cause else ""))
            ended = {"when": _said(_stamp(row["timestamp"])), "result": result, "took": ""}
            ended["at"] = row["timestamp"]
        elif row["type"].endswith("started"):
            if ended is None:
                now_running = not listed
                listed.append(
                    {
                        "when": _said(_stamp(row["timestamp"])),
                        "result": "Running" if now_running else "Stopped",
                        "took": "",
                    }
                )
                continue
            start, end = _stamp(row["timestamp"]), _stamp(ended.pop("at"))
            if start and end:
                minutes = max(1, round((end - start).total_seconds() / 60))
                ended["took"] = f"{minutes} min"
            ended["when"] = _said(start)
            listed.append(ended)
            ended = None
    if ended:
        listed.append(ended)
    return {
        "known": True,
        "running": bool(listed) and listed[0]["result"] == "Running",
        "failed": bool(listed) and listed[0]["result"].startswith("Failed"),
        "last": _stamp(rows[0]["timestamp"]) if rows else None,
        "rows": [{**row, "light": _run_light(row["result"])} for row in listed[:5]],
    }


def _run_light(result: str) -> str:
    if result.startswith("Failed"):
        return _PROBLEM
    return _REVIEW if result == "Stopped" else _OK


def _missed_runs(last: datetime, now: datetime) -> int:
    """Count the scheduled starts since ``last``, the newest sign of the job, up to the limit."""
    slot = now.astimezone(UTC).replace(minute=_JOB_MINUTE, second=0, microsecond=0)
    missed = 0
    while slot > last and missed < _MISSED_RUNS:
        if slot.weekday() in _JOB_DAYS and now - slot >= _JOB_GRACE:
            missed += 1
        slot -= timedelta(hours=1)
    return missed


def _forecast_light(health: Mapping[str, Any]) -> tuple[str, str]:
    if health["state"] == "ready":
        return _OK, "Every forecast uses what is saved here."
    if health["state"] == "outdated":
        return _REVIEW, "Something changed since the last update."
    if health["state"] == "partial":
        missing = sum(not done for _, done in health["races"])
        return _REVIEW, f"Missing for {missing} of {len(health['races'])} races."
    return _REVIEW, "The status could not be read."


def _job_light(runs: Mapping[str, Any], now: datetime) -> tuple[str, str]:
    if not runs["known"]:
        return _REVIEW, "The list of updates could not be read."
    if runs["failed"]:
        return _PROBLEM, "The last update failed."
    if runs["last"] is None:
        return _REVIEW, "No updates yet."
    missed = _missed_runs(runs["last"], now)
    if missed >= _MISSED_RUNS:
        return _PROBLEM, f"The last {_MISSED_RUNS} or more hourly updates did not start."
    if missed:
        return _REVIEW, "The latest hourly update did not start on time."
    if runs["running"]:
        return _OK, "An update is running now."
    if any(row["light"] != _OK for row in runs["rows"]):
        return _REVIEW, "The last one finished, an earlier one did not."
    return _OK, "The last one finished."


def _sign_in_light(refused: int | None) -> tuple[str, str]:
    if refused is None:
        return _REVIEW, "Refused sign-ins could not be counted."
    if not refused:
        return _OK, "None refused in the last 7 days."
    return (
        _PROBLEM if refused >= _MANY_REFUSED else _REVIEW,
        f"{refused} refused in the last 7 days.",
    )


def _scores_light(scores: Mapping[str, Any]) -> tuple[str, str]:
    if not scores["known"]:
        return _REVIEW, "The scores could not be read."
    rows = [row for _, listed in scores["sessions"] for row in listed]
    if any(row["light"] == _PROBLEM for row in rows):
        return _PROBLEM, "Repeating the last race beats the live model."
    better = sorted({row["name"] for row in rows if row["light"] == _REVIEW})
    if better:
        return _REVIEW, f"Closer than the live model: {', '.join(better)}."
    return _OK, "No other model has earned a swap."


def lights(
    health: Mapping[str, Any],
    runs: Mapping[str, Any],
    scores: Mapping[str, Any],
    now: datetime | None = None,
) -> list[dict[str, str]]:
    """Return the page's four checks, each OK, to review or a problem, with the reason in words.

    What could not be read is never OK.
    """
    checks = [
        ("Forecasts", _forecast_light(health)),
        ("Hourly updates", _job_light(runs, now or datetime.now(UTC))),
        ("Sign-ins", _sign_in_light(health["refused"])),
        ("Live model", _scores_light(scores)),
    ]
    return [
        {"name": name, "light": light, "word": _WORDS[light], "text": text}
        for name, (light, text) in checks
    ]


def start_update(env: Mapping[str, str] | None = None) -> bool:
    """Start the job that rebuilds the forecasts and the public site. True when it started."""
    started, message = render_ops.trigger_precompute_run(env)
    if not started:
        logger.warning("The update did not start: %s", message)
    return started
