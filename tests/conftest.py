"""
Shared test fixtures and configuration.
"""

import os
import socket
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import fastf1.req as fastf1_req
import pandas as pd
import pytest

from src.models.bayesian import DriverPrior
from src.utils import fp_blending

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_DRIVER_CHARACTERISTICS_2026 = (
    _REPO_ROOT
    / "data"
    / "processed"
    / "driver_characteristics"
    / "2026_driver_characteristics.json"
)


def pytest_addoption(parser):
    """Register repo-local pytest options used by regression tests."""
    parser.addoption(
        "--update-golden",
        "--update-golden-files",
        action="store_true",
        default=False,
        help="Refresh golden regression fixtures instead of asserting current output.",
    )


class TestPatcher:
    """Small patch helper backed by unittest.mock for test-only replacements."""

    _UNSET = object()

    def __init__(self) -> None:
        self._stack = ExitStack()

    def setattr(self, target, name=_UNSET, value=_UNSET) -> None:
        """
        Patch attributes in two supported forms:
        - setattr(obj, "attr_name", replacement)
        - setattr("dotted.path.to.symbol", replacement)
        """
        if value is self._UNSET:
            if name is self._UNSET:
                raise TypeError("setattr expected replacement value")
            self._stack.enter_context(patch(target, new=name))
            return
        if name is self._UNSET:
            raise TypeError("setattr expected attribute name for object target")
        self._stack.enter_context(patch.object(target, name, new=value))

    def chdir(self, path: Path) -> None:
        previous_cwd = Path.cwd()
        os.chdir(path)
        self._stack.callback(os.chdir, previous_cwd)

    def close(self) -> None:
        self._stack.close()


@pytest.fixture
def patcher():
    helper = TestPatcher()
    try:
        yield helper
    finally:
        helper.close()


@pytest.fixture(autouse=True)
def default_file_only_storage(monkeypatch):
    """Run tests in file-only mode unless a test explicitly overrides persistence behavior."""
    monkeypatch.setenv("USE_DB_STORAGE", "file_only")


@pytest.fixture(autouse=True)
def no_team_race_pace_refresh(request, monkeypatch):
    """Stop warmup tests from loading FastF1 laps and writing committed pace or mapping files.

    Mark a test ``real_team_race_pace`` to run the real warmup stage.
    """
    if request.node.get_closest_marker("real_team_race_pace"):
        return
    monkeypatch.setattr(
        "src.pipeline.warmup._stage_refresh_team_race_pace", lambda ctx: None, raising=False
    )
    monkeypatch.setattr(
        "src.pipeline.warmup._stage_refresh_team_strength_mapping",
        lambda ctx: None,
        raising=False,
    )
    monkeypatch.setattr(
        "src.pipeline.warmup._stage_refresh_car_track_traits", lambda ctx: None, raising=False
    )
    monkeypatch.setattr("src.pipeline.warmup._stage_measure_testing", lambda ctx: None)


@pytest.fixture(autouse=True)
def allow_a_small_field(request, monkeypatch):
    """Let warmup tests use a few cars. Mark a test ``full_field`` to keep the real minimum."""
    if not request.node.get_closest_marker("full_field"):
        monkeypatch.setattr("src.pipeline.warmup._SMALLEST_FIELD", 0)


_LOCAL_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
_REAL_CONNECT = socket.socket.connect
_REAL_FASTF1_SPACING = fastf1_req._MinIntervalLimitDelay.limit


def _refuse_remote(sock, address):
    host = address[0] if isinstance(address, tuple) else address
    if host not in _LOCAL_HOSTS:
        raise ConnectionRefusedError(f"tests run offline: refused {address!r}")
    return _REAL_CONNECT(sock, address)


@pytest.fixture(autouse=True, scope="session")
def offline_network(tmp_path_factory):
    """Refuse outbound connections, so every test sees what an offline run sees.

    FastF1 schedule and session loads reached Ergast, GitHub and F1 live timing on every
    run, and a stalled read with no timeout hung the suite for hours. Code under test
    already falls back when a source is unreachable. Session scope also covers module
    fixtures, which set up before any function fixture. OpenF1 tests stub the HTTP call.

    FastF1's per-user cache is replaced by an empty one. A developer's cache answered
    schedule reads that fail on CI, so tests passed locally and failed there.
    """
    from src.data import openf1

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(socket.socket, "connect", _refuse_remote)
        mp.setenv(openf1.DISABLE_ENV, "1")
        mp.setenv("FASTF1_CACHE", str(tmp_path_factory.mktemp("fastf1_cache")))
        # Refused fetches would still wait: FastF1 spaces requests 0.25 s apart, and the
        # practice loader retries after 1 s and 2 s. Offline that is minutes per run.
        mp.setattr(fastf1_req._MinIntervalLimitDelay, "limit", lambda self: None)
        mp.setattr(fp_blending, "time", SimpleNamespace(time=time.time, sleep=lambda _s: None))
        yield


@pytest.fixture
def stored_calendar_2026(monkeypatch):
    """Serve FastF1's final 2026 calendar from a file, for tests that need race order.

    Offline, the code falls back to the track file, which has no calendar order.
    """
    import fastf1

    from src.utils.weekend import refresh_schedule_cache

    calendar = pd.read_csv(_REPO_ROOT / "tests" / "fixtures" / "fastf1_schedule_2026.csv")
    real_get_event_schedule = fastf1.get_event_schedule

    def _get_event_schedule(year, **kwargs):
        return calendar if int(year) == 2026 else real_get_event_schedule(year, **kwargs)

    monkeypatch.setattr(fastf1, "get_event_schedule", _get_event_schedule)
    refresh_schedule_cache()
    yield
    refresh_schedule_cache()


@pytest.fixture(autouse=True)
def live_fastf1_network(request, monkeypatch):
    """Give tests marked ``live_fastf1`` the network, with FastF1's spacing and backoff."""
    if request.node.get_closest_marker("live_fastf1"):
        monkeypatch.setattr(socket.socket, "connect", _REAL_CONNECT)
        monkeypatch.setattr(fastf1_req._MinIntervalLimitDelay, "limit", _REAL_FASTF1_SPACING)
        monkeypatch.setattr(fp_blending, "time", time)


@pytest.fixture(autouse=True)
def forget_missing_calendars():
    """Stop one test's failed FastF1 calendar from deciding which calendar the next one gets."""
    from src.utils import season_calendar

    season_calendar._missing_since.clear()


@pytest.fixture(autouse=True)
def clear_openf1_cache():
    """Stop OpenF1 responses cached by one test from leaking into the next."""
    from src.data import openf1

    openf1.clear_cache()


@pytest.fixture(autouse=True)
def reset_fp_blending_circuit_breaker():
    """Prevent FastF1 circuit-breaker state from leaking between tests."""
    from src.utils import fastf1_resilience
    from src.utils.fp_blending import _circuit_breaker

    _circuit_breaker.reset()
    fastf1_resilience._circuit_state.clear()
    yield
    _circuit_breaker.reset()
    fastf1_resilience._circuit_state.clear()


@pytest.fixture(scope="session")
def repo_driver_characteristics_2026_baseline() -> bytes | None:
    """Cache the tracked 2026 driver characteristics bytes for test isolation.

    Storing the raw bytes preserves exact file formatting, including whether
    the tracked JSON ends with a trailing newline.
    """
    if not _REPO_DRIVER_CHARACTERISTICS_2026.exists():
        return None
    return _REPO_DRIVER_CHARACTERISTICS_2026.read_bytes()


@pytest.fixture(autouse=True)
def restore_repo_driver_characteristics_2026(repo_driver_characteristics_2026_baseline):
    """Restore the tracked 2026 driver file after tests that write fallback payloads.

    Some updater tests exercise code paths that persist a season-scoped fallback
    file relative to the repo root. Restoring the tracked file after each test
    prevents later tests from inheriting mutated driver form data based only on
    execution order.
    """
    yield

    if repo_driver_characteristics_2026_baseline is None:
        return
    if not _REPO_DRIVER_CHARACTERISTICS_2026.exists():
        return

    current_bytes = _REPO_DRIVER_CHARACTERISTICS_2026.read_bytes()
    if current_bytes != repo_driver_characteristics_2026_baseline:
        _REPO_DRIVER_CHARACTERISTICS_2026.write_bytes(
            repo_driver_characteristics_2026_baseline,
        )


@pytest.fixture
def sample_priors():
    """Standard set of driver priors for testing."""
    return {
        "1": DriverPrior(
            driver_number="1",
            driver_code="VER",
            team="Red Bull Racing",
            team_tier="top",
            mu=18.0,
            sigma=2.0,
        ),
        "4": DriverPrior(
            driver_number="4",
            driver_code="NOR",
            team="McLaren",
            team_tier="top",
            mu=17.0,
            sigma=2.5,
        ),
        "44": DriverPrior(
            driver_number="44",
            driver_code="HAM",
            team="Ferrari",
            team_tier="top",
            mu=17.5,
            sigma=2.2,
        ),
        "77": DriverPrior(
            driver_number="77",
            driver_code="BOT",
            team="Cadillac",
            team_tier="backmarker",
            mu=10.0,
            sigma=3.0,
        ),
    }


@pytest.fixture
def mock_driver_chars():
    """Mock driver characteristics data."""
    return {
        "VER": {
            "racecraft": {"skill_score": 0.95},
            "consistency": {"score": 0.90, "error_rate_wet": 0.05},
            "tire_management": {"degradation_factor": 0.3},
        },
        "NOR": {
            "racecraft": {"skill_score": 0.85},
            "consistency": {"score": 0.80, "error_rate_wet": 0.15},
            "tire_management": {"degradation_factor": 0.5},
        },
        "HAM": {
            "racecraft": {"skill_score": 0.90},
            "consistency": {"score": 0.85, "error_rate_wet": 0.10},
            "tire_management": {"degradation_factor": 0.4},
        },
        "BOT": {
            "racecraft": {"skill_score": 0.70},
            "consistency": {"score": 0.75, "error_rate_wet": 0.25},
            "tire_management": {"degradation_factor": 0.6},
        },
    }


@pytest.fixture
def mock_qualifying_grid():
    """Mock qualifying grid."""
    return [
        {"driver": "VER", "team": "Red Bull Racing", "position": 1},
        {"driver": "NOR", "team": "McLaren", "position": 2},
        {"driver": "HAM", "team": "Ferrari", "position": 3},
        {"driver": "BOT", "team": "Cadillac", "position": 10},
    ]


@pytest.fixture
def mock_track_data():
    """Mock track characteristics."""
    return {
        "Bahrain Grand Prix": {
            "pit_stop_loss": 22.0,
            "safety_car_prob": 0.3,
            "overtaking_difficulty": 0.4,
            "type": "permanent",
        },
        "Monaco Grand Prix": {
            "pit_stop_loss": 25.0,
            "safety_car_prob": 0.7,
            "overtaking_difficulty": 0.9,
            "type": "street",
        },
    }


@pytest.fixture
def temp_data_dir(tmp_path):
    """Create temporary data directory structure."""
    data_dir = tmp_path / "data"
    processed = data_dir / "processed"
    processed.mkdir(parents=True)

    # Create minimal required files
    (processed / "driver_characteristics.json").write_text('{"drivers": {}}')
    (processed / "track_characteristics.json").write_text('{"tracks": {}}')

    return data_dir


@pytest.fixture
def update_golden_files(request):
    """Return whether the current pytest run should rewrite golden fixtures."""
    return bool(request.config.getoption("--update-golden"))
