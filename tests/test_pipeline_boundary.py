"""The cron, the replay and src/pipeline import nothing from the Streamlit dashboard package."""

from pathlib import Path

import pytest

from src.pipeline.cache import _imported_src_modules, _module_file

_ENTRY_POINTS = (
    "scripts/warmup_precompute.py",
    "scripts/replay_historical_checkpoints.py",
    "scripts/compare_replay_arms.py",
    "scripts/reconstruct_checkpoint_prediction.py",
    *sorted(path.as_posix() for path in Path("src/pipeline").glob("*.py")),
)


def _reached_files(entry: str) -> set[str]:
    """Return every src file one entry reaches by import, package inits included."""
    seen: set[str] = set()
    pending = [entry]
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        for module in _imported_src_modules(path):
            parts = module.split(".")
            for depth in range(1, len(parts) + 1):
                module_file = _module_file(".".join(parts[:depth]))
                if module_file is not None and module_file not in seen:
                    pending.append(module_file)
    return seen


def _dashboard_files(entry: str) -> list[str]:
    return sorted(f for f in _reached_files(entry) if f.startswith("src/dashboard/"))


@pytest.mark.parametrize("entry", _ENTRY_POINTS)
def test_entry_point_imports_no_dashboard_module(entry: str) -> None:
    assert _dashboard_files(entry) == []


def test_walker_finds_dashboard_imports_from_the_app() -> None:
    assert "src/dashboard/pages.py" in _dashboard_files("app.py")
