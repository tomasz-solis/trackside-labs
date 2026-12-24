"""When a saved forecast was made. Kept outside the forecast code hash on purpose."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any


def is_reconstruction(prediction: dict[str, Any]) -> bool:
    """Return whether a saved forecast was rebuilt afterwards instead of made at the time.

    Same rule as ``SystematicLearningSystem._learning_skip_reason``; a test keeps them equal.
    """
    metadata = prediction.get("metadata")
    if not isinstance(metadata, dict):
        return False

    def _text(key: str) -> str:
        return str(metadata.get(key, "")).strip().lower()

    if (
        "checkpoint_reconstruction" in (_text("source"), _text("generated_by"))
        or _text("checkpoint_source") == "retrospective"
    ):
        return True
    try:
        made = datetime.fromisoformat(str(metadata["predicted_at"]))
        cutoff = datetime.fromisoformat(str(metadata["information_cutoff_at"]))
    except (KeyError, ValueError):
        return False
    if made.tzinfo is None:
        made = made.replace(tzinfo=UTC)
    if cutoff.tzinfo is None:
        cutoff = cutoff.replace(tzinfo=UTC)
    return made > cutoff
