"""Server settings that keep error details, secrets and cross-site requests in check."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_streamlit_hides_errors_and_keeps_cross_site_protection_on() -> None:
    config = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))

    assert config["client"]["showErrorDetails"] == "none"
    assert config.get("server", {}).get("enableCORS", True) is True
    assert config.get("server", {}).get("enableXsrfProtection", True) is True
    assert config.get("server", {}).get("enableStaticServing", False) is False
    assert ".streamlit/secrets.toml" in config["secrets"]["files"]


def test_the_local_secrets_file_is_never_tracked() -> None:
    ignored = (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()

    assert ".streamlit/secrets.toml" in ignored
    assert ".env.local" in ignored
