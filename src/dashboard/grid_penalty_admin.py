"""Operator-only editor for post-qualifying grid penalties.

The stewards publish penalties on a Saturday night, hours before the race. Editing
``config/default.yaml`` would mean a commit and a redeploy at exactly the wrong time, so
penalties are written to the runtime artifact store from here instead and picked up by
the next precompute.

The dashboard is public, so this is hidden behind admin access: nothing renders unless
``admin_access_granted`` says yes. Two ways in:

- Sign-in (``st.login``, OpenID Connect): a verified email listed in ``TL_ADMIN_EMAILS``,
  signed in less than ``ADMIN_SESSION_SECONDS`` ago. The provider is set in the
  ``[auth]`` block of ``secrets.toml``.
- The old token: ``TL_ADMIN_TOKEN`` set on the service and matching the ``admin`` query
  parameter. It sits in the URL, so browser history and page trackers see it. Remove
  ``TL_ADMIN_TOKEN`` from the service once sign-in works, and this path closes.
"""

from __future__ import annotations

import logging
import os
import secrets
import time
from collections.abc import Mapping
from typing import Any

import streamlit as st

from src.utils.grid_penalties import load_configured_penalties, save_penalties

logger = logging.getLogger(__name__)

_TOKEN_ENV_VAR = "TL_ADMIN_TOKEN"
_EMAILS_ENV_VAR = "TL_ADMIN_EMAILS"
_QUERY_PARAM = "admin"
# A sign-in grants admin for this long. Streamlit's own login cookie lasts 30 days.
ADMIN_SESSION_SECONDS = 12 * 3600
# Allowed clock difference between the identity provider and this server.
_CLOCK_SKEW_SECONDS = 300
_DENIED_STATE_KEY = "_admin_access_denied_flagged"


def _provided_token(st_module: Any = st) -> str:
    """Read the admin token from the query string, tolerating list-valued params."""
    try:
        value = st_module.query_params.get(_QUERY_PARAM)
    except Exception as exc:  # noqa: BLE001 - a missing query API must not break the page
        logger.warning("Could not read query parameters: %s", exc)
        return ""
    if isinstance(value, list):
        value = value[0] if value else ""
    return str(value or "").strip()


def admin_query_requested(st_module: Any = st) -> bool:
    """Return whether the URL asks for the operator panel (``?admin``, with or without a value)."""
    try:
        return _QUERY_PARAM in st_module.query_params
    except Exception:  # noqa: BLE001 - a missing query API must not break the page
        return False


def signed_in_user(st_module: Any = st) -> Mapping[str, Any]:
    """Return the signed-in viewer's identity claims, or an empty mapping."""
    try:
        user = st_module.user
        return user if user.get("is_logged_in") else {}
    except Exception:  # noqa: BLE001 - sign-in not configured or not supported
        return {}


def sign_in_status(
    *,
    env: Mapping[str, str] | None = None,
    st_module: Any = st,
    now: float | None = None,
) -> str:
    """Return ``admin``, ``expired``, ``not_allowed`` or ``signed_out`` for this viewer.

    ``expired`` is an allowed admin whose sign-in is older than ``ADMIN_SESSION_SECONDS``,
    read from the ID token's ``iat`` claim. Anything unreadable fails closed.
    """
    user = signed_in_user(st_module)
    if not user:
        return "signed_out"
    raw = str((env if env is not None else os.environ).get(_EMAILS_ENV_VAR, ""))
    allowed = {email.strip().lower() for email in raw.split(",") if email.strip()}
    email = str(user.get("email") or "").strip().lower()
    if user.get("email_verified") is not True or email not in allowed:
        return "not_allowed"
    try:
        age = (time.time() if now is None else now) - float(user.get("iat") or 0)
    except (TypeError, ValueError):
        return "expired"
    return "admin" if -_CLOCK_SKEW_SECONDS <= age < ADMIN_SESSION_SECONDS else "expired"


def admin_access_granted(
    *,
    env: Mapping[str, str] | None = None,
    st_module: Any = st,
) -> bool:
    """Return whether this viewer may use the operator panel."""
    env = env if env is not None else os.environ
    status = sign_in_status(env=env, st_module=st_module)
    if status == "admin":
        return True
    provided = _provided_token(st_module)
    expected = str(env.get(_TOKEN_ENV_VAR, "")).strip()
    # Bytes, because compare_digest raises on a non-ASCII str and the value comes from the URL.
    if provided and expected and secrets.compare_digest(provided.encode(), expected.encode()):
        return True
    if status == "not_allowed":
        _flag_denied("sign_in_not_allowed", st_module)
    elif provided:
        _flag_denied("wrong_token", st_module)
    return False


def _flag_denied(reason: str, st_module: Any) -> None:
    """Log a refused admin attempt once per session, without the token or the email."""
    try:
        if st_module.session_state.get(_DENIED_STATE_KEY) == reason:
            return
        st_module.session_state[_DENIED_STATE_KEY] = reason
    except Exception:  # noqa: BLE001 - no session state outside a Streamlit run
        pass
    logger.warning("Admin access refused: %s", reason)
    from src.utils.operational_observability import record_counter

    # A counter, not an alert: alerts are shown to visitors under the forecast.
    record_counter("admin_access_denied", labels={"reason": reason})


def render_grid_penalty_editor(
    *,
    race_name: str,
    year: int,
    st_module: Any = st,
    env: Mapping[str, str] | None = None,
) -> None:
    """Render the penalty editor when the viewer holds the admin token."""
    if not admin_access_granted(env=env, st_module=st_module):
        return

    stored = load_configured_penalties(race_name=race_name, year=year)
    with st_module.expander(f"Grid penalties: {race_name}", expanded=not stored):
        if stored:
            st_module.caption(
                "Applied to the race grid: "
                + ", ".join(f"{driver} {penalty}" for driver, penalty in sorted(stored.items()))
            )
        else:
            st_module.caption("No penalties recorded for this race.")

        with st_module.form(f"grid_penalty_form_{year}_{race_name}"):
            driver = st_module.text_input(
                "Driver code",
                max_chars=4,
                help="Three-letter code as the timing feed spells it, for example ANT.",
            )
            penalty = st_module.text_input(
                "Penalty",
                help="Places dropped, or 'back' for a back-of-grid start, or 'pit' for a "
                "pit-lane start.",
            )
            submitted = st_module.form_submit_button("Save penalty")

        if submitted:
            _save(
                race_name=race_name,
                year=year,
                stored=stored,
                driver=driver,
                penalty=penalty,
                st_module=st_module,
            )

        if stored and st_module.button("Clear all penalties for this race"):
            _clear(race_name=race_name, year=year, st_module=st_module)


def _save(
    *,
    race_name: str,
    year: int,
    stored: dict[str, Any],
    driver: str,
    penalty: str,
    st_module: Any,
) -> None:
    """Persist one penalty, leaving the others in place."""
    code = str(driver).strip().upper()
    if not code or not str(penalty).strip():
        st_module.warning("Enter both a driver code and a penalty.")
        return

    updated = dict(stored)
    updated[code] = str(penalty).strip()
    try:
        save_penalties(
            race_name=race_name,
            year=year,
            penalties=updated,
            known_drivers=_race_drivers(year, race_name),
        )
    except (ValueError, RuntimeError) as exc:
        st_module.error(f"Could not save the penalty: {exc}")
        return

    st_module.success(f"Saved {code} {str(penalty).strip()} for {race_name}.")
    st_module.rerun()


def _race_drivers(year: int, race_name: str) -> set[str] | None:
    """The race's line-up as served from qualifying on; ``None`` when it cannot be read."""
    from src.utils.lineups import get_lineups

    try:
        lineups = get_lineups(year, race_name, checkpoint_session="Q")
    except Exception as exc:  # noqa: BLE001 - an unreadable line-up must not block a save
        logger.warning("Could not read the %s %s line-up: %s", year, race_name, exc)
        return None
    return {str(code).strip().upper() for drivers in lineups.values() for code in drivers}


def _clear(*, race_name: str, year: int, st_module: Any) -> None:
    """Remove every penalty recorded for one race."""
    try:
        save_penalties(race_name=race_name, year=year, penalties={})
    except (ValueError, RuntimeError) as exc:
        st_module.error(f"Could not clear the penalties: {exc}")
        return

    st_module.success(f"Cleared the penalties for {race_name}.")
    st_module.rerun()
