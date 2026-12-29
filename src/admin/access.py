"""Who may use the admin page: settings, the two locks and request limits.

First lock: Cloudflare Access. It signs every request it lets through, and ``access_claims``
checks that signature, so a request that went around Access is refused. Second lock: a Google
sign-in whose verified email is in ``TL_ADMIN_EMAILS``. Both are checked on every request.

Nothing here falls back to open. A missing setting stops the server at start.
"""

from __future__ import annotations

import os
import time
import tomllib
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlparse

import jwt

SECRET_FILES = (Path(".streamlit/secrets.toml"), Path("/etc/secrets/secrets.toml"))
SESSION_DAYS = 0.5
_GOOGLE_ISSUER = "https://accounts.google.com"
_GOOGLE_KEYS = "https://www.googleapis.com/oauth2/v3/certs"
_LOCAL_HOSTS = {"localhost", "127.0.0.1"}
_MIN_COOKIE_SECRET = 32


class SettingsError(RuntimeError):
    """A setting the server cannot run without is missing or unusable."""


class Settings(NamedTuple):
    """Everything the server needs to decide who may enter. Never log or print it."""

    redirect_uri: str
    client_id: str
    client_secret: str
    cookie_secret: str
    emails: frozenset[str]
    access_team: str
    access_audience: str

    @property
    def host(self) -> str:
        """The one address the page answers on, with its port if it has one."""
        return urlparse(self.redirect_uri).netloc.lower()

    @property
    def local(self) -> bool:
        """True on a developer's own machine, where there is no Cloudflare in front."""
        return urlparse(self.redirect_uri).hostname in _LOCAL_HOSTS

    @property
    def secure(self) -> bool:
        """True when the page is served over HTTPS."""
        return self.redirect_uri.startswith("https://")


def _read_auth(files: Sequence[Path]) -> dict[str, Any]:
    for path in files:
        if path.exists():
            with path.open("rb") as handle:
                found = tomllib.load(handle).get("auth", {})
            return found if isinstance(found, dict) else {}
    return {}


def load_settings(
    env: Mapping[str, str] | None = None, files: Sequence[Path] = SECRET_FILES
) -> Settings:
    """Read the settings, or raise ``SettingsError`` naming what is missing, never a value."""
    source = os.environ if env is None else env
    auth = _read_auth(files)
    settings = Settings(
        redirect_uri=str(auth.get("redirect_uri", "")).strip(),
        client_id=str(auth.get("client_id", "")).strip(),
        client_secret=str(auth.get("client_secret", "")).strip(),
        cookie_secret=str(auth.get("cookie_secret", "")).strip(),
        emails=frozenset(
            email.strip().lower()
            for email in str(source.get("TL_ADMIN_EMAILS", "")).split(",")
            if email.strip()
        ),
        access_team=str(source.get("TL_ACCESS_TEAM", "")).strip().lower(),
        access_audience=str(source.get("TL_ACCESS_AUD", "")).strip(),
    )
    names = {
        "redirect_uri": "[auth] redirect_uri",
        "client_id": "[auth] client_id",
        "client_secret": "[auth] client_secret",
        "cookie_secret": "[auth] cookie_secret",
        "emails": "TL_ADMIN_EMAILS",
    }
    if not settings.local:
        names |= {"access_team": "TL_ACCESS_TEAM", "access_audience": "TL_ACCESS_AUD"}
    missing = [name for field, name in names.items() if not getattr(settings, field)]
    if missing:
        raise SettingsError(f"The admin page cannot start. Not set: {', '.join(missing)}.")
    if not settings.local and not settings.secure:
        raise SettingsError("The admin page cannot start. [auth] redirect_uri must be https.")
    if len(settings.cookie_secret) < _MIN_COOKIE_SECRET:
        raise SettingsError(
            f"The admin page cannot start. [auth] cookie_secret needs {_MIN_COOKIE_SECRET} "
            "characters or more."
        )
    return settings


class TokenCheck:
    """Checks tokens signed by one issuer for one audience."""

    def __init__(self, *, issuer: str, keys_url: str, audience: str) -> None:
        """Set who must have signed the token and whom it must be for."""
        self._issuer = issuer
        self._audience = audience
        self._keys = jwt.PyJWKClient(keys_url, timeout=10)

    def claims(self, token: str) -> dict[str, Any]:
        """Return the claims of a valid token. Raises ``jwt.PyJWTError`` for any other."""
        key = self._keys.get_signing_key_from_jwt(token).key
        return jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=self._audience,
            issuer=self._issuer,
            leeway=60,
            options={"require": ["exp", "iat", "aud", "iss"]},
        )


def google_check(settings: Settings) -> TokenCheck:
    """The check for the token Google returns after a sign-in."""
    return TokenCheck(issuer=_GOOGLE_ISSUER, keys_url=_GOOGLE_KEYS, audience=settings.client_id)


def cloudflare_check(settings: Settings) -> TokenCheck | None:
    """The check for the token Cloudflare Access adds, or None on a developer's machine."""
    if settings.local:
        return None
    issuer = f"https://{settings.access_team}.cloudflareaccess.com"
    return TokenCheck(
        issuer=issuer,
        keys_url=f"{issuer}/cdn-cgi/access/certs",
        audience=settings.access_audience,
    )


def refusal(claims: Mapping[str, Any], *, nonce: str, emails: frozenset[str]) -> str | None:
    """Return why a Google sign-in is refused, or None when it is allowed."""
    if not nonce or claims.get("nonce") != nonce:
        return "nonce"
    if claims.get("email_verified") is not True:
        return "email_unverified"
    if str(claims.get("email") or "").strip().lower() not in emails:
        return "email_not_listed"
    return None


class Limit:
    """Allows ``count`` calls in any ``seconds``, for this process."""

    def __init__(self, count: int, seconds: float) -> None:
        """Set how many calls fit in the window."""
        self._count = count
        self._seconds = seconds
        self._calls: deque[float] = deque()

    def allow(self, now: float | None = None) -> bool:
        """Return whether one more call fits, and count it if so."""
        moment = time.monotonic() if now is None else now
        while self._calls and moment - self._calls[0] >= self._seconds:
            self._calls.popleft()
        if len(self._calls) >= self._count:
            return False
        self._calls.append(moment)
        return True
