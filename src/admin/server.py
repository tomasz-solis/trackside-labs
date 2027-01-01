"""The admin web server. Start it with ``python -m src.admin.server``.

It answers on one address only, behind the two locks in ``access``. Pages are plain HTML forms
without scripts. Every change is a POST with a form token, and is checked here, not in the browser.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any

import jwt
import tornado.auth
import tornado.httpserver
import tornado.web

from src.admin import access, panel

logger = logging.getLogger(__name__)

_HERE = Path(__file__).resolve().parent
_SITE = _HERE.parents[1] / "site" / "app"
# The look comes from the public site's own stylesheet, so the two cannot drift apart.
_FILES = {
    "site.css": (_SITE / "globals.css", "text/css; charset=utf-8"),
    "admin.css": (_HERE / "static" / "admin.css", "text/css; charset=utf-8"),
    "icon.svg": (_SITE / "icon.svg", "image/svg+xml"),
    **{
        f"{name}.woff2": (_HERE / "static" / f"{name}.woff2", "font/woff2")
        for name in ("sofia-sans", "sofia-sans-condensed", "sofia-sans-extra-condensed")
    },
}
_SESSION, _SIGN_IN = "tl_admin", "tl_sign_in"
_SIGN_IN_MINUTES = 10
_SEASON_SECONDS = 3600
_DONE = {
    "penalty": "Penalty saved. Update the forecasts to use it.",
    "removed": "Penalty removed. Update the forecasts to use the change.",
    "stand-ins": "Stand-in drivers saved. Update the forecasts to use them.",
    "update": "Update started. It takes about 6 minutes, then the public site follows.",
}
_STALE = (
    "Nothing was saved, because this race's entries changed after the page was opened. "
    "Check them below and try again."
)


class Page(tornado.web.RequestHandler):
    """Headers, address check, both locks and error pages for every request."""

    needs_sign_in = True

    def set_default_headers(self) -> None:
        """Set the security headers. The page has no scripts, so none may run."""
        self.clear_header("Server")
        self.set_header(
            "Content-Security-Policy",
            "default-src 'none'; style-src 'self'; font-src 'self'; img-src 'self'; "
            "form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
        )
        self.set_header("X-Frame-Options", "DENY")
        self.set_header("X-Content-Type-Options", "nosniff")
        self.set_header("Referrer-Policy", "same-origin")
        self.set_header("Cache-Control", "no-store")
        self.set_header("X-Robots-Tag", "noindex, nofollow")
        if self.app.settings_.secure:
            self.set_header("Strict-Transport-Security", "max-age=31536000")

    @property
    def app(self) -> Admin:
        """The application, with its own type."""
        assert isinstance(self.application, Admin)
        return self.application

    async def prepare(self) -> None:
        """Refuse a wrong address, then a request Cloudflare did not sign, then a visitor."""
        if self.request.host.lower() != self.app.settings_.host:
            raise tornado.web.HTTPError(404)
        if self.app.cloudflare is not None:
            token = self.request.headers.get("Cf-Access-Jwt-Assertion", "")
            try:
                claims = await asyncio.to_thread(self.app.cloudflare.claims, token)
            except jwt.PyJWTError as exc:
                logger.warning("Refused a request without a valid Access token: %s", type(exc))
                raise tornado.web.HTTPError(403) from exc
            if str(claims.get("email") or "").strip().lower() not in self.app.settings_.emails:
                raise tornado.web.HTTPError(403)
        if self.needs_sign_in and not self.signed_in():
            if self.request.method == "GET":
                self.message("Sign in", "The admin page is for the site's owner.", sign_in=True)
            else:
                raise tornado.web.HTTPError(401)

    def signed_in(self) -> bool:
        """True for a sign-in under 12 hours old whose email is still on the list."""
        cookie = self.get_signed_cookie(_SESSION, max_age_days=access.SESSION_DAYS)
        return cookie is not None and cookie.decode("utf-8") in self.app.settings_.emails

    def keep(self, name: str, value: str, days: float) -> None:
        """Store a signed cookie that scripts cannot read."""
        self.set_signed_cookie(
            name,
            value,
            expires_days=days,
            httponly=True,
            secure=self.app.settings_.secure,
            samesite="Lax",
        )

    def message(self, title: str, text: str, *, sign_in: bool = False) -> None:
        """Finish with a page that holds one message."""
        self.finish(self.render_string("message.html", title=title, text=text, sign_in=sign_in))

    def write_error(self, status_code: int, **kwargs: Any) -> None:
        """Show a plain error page, without details."""
        title, text = {
            401: ("Signed out", "The sign-in has ended, so nothing was saved. Sign in again."),
            403: (
                "Not allowed",
                "This request could not be verified. Go back to the start and try again.",
            ),
            404: ("Page not found", "There is nothing at this address."),
            429: ("Too many tries", "Wait a minute, then try again."),
        }.get(status_code, ("Something went wrong", "Nothing was saved. Try again in a minute."))
        self.message(title, text, sign_in=status_code == 401)


class File(Page):
    """The stylesheets, fonts and icon. None of them is secret."""

    needs_sign_in = False

    def get(self, name: str) -> None:
        """Send one of the known files."""
        if name not in _FILES:
            raise tornado.web.HTTPError(404)
        path, kind = _FILES[name]
        self.set_header("Content-Type", kind)
        self.set_header("Cache-Control", "private, max-age=3600")
        self.finish(path.read_bytes())


class SignIn(Page, tornado.auth.GoogleOAuth2Mixin):
    """Send the visitor to Google."""

    needs_sign_in = False

    def get(self) -> None:
        """Start a sign-in that only this browser can finish."""
        if not self.app.sign_ins.allow():
            raise tornado.web.HTTPError(429)
        state, nonce = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.keep(
            _SIGN_IN, json.dumps({"state": state, "nonce": nonce}), _SIGN_IN_MINUTES / (24 * 60)
        )
        self.authorize_redirect(
            redirect_uri=self.app.settings_.redirect_uri,
            client_id=self.app.settings_.client_id,
            scope=["openid", "email"],
            response_type="code",
            extra_params={"state": state, "nonce": nonce, "prompt": "select_account"},
        )


class SignInDone(Page, tornado.auth.GoogleOAuth2Mixin):
    """Google sends the visitor back here."""

    needs_sign_in = False

    async def get(self) -> None:
        """Check Google's answer and open a 12-hour session for a listed email."""
        cookie = self.get_signed_cookie(_SIGN_IN, max_age_days=_SIGN_IN_MINUTES / (24 * 60))
        self.clear_cookie(_SIGN_IN)
        started = json.loads(cookie) if cookie else {}
        state, code = self.get_query_argument("state", ""), self.get_query_argument("code", "")
        if (
            not started
            or not code
            or not hmac.compare_digest(started["state"].encode(), state.encode())
        ):
            self.set_status(403)
            self.message(
                "Sign-in not finished", "Google's answer was missing or too old.", sign_in=True
            )
            return
        settings = self.app.settings_
        try:
            answer = await self.get_authenticated_user(
                settings.redirect_uri, code, settings.client_id, settings.client_secret
            )
            claims = await asyncio.to_thread(self.app.google.claims, str(answer["id_token"]))
        except Exception as exc:  # noqa: BLE001 - any failure here means not signed in
            logger.warning("Google sign-in failed: %s", type(exc).__name__)
            self.set_status(502)
            self.message("Sign-in not finished", "Google could not confirm it.", sign_in=True)
            return
        reason = access.refusal(claims, nonce=started["nonce"], emails=settings.emails)
        if reason:
            logger.warning("Admin access refused: %s", reason)
            await asyncio.to_thread(_count_refusal, reason)
            self.set_status(403)
            self.message("Not allowed", "This Google account has no access.", sign_in=True)
            return
        self.keep(_SESSION, str(claims["email"]).strip().lower(), access.SESSION_DAYS)
        self.redirect("/")


def _count_refusal(reason: str) -> None:
    from src.utils.operational_observability import record_counter

    record_counter("admin_access_denied", labels={"reason": reason})


class SignOut(Page):
    """End the session in this browser."""

    needs_sign_in = False

    def post(self) -> None:
        """Forget the sign-in."""
        self.clear_cookie(_SESSION)
        self.redirect("/")


class Panel(Page):
    """The admin page."""

    async def season(self) -> panel.Season:
        """Return the season, read again at most once an hour."""
        kept = self.app.season
        if kept is None or time.monotonic() - kept[0] > _SEASON_SECONDS:
            kept = self.app.season = (time.monotonic(), await asyncio.to_thread(panel.load_season))
        return kept[1]

    async def race(self, name: str) -> tuple[panel.Season, panel.Race]:
        """Return the race a request names. An unknown name is a 404, an empty one the next race."""
        season = await self.season()
        race = season.race(name) if name else season.next
        if race is None:
            raise tornado.web.HTTPError(404)
        return season, race

    async def show(
        self, season: panel.Season, race: panel.Race, *, error: str = "", at: str = "", **typed: Any
    ) -> None:
        """Render the page. ``error`` stands at the form ``at``, with what was ``typed``."""
        try:
            inputs, health, runs, scores = await asyncio.gather(
                asyncio.to_thread(panel.race_inputs, season.year, race),
                asyncio.to_thread(panel.health, season.year),
                asyncio.to_thread(panel.runs),
                asyncio.to_thread(panel.model_scores, season.year),
            )
        except Exception:  # noqa: BLE001 - without the saved entries no form may be shown
            logger.exception("Could not read the race inputs")
            self.set_status(503)
            self.message(
                "The database did not answer",
                "The saved penalties and stand-ins could not be read, so nothing can be changed "
                "now. Try again in a minute.",
            )
            return
        if error:
            self.set_status(400)
        self.render(
            "panel.html",
            season=season,
            race=race,
            health=health,
            runs=runs,
            scores=scores,
            lights=panel.lights(health, runs, scores),
            choices=panel.PENALTIES,
            done="" if error else _DONE.get(self.get_query_argument("done", ""), ""),
            error=error,
            at=at,
            typed=typed,
            **inputs,
        )

    async def get(self) -> None:
        """Show one race, the next one unless the address names another."""
        await self.show(*await self.race(self.get_query_argument("race", "")))

    def back(self, race: panel.Race, done: str) -> None:
        """Reload the page after a change, so a refresh cannot repeat it."""
        from urllib.parse import urlencode

        self.redirect(f"/?{urlencode({'race': race.name, 'done': done})}", status=303)


class Penalties(Panel):
    """Add, remove or clear grid penalties."""

    async def post(self) -> None:
        """Save one change to the race's penalties."""
        season, race = await self.race(self.get_body_argument("race"))
        remove = self.get_body_argument("remove", "")
        clear = bool(self.get_body_argument("clear", ""))
        driver = remove or self.get_body_argument("driver", "")
        penalty = "" if remove else self.get_body_argument("penalty", "")
        error = ""
        if not clear and not remove and not (driver and penalty):
            error = "Choose a driver and a penalty."
        else:
            async with self.app.saving:
                error = await _saved(
                    panel.change_penalties,
                    season.year,
                    race,
                    seen=self.get_body_argument("seen", ""),
                    driver=driver,
                    penalty=penalty,
                    clear=clear,
                )
        if error:
            await self.show(
                season, race, error=error, at="penalties", driver=driver, penalty=penalty
            )
        else:
            self.back(race, "removed" if clear or remove else "penalty")


class StandIns(Panel):
    """Replace the race's stand-in drivers."""

    async def post(self) -> None:
        """Save every row at once, because a chain of moves only holds as a whole."""
        season, race = await self.race(self.get_body_argument("race"))
        out, into = self.get_body_arguments("out"), self.get_body_arguments("in")
        if len(out) != len(into) or len(out) > 30:
            raise tornado.web.HTTPError(400)
        pairs = list(zip(out, into, strict=True))
        other = self.get_body_argument("other", "")
        async with self.app.saving:
            error = await _saved(
                panel.change_stand_ins,
                season.year,
                race,
                seen=self.get_body_argument("seen", ""),
                pairs=pairs,
                other=other,
            )
        if error:
            await self.show(season, race, error=error, at="stand-ins", pairs=pairs, other=other)
        else:
            self.back(race, "stand-ins")


async def _saved(change: Any, *args: Any, **kwargs: Any) -> str:
    """Run one change and return what went wrong, in words for the page, or an empty text."""
    try:
        await asyncio.to_thread(change, *args, **kwargs)
    except panel.Changed:
        return _STALE
    except ValueError as exc:
        return str(exc)
    except Exception:  # noqa: BLE001 - whatever the store raised, the page says it was not saved
        logger.exception("Could not save the race inputs")
        return "Not saved: the database did not answer. Try again in a minute."
    return ""


class Update(Panel):
    """Start the job that rebuilds the forecasts and the public site."""

    async def post(self) -> None:
        """Start one run, at most one a minute, because each new one stops the last."""
        season, race = await self.race(self.get_body_argument("race"))
        error = ""
        if not self.app.updates.allow():
            error = "An update was started less than a minute ago. Give it time to begin."
        elif not await asyncio.to_thread(panel.start_update):
            error = "The update did not start: Render did not accept it. Try again in a minute."
        if error:
            await self.show(season, race, error=error, at="update")
        else:
            self.back(race, "update")


class NotFound(Page):
    """Every other address."""

    def get(self) -> None:
        """Answer 404."""
        raise tornado.web.HTTPError(404)


class Admin(tornado.web.Application):
    """The routes and what they share."""

    def __init__(self, settings: access.Settings) -> None:
        """Build the app. The settings stay out of Tornado's own, which debug pages may print."""
        self.settings_ = settings
        self.google = access.google_check(settings)
        self.cloudflare = access.cloudflare_check(settings)
        self.sign_ins = access.Limit(10, 60)
        self.updates = access.Limit(1, 60)
        self.saving = asyncio.Lock()
        self.season: tuple[float, panel.Season] | None = None
        super().__init__(
            [
                (r"/", Panel),
                (r"/penalties", Penalties),
                (r"/stand-ins", StandIns),
                (r"/update", Update),
                (r"/sign-in", SignIn),
                (r"/oauth2callback", SignInDone),
                (r"/sign-out", SignOut),
                (r"/files/([a-z.0-9-]+)", File),
            ],
            default_handler_class=NotFound,
            cookie_secret=settings.cookie_secret,
            xsrf_cookies=True,
            xsrf_cookie_kwargs={
                "httponly": True,
                "secure": settings.secure,
                "samesite": "Lax",
            },
            template_path=str(_HERE / "templates"),
            log_function=_log,
        )


def _log(handler: tornado.web.RequestHandler) -> None:
    """Log a request without its query, which can hold a sign-in code."""
    request = handler.request
    logger.info(
        "%s %s %s %.0f ms",
        handler.get_status(),
        request.method,
        request.path,
        1000 * request.request_time(),
    )


async def serve(settings: access.Settings, port: int) -> None:
    """Listen until the process is stopped. A developer's machine listens to itself only."""
    server = tornado.httpserver.HTTPServer(Admin(settings), max_body_size=64 * 1024)
    server.listen(port, address="127.0.0.1" if settings.local else "0.0.0.0")
    logger.info("The admin page listens on port %s for %s", port, settings.host)
    await asyncio.Event().wait()


def main() -> None:
    """Read the settings and serve. Exits with a message when a setting is missing."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    # These log full addresses, with sign-in codes or service ids in them.
    logging.getLogger("tornado.access").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        settings = access.load_settings()
    except access.SettingsError as exc:
        raise SystemExit(str(exc)) from None
    asyncio.run(serve(settings, int(os.environ.get("PORT", "8503"))))


if __name__ == "__main__":
    main()
