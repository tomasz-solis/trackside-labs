"""The admin page: who gets in, what a form may change, and what the page says."""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

import jwt
import pytest
import tornado.testing
import tornado.web
from cryptography.hazmat.primitives.asymmetric import rsa

from src.admin import access, panel, server
from src.pipeline.contender_scores import _verdict

_OWNER = "owner@example.com"
_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_OTHER_KEY = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_RACE = panel.Race("Bahrain Grand Prix", 1, date.today() + timedelta(days=60))
_LINEUPS = {"Red Bull Racing": ["VER", "HAD"], "RB": ["LAW", "LIN"]}


def _settings(**changes: Any) -> access.Settings:
    given = {
        "redirect_uri": "http://localhost/oauth2callback",
        "client_id": "client",
        "client_secret": "secret",
        "cookie_secret": "c" * 40,
        "emails": frozenset({_OWNER}),
        "access_team": "team",
        "access_audience": "aud",
    }
    return access.Settings(**{**given, **changes})


def _token(key: Any = _KEY, **changes: Any) -> str:
    claims = {
        "iss": "https://team.cloudflareaccess.com",
        "aud": "aud",
        "iat": time.time(),
        "exp": time.time() + 600,
        "email": _OWNER,
    }
    return jwt.encode({**claims, **changes}, key, algorithm="RS256", headers={"kid": "k"})


@pytest.fixture(autouse=True)
def _own_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Sign with a key made here instead of fetching Google's or Cloudflare's."""
    key = type("Key", (), {"key": _KEY.public_key()})()
    monkeypatch.setattr(jwt.PyJWKClient, "get_signing_key_from_jwt", lambda self, token: key)


def test_missing_settings_stop_the_start_and_are_named(tmp_path: Any) -> None:
    file = tmp_path / "secrets.toml"
    file.write_text(
        '[auth]\nredirect_uri = "https://app.example.com/oauth2callback"\n'
        'client_id = "a"\nclient_secret = "hidden-value"\ncookie_secret = "short"\n'
    )
    with pytest.raises(access.SettingsError) as missing:
        access.load_settings({}, [file])
    assert "TL_ADMIN_EMAILS, TL_ACCESS_TEAM, TL_ACCESS_AUD" in str(missing.value)
    assert "hidden-value" not in str(missing.value)

    env = {"TL_ADMIN_EMAILS": _OWNER, "TL_ACCESS_TEAM": "team", "TL_ACCESS_AUD": "aud"}
    with pytest.raises(access.SettingsError, match="cookie_secret needs"):
        access.load_settings(env, [file])
    with pytest.raises(access.SettingsError, match="redirect_uri"):
        access.load_settings(env, [tmp_path / "none.toml"])


@pytest.mark.parametrize(
    "token",
    [
        _token(_OTHER_KEY),
        _token(aud="another application"),
        _token(iss="https://other.cloudflareaccess.com"),
        _token(exp=time.time() - 3600),
        jwt.encode({"email": _OWNER}, key="", algorithm="none"),
        "",
    ],
    ids=["signature", "audience", "issuer", "expired", "unsigned", "none"],
)
def test_a_forged_or_foreign_token_is_refused(token: str) -> None:
    check = access.cloudflare_check(_settings(redirect_uri="https://app.example.com/x"))
    assert check is not None
    assert check.claims(_token())["email"] == _OWNER
    with pytest.raises(jwt.PyJWTError):
        check.claims(token)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, None),
        ({"nonce": "another"}, "nonce"),
        ({"email_verified": "true"}, "email_unverified"),
        ({"email": "guest@example.com"}, "email_not_listed"),
    ],
)
def test_a_google_account_needs_a_verified_listed_email(
    changes: dict[str, Any], reason: str | None
) -> None:
    claims = {"nonce": "n", "email_verified": True, "email": _OWNER.upper(), **changes}
    assert access.refusal(claims, nonce="n", emails=frozenset({_OWNER})) == reason


def test_a_limit_opens_again_after_its_window() -> None:
    limit = access.Limit(2, 60)
    assert [limit.allow(now) for now in (0, 1, 2, 60.5)] == [True, True, False, True]


class _Browser(tornado.testing.AsyncHTTPTestCase):
    """A browser that keeps cookies, in front of a server with stubbed storage."""

    settings_ = _settings()

    @pytest.fixture(autouse=True)
    def _store(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.penalties: dict[str, Any] = {}
        self.swaps: dict[str, str] = {}
        self.started = 0

        def keep(name: str) -> Any:
            def save(*, race_name: str, year: int, **saved: Any) -> None:
                setattr(self, name, next(iter(saved.values())))

            return save

        def start(env: Any = None) -> bool:
            self.started += 1
            return True

        panel._lineups.clear()
        monkeypatch.setattr(panel, "load_season", lambda: panel.Season(2027, [_RACE]))
        monkeypatch.setattr(panel, "_base_lineups", lambda year: _LINEUPS)
        monkeypatch.setattr(
            panel,
            "_race_lineups",
            lambda year, race, swaps: {
                team: [swaps.get(code, code) for code in codes] for team, codes in _LINEUPS.items()
            },
        )
        monkeypatch.setattr(panel, "load_configured_penalties", lambda **_: dict(self.penalties))
        monkeypatch.setattr(panel, "load_configured_substitutions", lambda **_: dict(self.swaps))
        monkeypatch.setattr(panel, "save_penalties", keep("penalties"))
        monkeypatch.setattr(panel, "save_substitutions", keep("swaps"))
        monkeypatch.setattr(panel, "start_update", start)
        monkeypatch.setattr(
            panel,
            "runs",
            lambda: {"known": True, "running": False, "failed": False, "last": None, "rows": []},
        )
        monkeypatch.setattr(
            panel,
            "health",
            lambda year: {"state": "outdated", "races": [], "made": "", "refused": 0},
        )
        self.tables: dict[str, Any] = {}
        monkeypatch.setattr(
            panel.RuntimeStateStore, "get_record", lambda _self, _space, key: self.tables.get(key)
        )

    def get_app(self) -> tornado.web.Application:
        self.cookies: dict[str, str] = {}
        return server.Admin(self.settings_)

    def ask(self, path: str, form: Any = None, **headers: str) -> Any:
        host = urlparse(self.settings_.redirect_uri).netloc
        sent = {"Host": host, **headers}
        if self.cookies:
            sent["Cookie"] = "; ".join(f"{name}={value}" for name, value in self.cookies.items())
        answer = self.fetch(
            path,
            method="GET" if form is None else "POST",
            body=None if form is None else urlencode(form, doseq=True),
            headers=sent,
            follow_redirects=False,
        )
        for cookie in answer.headers.get_list("Set-Cookie"):
            name, _, rest = cookie.partition("=")
            self.cookies[name] = rest.partition(";")[0]
        return answer

    def enter(self) -> str:
        """Open the page as the owner and return its form token."""
        signed = tornado.web.create_signed_value(
            self.settings_.cookie_secret, "tl_admin", _OWNER
        ).decode()
        self.cookies["tl_admin"] = signed
        found = re.search(r'name="_xsrf" value="([^"]+)"', self.ask("/").body.decode())
        assert found
        return found[1]

    def send(self, path: str, **form: Any) -> Any:
        token = self.enter()
        return self.ask(path, {"_xsrf": token, "race": _RACE.name, "seen": "", **form})


class TestEntry(_Browser):
    """Nobody sees or changes anything before both locks open."""

    def test_a_visitor_sees_only_the_sign_in(self) -> None:
        page = self.ask("/")
        assert "Sign in with Google" in page.body.decode()
        assert "Verstappen" not in page.body.decode()
        assert "script-src" not in page.headers["Content-Security-Policy"]
        assert page.headers["Content-Security-Policy"].startswith("default-src 'none'")

    def test_changes_need_a_session_and_a_form_token(self) -> None:
        self.ask("/")
        token = self.enter()
        form = {"race": _RACE.name, "seen": "", "driver": "VER", "penalty": "5"}
        assert self.ask("/penalties", form).code == 403
        del self.cookies["tl_admin"]
        for path in ("/penalties", "/stand-ins", "/update"):
            assert self.ask(path, {**form, "_xsrf": token}).code == 401
        assert (self.penalties, self.started) == ({}, 0)

    def test_a_forged_old_or_unlisted_session_is_a_visitor(self) -> None:
        def sign(email: str, age: float = 0, secret: str = self.settings_.cookie_secret) -> str:
            return tornado.web.create_signed_value(
                secret, "tl_admin", email, clock=lambda: time.time() - age
            ).decode()

        for value in (
            _OWNER,
            sign(_OWNER, secret="x" * 40),
            sign(_OWNER, age=13 * 3600),
            sign("guest@example.com"),
        ):
            self.cookies["tl_admin"] = value
            assert "Sign in with Google" in self.ask("/").body.decode()

    def test_another_address_is_not_served(self) -> None:
        assert self.ask("/", Host="other.example.com").code == 404

    def test_sign_in_finishes_only_in_the_browser_that_started_it(self) -> None:
        start = self.ask("/sign-in")
        asked = parse_qs(urlparse(start.headers["Location"]).query)
        assert asked["redirect_uri"] == [self.settings_.redirect_uri]
        claims = {
            "iss": "https://accounts.google.com",
            "aud": "client",
            "nonce": asked["nonce"][0],
            "email_verified": True,
        }

        async def answer(*_: Any, **__: Any) -> dict[str, str]:
            return {"id_token": _token(**claims)}

        back = "/oauth2callback?" + urlencode({"code": "c", "state": asked["state"][0]})
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(server.SignInDone, "get_authenticated_user", answer)
            kept = dict(self.cookies)
            assert self.ask("/oauth2callback?code=c&state=wrong").code == 403
            self.cookies = {}
            assert self.ask(back).code == 403
            assert "tl_admin" not in self.cookies
            self.cookies = kept
            assert self.ask(back).code == 302
        assert "Verstappen" in self.ask("/").body.decode()

    def test_a_strange_state_is_refused_like_any_other(self) -> None:
        self.ask("/sign-in")
        assert self.ask("/oauth2callback?code=c&state=%C3%A9").code == 403

    def test_sign_ins_are_limited(self) -> None:
        assert [self.ask("/sign-in").code for _ in range(11)] == [302] * 10 + [429]

    def test_sign_out_ends_the_session(self) -> None:
        assert self.send("/sign-out").code == 302
        assert "Sign in with Google" in self.ask("/").body.decode()

    def test_only_known_files_are_served(self) -> None:
        for name in server._FILES:
            assert self.ask(f"/files/{name}").code == 200, name
        self.enter()
        for name in ("pyproject.toml", "..%2f..%2fpyproject.toml", "../server.py"):
            assert self.ask(f"/files/{name}").code == 404, name


class TestModelScores(_Browser):
    """The table of the models that run beside the live one."""

    row = {
        "session": "Qualifying",
        "model": "recent_mix",
        "races": 6,
        "live": 2.4,
        "contender": 2.3,
        "difference": -0.1,
        "verdict": "Too early: 6 of 10 races",
    }

    def page(self) -> str:
        self.enter()
        return self.ask("/").body.decode()

    def test_it_shows_this_season_or_the_last_one_until_there_is_a_result(self) -> None:
        assert "No scores yet" in self.page()
        last = {"year": 2026, "last_race": "Abu Dhabi Grand Prix", "rows": [self.row]}
        self.tables = {"2026": last, "2027": {"year": 0, "last_race": "", "rows": []}}
        page = self.page()
        assert "against the live one, 2026" in page and "Up to Abu Dhabi." in page
        assert "0.10 closer. Too early: 6 of 10 races." in page
        self.tables["2027"] = {**last, "year": 2027, "last_race": "Bahrain Grand Prix"}
        assert "against the live one, 2027" in self.page()

    def test_what_the_store_holds_is_escaped(self) -> None:
        bad = {**self.row, "model": "<script>x</script>"}
        self.tables = {"2027": {"year": 2027, "last_race": "", "rows": [bad]}}
        assert "<script" not in self.page()

    def test_a_visitor_never_sees_it_and_a_failed_read_leaves_the_page_open(self) -> None:
        assert "live one" not in self.ask("/").body.decode()

        def fail(*_: Any) -> None:
            raise RuntimeError("secret detail")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(panel.RuntimeStateStore, "get_record", fail)
            page = self.page()
        assert "The scores could not be read" in page and "Grid penalties" in page
        assert "secret detail" not in page


class TestBehindCloudflare(_Browser):
    """On the live address a request must carry Cloudflare's signature as well."""

    settings_ = _settings(redirect_uri="https://app.example.com/oauth2callback")

    def test_no_session_helps_without_the_signature(self) -> None:
        self.cookies["tl_admin"] = tornado.web.create_signed_value(
            self.settings_.cookie_secret, "tl_admin", _OWNER
        ).decode()
        for headers in ({}, {"Cf-Access-Jwt-Assertion": _token(email="guest@example.com")}):
            page = self.ask("/", **headers)
            assert page.code == 403
            assert "Verstappen" not in page.body.decode()
        page = self.ask("/", **{"Cf-Access-Jwt-Assertion": _token()})
        assert page.code == 200
        assert "Verstappen" in page.body.decode()

    def test_cookies_are_for_https_only(self) -> None:
        start = self.ask("/sign-in", **{"Cf-Access-Jwt-Assertion": _token()})
        cookie = start.headers.get_list("Set-Cookie")[0].lower()
        assert "secure" in cookie and "httponly" in cookie and "samesite=lax" in cookie


class TestChanges(_Browser):
    """What the forms save, and what they refuse."""

    def test_a_penalty_is_added_removed_and_cleared(self) -> None:
        assert self.send("/penalties", driver="VER", penalty="5").code == 303
        self.send("/penalties", seen="VER:5", driver="HAD", penalty="pit")
        assert self.penalties == {"VER": "5", "HAD": "pit"}
        page = self.ask("/").body.decode()
        assert "5 places" in page and "Pit lane start" in page
        self.send("/penalties", seen="HAD:pit,VER:5", remove="VER")
        assert self.penalties == {"HAD": "pit"}
        self.send("/penalties", seen="HAD:pit", clear="1")
        assert self.penalties == {}

    def test_a_stale_page_saves_nothing(self) -> None:
        self.penalties = {"LAW": "back"}
        answer = self.send("/penalties", driver="VER", penalty="5")
        assert answer.code == 400
        assert "Nothing was saved" in answer.body.decode()
        assert self.penalties == {"LAW": "back"}

    def test_bad_penalties_are_refused_with_a_reason(self) -> None:
        for form, reason in (
            ({"driver": "VER"}, "Choose a driver and a penalty."),
            ({"driver": "VET", "penalty": "5"}, "not racing this weekend"),
            ({"driver": "VER", "penalty": "-3"}, "from the list"),
            ({"remove": "VER"}, "has no penalty"),
        ):
            answer = self.send("/penalties", **form)
            assert (answer.code, reason in answer.body.decode()) == (400, True), reason
        assert self.penalties == {}

    def test_a_chain_of_stand_ins_is_saved_at_once(self) -> None:
        form = {"out": ["HAD", "LAW", ""], "in": ["LAW", "other", ""], "other": "abc"}
        assert self.send("/stand-ins", **form).code == 303
        assert self.swaps == {"HAD": "LAW", "LAW": "ABC"}
        assert "for Hadjar" in self.ask("/").body.decode()
        self.send("/stand-ins", seen="HAD:LAW,LAW:ABC", out=[""], **{"in": [""]})
        assert self.swaps == {}

    def test_bad_stand_ins_are_refused_with_a_reason(self) -> None:
        for out, into, reason in (
            (["HAD"], ["LAW"], "Lawson would drive two cars"),
            (["HAD"], [""], "Each row needs both"),
            (["HAD", "HAD"], ["TSU", "OCO"], "out in two rows"),
            (["HAD"], ["other"], "three-letter code"),
        ):
            answer = self.send("/stand-ins", out=out, **{"in": into})
            assert (answer.code, reason in answer.body.decode()) == (400, True), reason
        assert self.swaps == {}

    def test_what_was_typed_is_escaped(self) -> None:
        mark = '"><script>x</script>'
        page = self.send("/stand-ins", out=["HAD"], other=mark, **{"in": ["other"]})
        assert page.code == 400
        assert "<script" not in page.body.decode()

    def test_an_unknown_race_is_not_found(self) -> None:
        assert self.send("/penalties", race="Moon", driver="VER", penalty="5").code == 404
        assert self.ask("/?race=Moon").code == 404

    def test_a_store_that_fails_is_said_and_not_hidden(self) -> None:
        def fail(**_: Any) -> None:
            raise RuntimeError("secret detail")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(panel, "save_penalties", fail)
            page = self.send("/penalties", driver="VER", penalty="5").body.decode()
        assert "Not saved: the database did not answer" in page
        assert "secret detail" not in page

    def test_entries_that_cannot_be_read_are_never_shown_as_none_or_replaced(self) -> None:
        self.penalties = {"LAW": "back"}
        token = self.enter()

        def fail(*, strict: bool = False, **_: Any) -> dict[str, Any]:
            if strict:
                raise RuntimeError("secret detail")
            return {}

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(panel, "load_configured_penalties", fail)
            page = self.ask("/")
            form = {"_xsrf": token, "race": _RACE.name, "seen": "", "driver": "VER", "penalty": "5"}
            saved = self.ask("/penalties", form)
        assert self.penalties == {"LAW": "back"}
        for answer in (page, saved):
            text = answer.body.decode()
            assert (answer.code, "The database did not answer" in text) == (503, True)
            assert "No penalties for this race" not in text and "secret detail" not in text

    def test_an_update_starts_once_a_minute(self) -> None:
        assert self.send("/update").code == 303
        assert "less than a minute ago" in self.send("/update").body.decode()
        assert self.started == 1


def _event(minute: int, kind: str, outcome: str = "") -> dict[str, str]:
    return {
        "timestamp": f"2027-03-12 10:{minute:02d}",
        "type": f"cron job run {kind}",
        "outcome": outcome,
    }


@pytest.mark.parametrize(
    ("events", "first", "running", "failed"),
    [
        ([_event(6, "ended", "successful"), _event(1, "started")], "Finished", False, False),
        ([_event(8, "started")], "Running", True, False),
        (
            [_event(6, "ended", "unsuccessful, oomKilled"), _event(1, "started")],
            "Failed: it ran out of memory",
            False,
            True,
        ),
        ([], None, False, False),
    ],
)
def test_runs_are_told_in_plain_words(
    monkeypatch: pytest.MonkeyPatch,
    events: list[dict[str, str]],
    first: str | None,
    running: bool,
    failed: bool,
) -> None:
    monkeypatch.setattr(panel.render_ops, "precompute_run_events", lambda env, limit: (events, ""))
    told = panel.runs()
    assert [row["result"] for row in told["rows"][:1]] == ([first] if first else [])
    assert (told["running"], told["failed"]) == (running, failed)


_FRIDAY = datetime(2027, 1, 1, 12, 30, tzinfo=UTC)


def _states(
    *, hours: float = 0.4, now: datetime = _FRIDAY, verdict: str = "", **changes: Any
) -> list[str]:
    """The four states, healthy unless ``changes`` say otherwise; the job ran ``hours`` ago."""
    row = {"model": "recent_mix", "name": "Mix", "verdict": verdict, **changes.pop("row", {})}
    row["light"] = panel._model_light(row)
    facts = {
        "state": "ready",
        "races": [],
        "refused": 0,
        "known": True,
        "running": False,
        "failed": False,
        "rows": [],
        "last": now - timedelta(hours=hours),
        "sessions": [("Race", [row])],
        **changes,
    }
    return [one["light"] for one in panel.lights(facts, facts, facts, now)]


@pytest.mark.parametrize(
    ("changes", "place", "light"),
    [
        ({}, 0, "ok"),
        ({"state": "outdated"}, 0, "review"),
        ({"state": "unknown"}, 0, "review"),
        ({"hours": 0.4}, 1, "ok"),
        ({"hours": 1.4}, 1, "review"),
        ({"hours": 5}, 1, "problem"),
        ({"hours": 5, "running": True}, 1, "problem"),
        ({"hours": 35.5, "now": datetime(2027, 1, 5, 11, tzinfo=UTC)}, 1, "ok"),
        ({"failed": True}, 1, "problem"),
        ({"last": None}, 1, "review"),
        ({"rows": [{"light": "ok"}, {"light": "problem"}]}, 1, "review"),
        ({"refused": None}, 2, "review"),
        ({"refused": 1}, 2, "review"),
        ({"refused": 10}, 2, "problem"),
        ({"verdict": "Could be chance"}, 3, "ok"),
        ({"verdict": "Passes the rule"}, 3, "review"),
        ({"verdict": "Passes the rule", "row": {"model": "previous_event_order"}}, 3, "problem"),
    ],
)
def test_each_check_is_green_yellow_or_red(changes: Any, place: int, light: str) -> None:
    states = _states(**changes)
    assert states.pop(place) == light
    assert set(states) == {"ok"}


def test_what_could_not_be_read_is_never_green() -> None:
    assert _states(known=False, state="unknown", refused=None) == ["review"] * 4


def test_the_checks_know_the_words_and_the_schedule_of_the_job() -> None:
    row = {"races": 10, "low": -0.9, "high": -0.1, "far": 1, "live_far": 2}
    assert _states(verdict=_verdict(2027, row))[3] == "review"
    assert _states(verdict=_verdict(2027, {**row, "far": 3}))[3] == "review"
    assert _states(verdict=_verdict(2027, {**row, "high": 0.1}))[3] == "ok"
    days = ",".join(str((day + 1) % 7) for day in sorted(panel._JOB_DAYS))
    render = (Path(__file__).parents[1] / "render.yaml").read_text(encoding="utf-8")
    assert f'schedule: "{panel._JOB_MINUTE} * * * {days}"' in render


def test_the_season_after_the_last_race_is_next_years(monkeypatch: pytest.MonkeyPatch) -> None:
    calendar = {
        2026: [panel.Race("Abu Dhabi Grand Prix", 24, date(2026, 12, 6))],
        2027: [_RACE._replace(day=date(2027, 3, 14))],
    }
    monkeypatch.setattr(panel, "_races", lambda year: calendar[year])
    assert panel.load_season(date(2026, 12, 6)).year == 2026
    assert panel.load_season(date(2026, 12, 29)).next.name == _RACE.name
    with pytest.raises(RuntimeError):
        panel.load_season(date(2027, 12, 1))


def test_entry_lists_are_asked_for_only_on_the_race_weekend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str | None] = []

    def lineups(year: int, race: str, *, checkpoint_session: str | None) -> dict[str, list[str]]:
        asked.append(checkpoint_session)
        return _LINEUPS

    monkeypatch.setattr(panel, "get_lineups", lineups)
    panel._lineups.clear()
    today = datetime.now(UTC).date()
    for name, days in (("Far", 30), ("Near", 2), ("Near", 2)):
        panel._race_lineups(2027, panel.Race(name, 1, today + timedelta(days=days)), {})
    assert asked == [None, "Q"]


def test_the_page_imports_nothing_new_while_its_readers_run_side_by_side() -> None:
    """Two threads importing one module for the first time deadlocked on the first live load."""
    code = """
import sys
from datetime import date
from src.admin import panel
before = {name for name in sys.modules if name.startswith("src.")}
panel.race_inputs(2027, panel.Race("Bahrain Grand Prix", 1, date(2099, 3, 14)))
panel.health(2027)
print("new:", sorted({name for name in sys.modules if name.startswith("src.")} - before))
"""
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "USE_DB_STORAGE": "file_only"},
    )
    assert "new: []" in done.stdout
