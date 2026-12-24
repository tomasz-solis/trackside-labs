"""Admin access: OpenID Connect sign-in with an allow-list, one admin address, and refusals."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.dashboard import grid_penalty_admin as gate

NOW = 1_800_000_000.0
ENV = {"TL_ADMIN_EMAILS": "Owner@Example.com, second@example.com"}


def _st(user: dict | None = None, query: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        user=user if user is not None else {"is_logged_in": False},
        query_params=query or {},
        session_state={},
    )


def _signed_in(**claims) -> dict:
    return {"is_logged_in": True, "email_verified": True, "iat": NOW - 60, **claims}


@pytest.mark.parametrize(
    ("user", "status"),
    [
        (_signed_in(email="owner@example.com"), "admin"),
        (_signed_in(email="SECOND@example.com"), "admin"),
        (_signed_in(email="owner@example.com", iat=NOW + 120), "admin"),  # Clock skew.
        (_signed_in(email="owner@example.com", iat=NOW - 13 * 3600), "expired"),
        (_signed_in(email="owner@example.com", iat=NOW + 3600), "expired"),  # Future token.
        (_signed_in(email="owner@example.com", iat="soon"), "expired"),
        (_signed_in(email="owner@example.com", email_verified=False), "not_allowed"),
        (_signed_in(email="owner@example.com", email_verified="true"), "not_allowed"),
        (_signed_in(email="stranger@example.com"), "not_allowed"),
        (_signed_in(email=""), "not_allowed"),
        ({"is_logged_in": False, "email": "owner@example.com"}, "signed_out"),
    ],
)
def test_sign_in_status(user, status):
    assert gate.sign_in_status(env=ENV, st_module=_st(user), now=NOW) == status


def test_no_allow_list_admits_nobody():
    st = _st(_signed_in(email="owner@example.com"))
    assert gate.sign_in_status(env={}, st_module=st, now=NOW) == "not_allowed"


def test_a_signed_in_admin_gets_in(monkeypatch):
    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    st = _st(_signed_in(email="owner@example.com"))
    assert gate.admin_access_granted(env={"TL_ADMIN_EMAILS": "owner@example.com"}, st_module=st)


def test_a_token_in_the_url_never_opens_admin():
    """The old URL token is gone; a value left on the service must not revive it."""
    env = {**ENV, "TL_ADMIN_TOKEN": "t" * 40}
    assert not gate.admin_access_granted(env=env, st_module=_st(query={"admin": "t" * 40}))


@pytest.mark.parametrize(
    ("url", "allowed"),
    [
        ("https://pit.example.com/", True),
        ("https://www.example.com/", False),
        ("https://example.onrender.com/", False),
        ("", False),
    ],
)
def test_operator_tools_show_only_on_the_admin_address(monkeypatch, url, allowed):
    from src.dashboard.admin_page import render_admin_sign_in

    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    env = {**ENV, "TL_ADMIN_HOST": "Pit.Example.com"}
    owner = _signed_in(email="owner@example.com")
    context = _context(url=url)

    assert (
        gate.admin_access_granted(env=env, st_module=_Button(owner, {}, AUTH, context=context))
        is allowed
    )
    visitor = _Button(None, {"admin": ""}, AUTH, context=context)
    render_admin_sign_in(st_module=visitor, env=env)
    assert bool(visitor.shown) is allowed


def test_refusals_are_counted_once_per_session_without_the_secret(monkeypatch, caplog):
    counted: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "src.utils.operational_observability.record_counter",
        lambda name, amount=1, labels=None: counted.append((name, labels or {})),
    )
    stranger = _st(_signed_in(email="stranger@example.com"))
    for _ in range(3):
        assert not gate.admin_access_granted(env=ENV, st_module=stranger)
    # A visitor with no sign-in is not an attempt.
    assert not gate.admin_access_granted(env=ENV, st_module=_st())

    assert counted == [("admin_access_denied", {"reason": "sign_in_not_allowed"})]
    assert "stranger" not in caplog.text


def test_an_expired_admin_is_not_counted_as_an_attempt(monkeypatch):
    counted: list[str] = []
    monkeypatch.setattr(
        "src.utils.operational_observability.record_counter",
        lambda name, amount=1, labels=None: counted.append(name),
    )
    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    stale = _st(_signed_in(email="owner@example.com", iat=NOW - 20 * 3600))

    assert not gate.admin_access_granted(env=ENV, st_module=stale)
    assert counted == []


class _Button(SimpleNamespace):
    def __init__(self, user=None, query=None, secrets=None, click=False, context=None):
        super().__init__(**vars(_st(user, query)))
        self.secrets = secrets if secrets is not None else {}
        if context is not None:
            self.context = context
        self.click = click
        self.shown: list[tuple[str, str]] = []
        self.calls: list[str] = []

    def caption(self, text):
        self.shown.append(("caption", text))

    def warning(self, text):
        self.shown.append(("warning", text))

    def button(self, label, **_):
        self.shown.append(("button", label))
        return self.click

    def login(self):
        self.calls.append("login")

    def logout(self):
        self.calls.append("logout")


@pytest.mark.parametrize(
    ("user", "query", "secrets", "shown"),
    [
        (None, {}, {"auth": {}}, []),  # No ?admin: the public page stays as it is.
        (None, {"admin": ""}, {}, [("caption", "Operator sign-in is not set up on this server.")]),
        (None, {"admin": ""}, {"auth": {}}, [("button", "Operator sign in")]),
        (
            _signed_in(email="owner@example.com", iat=NOW - 20 * 3600),
            {"admin": ""},
            {"auth": {}},
            [
                ("warning", "Operator access lasts 12 hours after sign-in."),
                ("button", "Sign in again"),
            ],
        ),
        (
            _signed_in(email="stranger@example.com"),
            {"admin": ""},
            {"auth": {}},
            [("warning", "This account has no operator access."), ("button", "Sign out")],
        ),
        (_signed_in(email="owner@example.com"), {"admin": ""}, {"auth": {}}, []),  # Admin.
    ],
)
def test_sign_in_prompt(monkeypatch, user, query, secrets, shown):
    from src.dashboard.admin_page import render_admin_sign_in

    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    monkeypatch.setattr("src.utils.operational_observability.record_counter", lambda *a, **k: None)
    st = _Button(user, query, secrets)

    render_admin_sign_in(st_module=st, env=ENV)

    assert st.shown == shown


def test_sign_in_button_starts_the_login(monkeypatch):
    from src.dashboard.admin_page import render_admin_sign_in

    st = _Button(None, {"admin": ""}, {"auth": {}}, click=True)
    render_admin_sign_in(st_module=st, env=ENV)
    assert st.calls == ["login"]


# --- why a signed-in viewer has no Admin tab (production 2026-12-02) ------------------------
# Streamlit returns from Google to "/" without ?admin. Before this, a refused or expired
# operator saw nothing there: no tab, no message, no sign-out.

AUTH = {"auth": {"redirect_uri": "https://www.example.com/oauth2callback"}}


def _context(url="https://www.example.com/", cookies=None):
    return SimpleNamespace(url=url, headers={"Host": "internal:10000"}, cookies=cookies or {})


@pytest.mark.parametrize(
    ("user", "env", "reason"),
    [
        (_signed_in(email="owner@example.com"), ENV, "ok"),
        ({"is_logged_in": False}, ENV, "not_logged_in"),
        (_signed_in(email="owner@example.com"), {}, "allow_list_empty"),
        (_signed_in(email=""), ENV, "email_missing"),
        (_signed_in(email="owner@example.com", email_verified="true"), ENV, "email_unverified"),
        (_signed_in(email="stranger@example.com"), ENV, "email_not_listed"),
        (_signed_in(email="owner@example.com", iat=None), ENV, "iat_missing"),
        (_signed_in(email="owner@example.com", iat="soon"), ENV, "iat_unreadable"),
        (_signed_in(email="owner@example.com", iat=NOW + 3600), ENV, "iat_in_future"),
        (_signed_in(email="owner@example.com", iat=NOW - 13 * 3600), ENV, "sign_in_too_old"),
    ],
)
def test_each_refusal_names_the_check_that_decided_it(user, env, reason):
    assert gate.sign_in_check(env=env, st_module=_st(user), now=NOW).reason == reason


@pytest.mark.parametrize(
    ("user", "query", "context", "shown"),
    [
        (
            _signed_in(email="stranger@example.com"),
            {},
            None,
            [("warning", "This account has no operator access."), ("button", "Sign out")],
        ),
        (
            _signed_in(email="owner@example.com", iat=NOW - 20 * 3600),
            {},
            None,
            [
                ("warning", "Operator access lasts 12 hours after sign-in."),
                ("button", "Sign in again"),
            ],
        ),
        (
            _signed_in(email="owner@example.com", email_verified=False),
            {},
            None,
            [
                (
                    "warning",
                    "Google has not verified this account's email, so it has no operator access.",
                ),
                ("button", "Sign out"),
            ],
        ),
        (
            None,
            {},
            _context(cookies={"_streamlit_user": "x"}),
            [
                (
                    "warning",
                    "This browser sent a sign-in this server did not accept. Sign in again.",
                ),
                ("button", "Sign in again"),
            ],
        ),
        (
            None,
            {"admin": ""},
            _context(url="https://example.com/"),
            [
                (
                    "warning",
                    "Sign-in returns to www.example.com, not to example.com, so it cannot finish here. "
                    "Set `redirect_uri` in `secrets.toml` to https://example.com/oauth2callback "
                    "and add it to the OAuth client.",
                ),
                ("button", "Operator sign in"),
            ],
        ),
        (None, {}, _context(), []),  # A plain visitor on "/" sees nothing.
        (_signed_in(email="owner@example.com"), {}, _context(), []),  # Admin: the tab shows.
    ],
)
def test_a_signed_in_viewer_is_told_why_without_admin_in_the_url(
    monkeypatch, user, query, context, shown
):
    from src.dashboard.admin_page import render_admin_sign_in

    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    monkeypatch.setattr("src.utils.operational_observability.record_counter", lambda *a, **k: None)
    st = _Button(user, query, AUTH, context=context)

    render_admin_sign_in(st_module=st, env=ENV)

    assert st.shown == shown


def test_the_host_comes_from_the_browser_url_not_the_proxied_header():
    st = _Button(None, {}, AUTH, context=_context(url="https://www.example.com/"))
    assert gate.request_facts(st) == gate.RequestFacts("www.example.com", "www.example.com", False)


def test_each_decision_is_logged_once_per_session_without_identity_values(monkeypatch, caplog):
    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    monkeypatch.setattr("src.utils.operational_observability.record_counter", lambda *a, **k: None)
    st = _Button(
        _signed_in(email="stranger@example.com", sub="1234567890"), {}, AUTH, context=_context()
    )

    with caplog.at_level("WARNING", logger=gate.__name__):
        for _ in range(3):
            gate.admin_access_granted(env=ENV, st_module=st)

    lines = [r.getMessage() for r in caplog.records if "Admin sign-in check" in r.getMessage()]
    assert lines == [
        "Admin sign-in check: status=not_allowed reason=email_not_listed age_s= "
        "host=www.example.com sign_in_host=www.example.com login_cookie=no "
        "claims=email,email_verified,iat,sub allow_list=2"
    ]
    for value in ("stranger", "example.com,", "1234567890"):
        assert value not in caplog.text


def test_a_plain_visitor_is_not_logged_but_a_signed_out_admin_url_is(caplog):
    with caplog.at_level("WARNING", logger=gate.__name__):
        gate.admin_access_granted(env=ENV, st_module=_Button(None, {}, AUTH, context=_context()))
        assert "Admin sign-in check" not in caplog.text
        gate.admin_access_granted(
            env=ENV, st_module=_Button(None, {"admin": ""}, AUTH, context=_context())
        )
    assert "status=signed_out reason=not_logged_in" in caplog.text
    assert "login_cookie=no" in caplog.text
