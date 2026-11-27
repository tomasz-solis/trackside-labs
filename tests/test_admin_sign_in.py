"""Admin access: OpenID Connect sign-in with an allow-list, the old token, and refusals."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.dashboard import grid_penalty_admin as gate

NOW = 1_800_000_000.0
ENV = {"TL_ADMIN_EMAILS": "Owner@Example.com, second@example.com", "TL_ADMIN_TOKEN": "t" * 40}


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


def test_a_signed_in_admin_needs_no_token(monkeypatch):
    monkeypatch.setattr(gate.time, "time", lambda: NOW)
    st = _st(_signed_in(email="owner@example.com"))
    assert gate.admin_access_granted(env={"TL_ADMIN_EMAILS": "owner@example.com"}, st_module=st)


def test_the_token_still_opens_until_it_is_removed_from_the_service():
    st = _st(query={"admin": "t" * 40})
    assert gate.admin_access_granted(env=ENV, st_module=st)
    assert not gate.admin_access_granted(env={"TL_ADMIN_EMAILS": "x@y.z"}, st_module=st)


def test_a_non_ascii_token_is_refused_without_raising():
    """compare_digest raises TypeError on a non-ASCII str; the value comes from the URL."""
    st = _st(query={"admin": "zażółć"})
    assert not gate.admin_access_granted(env=ENV, st_module=st)


def test_refusals_are_counted_once_per_session_without_the_secret(monkeypatch, caplog):
    counted: list[tuple[str, dict]] = []
    monkeypatch.setattr(
        "src.utils.operational_observability.record_counter",
        lambda name, amount=1, labels=None: counted.append((name, labels or {})),
    )
    wrong = _st(query={"admin": "guess"})
    for _ in range(3):
        assert not gate.admin_access_granted(env=ENV, st_module=wrong)
    stranger = _st(_signed_in(email="stranger@example.com"))
    assert not gate.admin_access_granted(env=ENV, st_module=stranger)
    # A visitor with no token and no sign-in is not an attempt.
    assert not gate.admin_access_granted(env=ENV, st_module=_st())

    assert counted == [
        ("admin_access_denied", {"reason": "wrong_token"}),
        ("admin_access_denied", {"reason": "sign_in_not_allowed"}),
    ]
    assert "guess" not in caplog.text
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
    def __init__(self, user=None, query=None, secrets=None, click=False):
        super().__init__(**vars(_st(user, query)))
        self.secrets = secrets if secrets is not None else {}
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
            [("button", "Sign in again")],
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
