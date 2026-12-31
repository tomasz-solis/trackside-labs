from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest

import src.persistence.db as db_module


def test_get_supabase_client_raises_when_db_disabled(patcher):
    patcher.setattr(db_module, "_supabase_client", None)
    patcher.setattr(db_module, "is_db_enabled", lambda: False)

    with pytest.raises(RuntimeError, match="not enabled"):
        db_module.get_supabase_client()


def test_get_supabase_client_raises_when_credentials_missing(patcher):
    patcher.setattr(db_module, "_supabase_client", None)
    patcher.setattr(db_module, "is_db_enabled", lambda: True)
    patcher.setattr(db_module, "get_supabase_url", lambda: None)
    patcher.setattr(db_module, "get_supabase_key", lambda: None)

    with pytest.raises(RuntimeError, match="environment variables must be set"):
        db_module.get_supabase_client()


def test_get_supabase_client_initializes_once(patcher):
    created = object()
    create_client = MagicMock(return_value=created)

    patcher.setattr(db_module, "_supabase_client", None)
    patcher.setattr(db_module, "is_db_enabled", lambda: True)
    patcher.setattr(db_module, "get_supabase_url", lambda: "https://example.supabase.co")
    patcher.setattr(db_module, "get_supabase_key", lambda: "secret")
    patcher.setattr(db_module, "create_client", create_client)

    first = db_module.get_supabase_client()
    second = db_module.get_supabase_client()

    assert first is created
    assert second is created
    create_client.assert_called_once_with("https://example.supabase.co", "secret")


def test_get_supabase_client_wraps_creation_errors(patcher):
    patcher.setattr(db_module, "_supabase_client", None)
    patcher.setattr(db_module, "is_db_enabled", lambda: True)
    patcher.setattr(db_module, "get_supabase_url", lambda: "https://example.supabase.co")
    patcher.setattr(db_module, "get_supabase_key", lambda: "secret")
    patcher.setattr(
        db_module,
        "create_client",
        lambda url, key: (_ for _ in ()).throw(RuntimeError("connect fail")),
    )

    with pytest.raises(RuntimeError, match="Failed to connect to Supabase"):
        db_module.get_supabase_client()


def test_check_connection_success(patcher):
    query = MagicMock()
    query.select.return_value = query
    query.limit.return_value = query
    query.execute.return_value = SimpleNamespace(data=[{"id": 1}])

    client = MagicMock()
    client.table.return_value = query

    patcher.setattr(db_module, "get_supabase_client", lambda: client)

    message = db_module.check_connection()
    assert "healthy" in message


def test_check_connection_failure(patcher):
    patcher.setattr(
        db_module,
        "get_supabase_client",
        lambda: (_ for _ in ()).throw(RuntimeError("auth failed")),
    )

    with pytest.raises(RuntimeError, match="auth failed"):
        db_module.check_connection()


@pytest.mark.parametrize(
    ("method", "failures", "tries", "status"),
    [
        ("GET", [503, httpx.ReadTimeout("slow")], 3, 200),
        ("GET", [503, 503, 503], 3, 503),
        ("GET", [404], 1, 404),
        ("POST", [httpx.ConnectError("no route")], 2, 200),
        ("POST", [503], 1, 503),
        ("POST", [httpx.ReadTimeout("slow")], 1, None),
    ],
)
def test_a_short_outage_is_waited_out_and_no_write_is_sent_twice(
    patcher, method, failures, tries, status
):
    patcher.setattr(db_module.time, "sleep", lambda _seconds: None)
    calls = []

    def answer(request):
        calls.append(request)
        failure = failures[len(calls) - 1] if len(calls) <= len(failures) else 200
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure)

    client = httpx.Client(transport=db_module.RetryingTransport(httpx.MockTransport(answer)))
    if status is None:
        with pytest.raises(httpx.ReadTimeout):
            client.request(method, "https://db.example")
    else:
        assert client.request(method, "https://db.example").status_code == status
    assert len(calls) == tries


def test_the_client_uses_the_retrying_connection():
    client = db_module.create_client("https://example.supabase.co", "a.b.c")
    for part in (client.postgrest, client.storage):
        assert isinstance(part.session._transport, db_module.RetryingTransport)
