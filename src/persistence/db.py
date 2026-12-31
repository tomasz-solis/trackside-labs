"""Supabase client access for database-backed storage."""

import logging
import time
from typing import Any

import httpx

from .config import get_supabase_key, get_supabase_url, is_db_enabled

logger = logging.getLogger(__name__)

_supabase_client: Any | None = None

_TIMEOUT_SECONDS = 30.0
_RETRY_WAIT_SECONDS = (1.0, 3.0)
# The service, or the network in front of it, is down for a moment.
_BRIEFLY_DOWN = frozenset({429, 502, 503, 504, 520, 521, 522, 523, 524})


class RetryingTransport(httpx.BaseTransport):
    """Tries a request again when the database is down for a moment.

    A read is always safe to repeat. A write is repeated only when no connection was made, because
    otherwise it may have been saved.
    """

    def __init__(self, inner: httpx.BaseTransport) -> None:
        """Send every request through ``inner``."""
        self._inner = inner

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        """Return the first good answer, or the last bad one."""
        reads = request.method in {"GET", "HEAD"}
        for wait in _RETRY_WAIT_SECONDS:
            try:
                response = self._inner.handle_request(request)
                if not reads or response.status_code not in _BRIEFLY_DOWN:
                    return response
                response.close()
                reason = str(response.status_code)
            except httpx.TransportError as exc:
                if not reads and not isinstance(exc, httpx.ConnectError | httpx.ConnectTimeout):
                    raise
                reason = type(exc).__name__
            logger.warning("Database %s failed (%s), trying again", request.method, reason)
            time.sleep(wait)
        return self._inner.handle_request(request)

    def close(self) -> None:
        """Close the connections."""
        self._inner.close()


def create_client(supabase_url: str, supabase_key: str) -> Any:
    """Create a Supabase client lazily so file-only imports stay lightweight."""
    from supabase import ClientOptions
    from supabase import create_client as supabase_create_client

    client = httpx.Client(
        transport=RetryingTransport(httpx.HTTPTransport(http2=True)),
        timeout=_TIMEOUT_SECONDS,
        follow_redirects=True,
    )
    return supabase_create_client(supabase_url, supabase_key, ClientOptions(httpx_client=client))


def get_supabase_client() -> Any:
    """Return the shared Supabase client for this process."""
    global _supabase_client

    if not is_db_enabled():
        raise RuntimeError(
            "Database storage is not enabled. Set USE_DB_STORAGE to 'db_only', 'fallback', or 'dual_write'"
        )

    if _supabase_client is None:
        supabase_url = get_supabase_url()
        supabase_key = get_supabase_key()
        if not supabase_url or not supabase_key:
            raise RuntimeError("SUPABASE_URL and SUPABASE_KEY environment variables must be set")

        try:
            _supabase_client = create_client(supabase_url, supabase_key)
            logger.info("Supabase client initialized: %s", supabase_url)
        except Exception as e:
            logger.error("Failed to initialize Supabase client: %s", e)
            raise RuntimeError(f"Failed to connect to Supabase: {e}") from e

    return _supabase_client


def check_connection() -> str:
    """Run a simple read to confirm the Supabase connection works."""
    try:
        client = get_supabase_client()
        result = client.table("artifacts").select("id").limit(1).execute()
        return f"Supabase connection healthy ({len(result.data)} row(s) accessible)"
    except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as e:
        raise RuntimeError(f"Supabase connection failed: {e}") from e
