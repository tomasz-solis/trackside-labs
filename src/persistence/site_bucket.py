"""The public Supabase bucket the site is built from.

Anyone may read it. Only the ``service_role`` key of the hourly run can write to it.
"""

import time

from storage3.exceptions import StorageApiError

from src.persistence.db import get_supabase_client

_YEAR = "31536000"


class SiteBucket:
    """Reads and writes the site's files in one bucket."""

    def __init__(self, name: str) -> None:
        """Open the bucket. Raises without a database mode and its settings."""
        self._files = get_supabase_client().storage.from_(name)

    def read(self, path: str) -> bytes | None:
        """Return a file, or None when there is none. Any other failure raises."""
        try:
            # Supabase's own way past the network in front, which may still hold an old copy.
            return self._files.download(path, query_params={"cacheNonce": str(time.time_ns())})
        except StorageApiError as exc:
            if str(exc.status) == "404":
                return None
            raise

    def write(self, path: str, content: bytes) -> None:
        """Add or replace a file. Pages never change under their name, so they may be kept."""
        self._files.upload(
            path,
            content,
            {
                "content-type": "application/json",
                "cache-control": _YEAR if "/" in path else "0",
                "upsert": "true",
            },
        )
