"""Give freed heap memory back to the OS on glibc, where the Render web service runs.

Streamlit runs every script run on a new thread. glibc gives concurrent threads their own
malloc arena, and an arena keeps what its thread freed. In December 2026 the web service
went from 240 to 480 MB on four page views and kept it, while the Python heap stayed near
100 MB, so the next visitors hit the 512 MiB limit. Elsewhere (Windows, macOS, musl) both
calls below are no-ops.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

_M_ARENA_MAX = -8  # mallopt parameter number, from glibc's malloc.h


def _load_glibc() -> Any:
    """Return the process's C library when it is glibc, else ``None``."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None)
    except OSError:
        return None
    return libc if hasattr(libc, "malloc_trim") else None


_LIBC = _load_glibc()
if _LIBC is not None:
    # Takes effect for arenas made after this call; the app imports it on its first run.
    _LIBC.mallopt(_M_ARENA_MAX, 2)


def release_freed_memory() -> None:
    """Return the free pages of every malloc arena to the OS. Call it after a script run."""
    if _LIBC is not None:
        _LIBC.malloc_trim(0)
