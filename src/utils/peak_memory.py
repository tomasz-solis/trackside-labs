"""How much memory this process has needed, for the logs of the hourly run."""

import sys


def peak_memory() -> str:
    """Return the most memory this process has used, where the system tells."""
    if sys.platform == "win32":
        return "unknown"
    import resource

    return f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MB"
