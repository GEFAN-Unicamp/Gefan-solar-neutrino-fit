"""Small terminal progress helpers for public CLI runs."""

from __future__ import annotations

from time import monotonic
from typing import Callable


ProgressCallback = Callable[[int, int], None]


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""

    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def make_progress_printer() -> ProgressCallback:
    """Return a simple stdout progress callback."""

    start = monotonic()

    def _print(completed: int, total: int) -> None:
        elapsed = format_elapsed(monotonic() - start)
        print(f"Progress: {completed}/{total} points evaluated, elapsed {elapsed}", flush=True)
        if completed >= total:
            print(flush=True)

    return _print
