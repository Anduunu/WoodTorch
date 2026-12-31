from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

_MOST_PROBLEMS = 8  # More would be too much to read.


class _Problems:
    """Gathers what is wrong with one of a plan's lists, so that it can all be fixed at once."""

    def __init__(self) -> None:
        self.found: list[str] = []

    @contextmanager
    def gather(self) -> Iterator[None]:
        try:
            yield
        except ValueError as error:
            self.found.append(str(error))

    def report(self) -> None:
        """Later lists use this one, so stop here if anything was wrong."""
        if self.found:
            more = len(self.found) - _MOST_PROBLEMS
            raise ValueError(".\n".join([*self.found[:_MOST_PROBLEMS], *([f"There are {more} more problems like these"] if more > 0 else [])]))
