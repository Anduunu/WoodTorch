from __future__ import annotations

from enum import IntEnum


class Practicality(IntEnum):
    """How well a saw suits a cut."""

    IMPOSSIBLE = 0
    HARD = 1  # It can be done, but it is slow or hard to do well.
    GOOD = 2
