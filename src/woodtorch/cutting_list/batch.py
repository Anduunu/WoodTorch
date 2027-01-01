from __future__ import annotations

from typing import NamedTuple


class Batch(NamedTuple):
    """So many pieces of one length."""

    name: str
    count: int
    length: float
