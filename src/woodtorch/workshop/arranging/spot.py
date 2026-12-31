from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class Spot:
    """Where a thing is in the room, turned about z by ``turn`` degrees.

    ``place`` is the same as plain data, which can be saved and given to ``arrange``.
    """

    x: float
    y: float
    z: float
    turn: float
    place: Mapping
