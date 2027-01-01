from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class WorkedOut:
    """What a design's sizes come to, without building it.

    ``values`` has every size, including those that were left out. ``ranges`` has the least and the most that each
    ``SizeChoice`` can be, and ``options`` each number that a ``CountChoice`` can be, with a few words about it. ``woods``
    has the thickness, width and length of each ``WoodChoice``, by its length's name. ``notes`` are worth knowing, but don't stop anything.
    """

    values: Mapping[str, float]
    ranges: Mapping[str, tuple[float, float]]
    options: Mapping[str, Mapping[int, str]]
    woods: Mapping[str, tuple[float, float, float]]
    notes: tuple[str, ...] = ()
