from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from woodtorch.needs import Supplies


@dataclass(frozen=True)
class Matched:
    """How a design's wood and screws compare with what is in the workshop."""

    names: dict[str, str] = field(default_factory=dict)  # What each of its boards is called there.
    uses: Counter = field(default_factory=Counter)  # How many of each entry it needs, by name.
    owned: Supplies = field(default_factory=Supplies)
    unlisted: list[dict] = field(default_factory=list)  # What it needs that isn't there, each as plain data.
