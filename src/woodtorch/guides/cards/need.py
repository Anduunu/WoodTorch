from __future__ import annotations

from dataclasses import dataclass

from woodtorch.render import Item


@dataclass(frozen=True, eq=False)
class Need:
    """Something to fetch before starting a step."""

    count: int
    label: str
    item: Item
