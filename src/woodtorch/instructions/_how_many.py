from __future__ import annotations

from collections.abc import Iterable

from woodtorch.guides import Card
from woodtorch.tools import Tool


def _how_many(tool: Tool, cards: Iterable[Card]) -> str:
    """How many of a clamp are used at once, in the step that needs the most."""
    most = max((card.clamps.count(tool) for card in cards), default=0)
    return f"<b>{most}&times;</b> " if most > 1 else ""
