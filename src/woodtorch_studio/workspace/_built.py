from __future__ import annotations

from dataclasses import dataclass

from woodtorch.needs import Missing
from woodtorch.placement import PlacedBoard
from woodtorch.project import Project
from woodtorch.world import Room, Solid
from woodtorch_studio import supplies


@dataclass(frozen=True, eq=False)
class _Built:
    """Everything worked out from a state."""

    room: Room
    shapes: dict[str, Solid]
    project: Project | None
    parts: dict[str, PlacedBoard]
    problems: list[dict]  # Things in the same place, which must be fixed.
    to_do: str  # What is missing before instructions can be made.
    missing: list[Missing]  # Tools it needs that aren't in the workshop.
    advice: list[str]
    tips: list[str]  # Ways to make it simpler, for whoever is designing it.
    matched: supplies.Matched  # Its wood and screws, compared with what is in the workshop.
    asks: list[dict]  # What to ask the person about adding to the workshop.
