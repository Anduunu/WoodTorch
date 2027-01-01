from __future__ import annotations

from dataclasses import dataclass

from woodtorch.holding.hold import Hold
from woodtorch.placement import PlacedBoard


@dataclass(frozen=True, eq=False)
class Steady:
    """A board held still for a cut, and the offcuts that help.

    ``part`` is the board as it lies on the bench. ``help`` says what the ``offcuts`` are for: "beside" stops a board on
    its edge from tipping, "over" gives the clamps something wide to press on, and "bridge" reaches over a board that is
    too short to clamp twice. It is empty if there are none.
    """

    hold: Hold
    part: PlacedBoard
    width: float  # What the clamps or jaws close on.
    help: str = ""
    offcuts: tuple[PlacedBoard, ...] = ()
