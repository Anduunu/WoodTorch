from __future__ import annotations

from woodtorch.board import Board
from woodtorch.cuts import Cut
from woodtorch.holding.find_hold import find_hold
from woodtorch.holding.hold import Hold
from woodtorch.holding.nowhere_to_hold import nowhere_to_hold
from woodtorch.holding.ways_to_hold import ways_to_hold
from woodtorch.tools import Toolbox


def first_hold(board: Board, cut: Cut, toolbox: Toolbox) -> Hold:
    """The best way to hold ``board`` for one cut. Raises ``ValueError`` if nothing can."""
    for way in ways_to_hold(toolbox):
        hold = find_hold(board, cut, way)
        if hold is not None:
            return hold
    raise ValueError(nowhere_to_hold(cut))
