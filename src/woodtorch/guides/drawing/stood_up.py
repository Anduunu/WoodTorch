from __future__ import annotations

from woodtorch.board import OPPOSITE, Board
from woodtorch.cuts import Cut
from woodtorch.guides.drawing.facing import facing
from woodtorch.holding import Hold
from woodtorch.mesh import vector
from woodtorch.placement import PlacedBoard


def stood_up(board: Board, cut: Cut, hold: Hold) -> PlacedBoard:
    """A board standing in a bench's jaws for a cut into its end, with the side that was measured at the back."""
    turn = facing(cut.into, vector(0, 0, 1), OPPOSITE[cut.measured_from], vector(0, -1, 0))
    corners = PlacedBoard(board, rotation=turn).corners
    low, high = corners.amin(0), corners.amax(0)
    middle = (low + high) / 2
    return PlacedBoard(board, hold.middle + vector(-middle[0].item(), -middle[1].item(), hold.upright - high[2].item()), turn)
