from __future__ import annotations

from woodtorch.board import cot_degrees
from woodtorch.needs.number import number
from woodtorch.project import CutStep
from woodtorch.tools import Toolbox

WIDEST_SQUARE_LINE = 220.0  # A try square's blade doesn't reach across anything wider.


def uses_square(step: CutStep, toolbox: Toolbox) -> bool:
    """Whether to draw a cut's line with a try square. A ruler can draw any line."""
    width = number(step.board.width)
    slope = width * number(cot_degrees(step.piece.end_angle))
    suits = abs(slope) < 0.5 and width <= WIDEST_SQUARE_LINE
    return suits and (toolbox.square is not None or toolbox.ruler is None)
