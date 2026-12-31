from __future__ import annotations

from woodtorch.board import Board
from woodtorch.needs import number


def shortened(board: Board) -> Board:
    """A stand-in for a long board that is still recognisable in a small picture."""
    length = min(number(board.length), 6 * number(board.width))
    return Board(length, board.width, board.thickness, board.wood)
