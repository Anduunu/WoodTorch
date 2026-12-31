from __future__ import annotations

from woodtorch.board import Board
from woodtorch.guides.drawing.wood import wood
from woodtorch.placement import PlacedBoard
from woodtorch.render import Item


def piece_item(board: Board, label: str = "") -> Item:
    return wood(PlacedBoard(board).corners, label)
