from __future__ import annotations

import math

import torch
from torch import Tensor

from woodtorch.board import Board
from woodtorch.guides import axes
from woodtorch.mesh import vector
from woodtorch.placement import PlacedBoard, rotation

MOST_DRAWN = 24  # Boards in one bundle. More would look the same.
_LEAN = 3.0  # Degrees. Enough for wood to stay against the wall.


def wood_at_rest(board: Board, count: int, room_height: float) -> list[Tensor]:
    """The corners of some boards, ordered as in ``PlacedBoard.corners``. They lean against
    a wall if they fit under the ceiling, and otherwise lie along the bottom of it."""
    length, width, thickness = (v.item() for v in (board.length, board.width, board.thickness))
    count = max(1, min(count, MOST_DRAWN))
    layers = max(1, min(count, round(math.sqrt(count * width / thickness / 2.5))))
    corners = PlacedBoard(board).corners.double()
    boards = torch.stack([
        corners + vector(0, (i // layers) * (width + 2), (i % layers) * (thickness + 1)) for i in range(count)
    ])
    if length < room_height - 20:
        # Its length goes up, its width along the wall and its thickness out from it.
        boards = boards @ axes(vector(0, 0, 1), vector(1, 0, 0), vector(0, 1, 0)).mT
        boards = boards @ rotation("x", -_LEAN).double().mT
    points = boards.reshape(-1, 3)
    low, high = points.amin(0), points.amax(0)
    boards = boards - torch.stack(((low[0] + high[0]) / 2, high[1], low[2]))
    return list(boards)
