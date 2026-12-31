from __future__ import annotations

import torch

from woodtorch.board import Board
from woodtorch.workshop.at_rest.wood_at_rest import wood_at_rest
from woodtorch.workshop.things.thing import Thing


def wood_thing(board: Board, count: int, room_height: float) -> Thing:
    points = torch.cat(wood_at_rest(board, count, room_height))
    return Thing("lean", tuple((points.amax(0) - points.amin(0)).tolist()))
