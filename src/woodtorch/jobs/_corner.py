from __future__ import annotations

from collections.abc import Mapping

import torch

from woodtorch.jobs.point import Point
from woodtorch.placement import PlacedBoard

_INWARDS = {"start": (0, 1), "end": (0, -1), "reference_edge": (1, 1), "far_edge": (1, -1), "bottom": (2, 1), "top": (2, -1)}


def _corner(part: PlacedBoard, inwards: Mapping[str, float]) -> Point:
    """A point on a board, given by how far it is from three of its faces, one of each pair."""
    board = part.board
    sizes = [size.item() for size in (board.length, board.width, board.thickness)]
    own = [0.0, 0.0, 0.0]
    for face, distance in inwards.items():
        axis, way = _INWARDS[face]
        own[axis] = distance if way == 1 else sizes[axis] - distance
    return tuple((part.rotation @ torch.tensor(own, dtype=torch.float64) + part.position).tolist())
