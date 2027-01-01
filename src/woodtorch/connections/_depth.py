from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.connections._depth_past_laps import _depth_past_laps
from woodtorch.placement import PlacedBoard


def _depth(part: PlacedBoard, point: Tensor, direction: Tensor) -> Tensor:
    """Distance from ``point``, on or in the board, to where ``direction`` leaves it."""
    if part.board.laps:
        return _depth_past_laps(part, point, direction)
    faces = part.every_face
    speed = (faces.normal * direction.unsqueeze(-2)).sum(-1)
    gap = (faces.normal * (faces.corners[..., 0, :] - point.unsqueeze(-2))).sum(-1)
    leaves = speed > 1e-6
    # Swap in a safe divisor first, so unused faces can't produce NaN gradients.
    distance = gap / torch.where(leaves, speed, torch.ones_like(speed))
    return torch.where(leaves, distance, torch.full_like(distance, torch.inf)).amin(-1)
