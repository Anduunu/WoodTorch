from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.placement import Face, PlacedBoard
from woodtorch.placement._faces import _FACE_CORNERS


def _depth_past_laps(part: PlacedBoard, point: Tensor, direction: Tensor) -> Tensor:
    """As ``_depth``, for a board with laps. It stops where the wood does, even if there is more beyond a gap."""
    solids = part.solids
    faces = Face(solids[..., _FACE_CORNERS, :], part.rotation[..., None, None, :, 0])
    speed = (faces.normal * direction[..., None, None, :]).sum(-1)
    gap = (faces.normal * (faces.corners[..., 0, :] - point[..., None, None, :])).sum(-1)
    leaves, enters = speed > 1e-6, speed < -1e-6
    # Swap in a safe divisor first, so unused faces can't produce NaN gradients.
    distance = gap / torch.where(leaves | enters, speed, torch.ones_like(speed))
    last = torch.where(leaves, distance, torch.full_like(distance, torch.inf)).amin(-1)
    first = torch.where(enters, distance, torch.full_like(distance, -torch.inf)).amax(-1)
    misses = (~leaves & ~enters & (gap < -1e-6)).any(-1)

    # Carry on from each solid into the next, if they touch.
    depth = torch.zeros_like(last[..., 0])
    for _ in range(solids.shape[-3]):
        now = depth.unsqueeze(-1)
        carries_on = ~misses & (first <= now + 1e-6) & (last > now)
        depth = torch.where(carries_on, last, now).amax(-1)
    return depth
