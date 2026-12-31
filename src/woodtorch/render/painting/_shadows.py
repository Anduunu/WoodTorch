from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.render.camera import Camera
from woodtorch.render.painting._light import _LIGHT
from woodtorch.render.painting._rasterise import _rasterise


def _shadows(triangles: Tensor, normals: Tensor, points: Tensor) -> Tensor:
    """Which points are hidden from the light by something else."""
    if not len(points):
        return torch.zeros(0, dtype=torch.bool)
    size = 400
    # Only look at what is in the picture, so that close-ups get detailed shadows.
    sun = Camera(points, size, size, margin=4, towards=_LIGHT)
    lit = _rasterise(sun, triangles, 1)
    x, y = sun.flatten(points).long().clamp(0, size - 1).unbind(-1)
    blocker = lit[y, x]
    normal = normals[blocker]
    slope = normal @ sun.towards
    # Skip surfaces that are edge on to the light, where the distance is unreliable.
    clear = (blocker < 0) | (slope.abs() < 0.05)
    slope = torch.where(clear, torch.ones_like(slope), slope)
    gap = ((triangles[blocker, 0] - points) * normal).sum(-1) / slope
    return ~clear & (gap > 5)
