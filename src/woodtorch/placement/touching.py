from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.placement.face import Face


def touching(a: Face, b: Face, tolerance: float = 0.01) -> Tensor:
    """Return whether two faces press flat against each other, for each batch item.

    They must face opposite ways, lie within ``tolerance`` millimetres of the same
    plane, and overlap by more than ``tolerance``. Meeting only along an edge or
    at a corner doesn't count.
    """
    normal = a.normal
    opposed = (normal * b.normal).sum(-1) < 0
    distances = ((b.corners - a.corners[..., :1, :]) * normal.unsqueeze(-2)).sum(-1)
    flat = (distances.abs() <= tolerance).all(-1)

    # Two convex shapes overlap unless a line along one of their sides separates them.
    overlaps = []
    for face in (a, b):
        spans_a, spans_b = a.corners @ face.inward.mT, b.corners @ face.inward.mT
        nearest_end = torch.minimum(spans_a.amax(-2), spans_b.amax(-2))
        furthest_start = torch.maximum(spans_a.amin(-2), spans_b.amin(-2))
        overlaps.append((nearest_end - furthest_start > tolerance).all(-1))
    return opposed & flat & overlaps[0] & overlaps[1]
