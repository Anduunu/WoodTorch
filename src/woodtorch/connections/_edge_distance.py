from __future__ import annotations

from torch import Tensor

from woodtorch.placement import Face


def _edge_distance(face: Face, point: Tensor) -> Tensor:
    """Distance from ``point`` to the nearest side of ``face``. Negative is outside."""
    return ((point.unsqueeze(-2) - face.corners) * face.inward).sum(-1).amin(-1)
