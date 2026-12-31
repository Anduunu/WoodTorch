from __future__ import annotations

from torch import Tensor

from woodtorch.tools import Clamp


def _distance(points: Tensor, way: Tensor, screw: Tensor, clamp: Clamp) -> Tensor:
    """How far a screw is from a clamp's arm, which runs back from each of these points."""
    away = screw - points
    along = (away @ -way).clamp(0, clamp.back)
    return (away + along[:, None] * way).norm(dim=-1)
