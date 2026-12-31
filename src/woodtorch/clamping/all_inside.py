from __future__ import annotations

from torch import Tensor


def all_inside(shape: Tensor, points: Tensor) -> Tensor:
    """Which of many points are inside an outline, by more than a hair."""
    edges = shape.roll(-1, 0) - shape
    away = points[..., None, :2] - shape
    crossed = edges[:, 0] * away[..., 1] - edges[:, 1] * away[..., 0]
    return (crossed > 0.1 * edges.norm(dim=-1)).all(-1)
