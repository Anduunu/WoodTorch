from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def _points(points: Sequence[Sequence[Tensor]]) -> Tensor:
    flat = torch.broadcast_tensors(*(value for point in points for value in point))
    return torch.stack(flat, dim=-1).unflatten(-1, (len(points), 3))
