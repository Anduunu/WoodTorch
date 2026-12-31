from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors


def _as_point(value: Sequence[Number] | Tensor, like: Tensor) -> Tensor:
    """Three numbers as a tensor of shape ``(..., 3)``. Tensors are returned unchanged."""
    if isinstance(value, Tensor):
        return value
    if len(value) != 3:
        raise ValueError("Position must have three coordinates")
    return torch.stack(torch.broadcast_tensors(*as_tensors(*value, like=like)), dim=-1)
