from __future__ import annotations

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors


def rotation(axis: str, angle: Number) -> Tensor:
    """Return the matrix turning by ``angle`` degrees about "x", "y" or "z".

    Positive angles follow the right-hand rule. Combine turns with ``@``; the
    rightmost is applied first.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unknown axis {axis!r}. Choose from: x, y, z")
    (angle,) = as_tensors(angle)
    radians = torch.deg2rad(angle)
    c, s = torch.cos(radians), torch.sin(radians)
    one, zero = torch.ones_like(c), torch.zeros_like(c)
    entries = {
        "x": (one, zero, zero, zero, c, -s, zero, s, c),
        "y": (c, zero, s, zero, one, zero, -s, zero, c),
        "z": (c, -s, zero, s, c, zero, zero, zero, one),
    }[axis]
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))
