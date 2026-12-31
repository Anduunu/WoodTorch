from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.clamping._cross import _cross
from woodtorch.clamping.outline import outline


def shared_area(a: Tensor, b: Tensor) -> Tensor:
    """Clip one level outline by another."""
    height = a[0, 2].item()
    shape = [tuple(p) for p in outline(a).tolist()]
    edges = outline(b).tolist()
    for start, end in zip(edges, edges[1:] + edges[:1]):
        clipped = []
        for p, q in zip(shape, shape[1:] + shape[:1]):
            dp, dq = _cross(start, end, p), _cross(start, end, q)
            if dp >= 0:
                clipped.append(p)
            if dp * dq < 0:
                t = dp / (dp - dq)
                clipped.append((p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])))
        shape = clipped
    return torch.tensor([(x, y, height) for x, y in shape], dtype=torch.float64).reshape(-1, 3)
