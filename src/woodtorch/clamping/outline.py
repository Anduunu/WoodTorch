from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.clamping._cross import _cross


# Shapes seen from above.


def outline(corners: Tensor) -> Tensor:
    """The convex outline of some points seen from above, anticlockwise."""
    points = sorted({(round(p[0], 4), round(p[1], 4)) for p in corners.tolist()})

    def half(sequence):
        chain = []
        for p in sequence:
            while len(chain) > 1 and _cross(chain[-2], chain[-1], p) <= 0:
                chain.pop()
            chain.append(p)
        return chain[:-1]

    return torch.tensor(half(points) + half(reversed(points)), dtype=torch.float64)
