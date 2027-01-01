from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from woodtorch.clamping import Solid
from woodtorch.mesh import vector
from woodtorch.tools import Workbench


def _bench_top(bench: Workbench, middle: Tensor, sideways: bool) -> Solid:
    """A bench's top, for finding where clamps can go."""
    x, y = bench.top_length / 2, bench.top_width / 2
    if sideways:
        x, y = y, x
    corners = torch.stack([middle + vector(x * a, y * b, 0) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return replace(Solid.around(corners), low=-bench.top_thickness)
