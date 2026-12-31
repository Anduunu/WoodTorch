from __future__ import annotations

import math

from torch import Tensor

from woodtorch.guides.drawing.axes import axes
from woodtorch.mesh import vector


def _tip(degrees: float) -> Tensor:
    """Tip a saw so that its far end is lower than its handle."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return axes(vector(c, 0, -s), vector(0, 1, 0), vector(s, 0, c))
