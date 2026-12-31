from __future__ import annotations

from collections.abc import Sequence

from torch import Tensor

from woodtorch.board import Board
from woodtorch.placement import PlacedBoard


def shelf_at_rest(size: Sequence[float]) -> Tensor:
    """The corners of the shelf that ``arrange`` puts up."""
    return PlacedBoard(Board(*size, "pine"), (-size[0] / 2, -size[1], 0)).corners.double()
