from __future__ import annotations

from collections.abc import Mapping

import torch

from woodtorch.placement import PlacedBoard


def _bounds(parts: Mapping[str, PlacedBoard]) -> tuple[list[float], list[float]]:
    corners = torch.cat([part.corners for part in parts.values()])
    return corners.amin(0).tolist(), corners.amax(0).tolist()
