from __future__ import annotations

import torch

from woodtorch.clamping import ClampSpot
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.mesh import vector
from woodtorch.render import Item


def clamp_item(spot: ClampSpot) -> Item:
    """A clamp, tightened where it holds the wood."""
    return tool_item(
        spot.clamp, spot.point,
        axes(spot.inwards, torch.linalg.cross(vector(0, 0, 1), spot.inwards), vector(0, 0, 1)),
        slide={"upper jaw": vector(0, 0, spot.gap - spot.clamp.model_gap)},
    )
