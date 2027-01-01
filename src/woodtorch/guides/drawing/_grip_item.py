from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.mesh import vector
from woodtorch.render import Item
from woodtorch.tools import Clamp


def _grip_item(clamps: Sequence[Clamp], upper: Tensor, lower: Tensor, inwards: Tensor) -> Item:
    """The first clamp that opens far enough, pressing from ``upper`` towards ``lower``. Its arm reaches ``inwards``."""
    gap = (upper - lower).norm().item()
    clamp = next((one for one in clamps if one.opens >= gap), clamps[-1])
    up, inwards = (upper - lower) / gap, inwards / inwards.norm()
    return tool_item(clamp, lower, axes(inwards, torch.linalg.cross(up, inwards), up), slide={"upper jaw": vector(0, 0, gap - clamp.model_gap)})
