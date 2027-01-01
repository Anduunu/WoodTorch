from __future__ import annotations

import torch
from torch import Tensor

from woodtorch.guides.drawing._tip import _tip
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.lean import lean
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.jobs import Spot
from woodtorch.mesh import vector
from woodtorch.render import Item
from woodtorch.tools import MitreSaw, Pencil, TapeMeasure, TenonSaw, Tool, TrySquare


def _spot_item(tool: Tool, spot: Spot, turn: Tensor) -> Item:
    """A tool at work. Each model points away from the wood along z, and lies or moves along x. A try square's blade lies along y."""
    point, away, along = turn @ vector(*spot.point), turn @ vector(*spot.away), turn @ vector(*spot.along)
    if isinstance(tool, Pencil):
        return tool_item(tool, point, lean(vector(1, 0.3, 0), 28))
    if isinstance(tool, (TapeMeasure, MitreSaw)):
        return tool_item(tool, point)
    away = away / away.norm()
    along = along - away * (along @ away)
    if along.norm() < 1e-6:
        along = torch.linalg.cross(away, vector(0, 1, 0) if abs(away[1].item()) < 0.9 else vector(1, 0, 0))
    along = along / along.norm()
    if isinstance(tool, TenonSaw) and along[1].item() < -0.1:
        along = -along  # Its handle is towards the person, who stands in front.
    if isinstance(tool, TrySquare):
        return tool_item(tool, point, axes(torch.linalg.cross(along, away), along, away))
    turned = axes(along, torch.linalg.cross(away, along), away)
    return tool_item(tool, point, turned @ _tip(8) if isinstance(tool, TenonSaw) else turned)
