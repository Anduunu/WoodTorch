from __future__ import annotations

import torch

from woodtorch.guides import axes, tool_item
from woodtorch.mesh import Mesh, join, lathe, vector
from woodtorch.placement import rotation
from woodtorch.tools import Tool
from woodtorch.workshop.at_rest._colours import _STEEL
from woodtorch.workshop.at_rest._rest import _rest


def _hanging(tool: Tool) -> Mesh:
    """A tool on its peg. Flat ones, such as a ruler, hang lengthways against the wall."""
    mesh = tool_item(tool, vector(0, 0, 0)).mesh
    low, high = mesh.bounds
    long, wide, thick = (high - low).tolist()
    if thick < min(long, wide):
        down, back = vector(0, 0, -1), vector(0, 1, 0)
        if long > wide:
            turn = axes(down, torch.linalg.cross(back, down), back)
        else:
            turn = axes(torch.linalg.cross(down, back), down, back)
        mesh = tool_item(tool, vector(0, 0, 0), turn).mesh
    mesh = _rest(mesh, True).moved(vector(0, -4, 0))
    points = mesh.points
    top = points[:, 2].max().item()
    highest = points[points[:, 2] > top - 3][:, 0]
    middle = ((highest.min() + highest.max()) / 2).item()
    peg = lathe([(5, 0), (5, 34)], _STEEL, 12).moved(vector(middle, 0, top + 5), rotation("x", 90).double())
    return join([mesh, peg])
