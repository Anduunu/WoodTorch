from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch
from torch import Tensor

from woodtorch.cad import load_model
from woodtorch.mesh import join, vector
from woodtorch.render import Item
from woodtorch.tools import Tool

IDENTITY = torch.eye(3, dtype=torch.float64)


def tool_item(
    tool: Tool,
    position: Tensor,
    rotation: Tensor = IDENTITY,
    *,
    hide: Sequence[str] = (),
    slide: dict[str, Tensor] | None = None,
) -> Item:
    """A tool's CAD model with its working point at ``position``.

    ``slide`` moves parts of the model whose names start with the given text. It can also give
    a move for each triangle.
    """
    parts = []
    for label, mesh in load_model(tool.cad).items():
        if label in hide:
            continue
        scale = tool.part_scale(label)
        if scale != (1.0, 1.0, 1.0):
            mesh = replace(mesh, triangles=mesh.triangles * vector(*scale))
        for start, offset in (slide or {}).items():
            if label.startswith(start):
                mesh = mesh.moved(offset)
        parts.append(mesh)
    return Item(join(parts).moved(position, rotation))
