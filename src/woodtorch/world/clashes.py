from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import Tensor

from woodtorch.placement import PlacedBoard
from woodtorch.placement._faces import _FACES
from woodtorch.world.clash import Clash
from woodtorch.world.solids._box_edges import _BOX_EDGES
from woodtorch.world.solids.overlap import overlap
from woodtorch.world.solids.solid import Solid


def clashes(
    parts: Mapping[str, PlacedBoard],
    obstacles: Mapping[str, Solid] | None = None,
    tolerance: float = 0.05,
    *,
    among_parts: bool = True,
) -> list[Clash]:
    """Find boards that pass through each other, or through ``obstacles``.

    ``depth`` is for the worst piece of an obstacle made of several. Use
    ``among_parts=False`` to look only at the obstacles.
    """
    if not parts:
        return []
    names, found = list(parts), []
    # All boards are the same kind of solid, so compare them at once. It is much faster.
    boards = torch.stack(torch.broadcast_tensors(*(part.corners for part in parts.values())), -3)
    rows = Solid(boards.unsqueeze(-3), tuple(_FACES.values()), _BOX_EDGES)
    columns = Solid(boards.unsqueeze(-4), rows.faces, rows.edges)

    def note(depth: Tensor, part: str, other: str) -> None:
        if bool((depth > tolerance).any()):
            found.append(Clash(part, other, depth))

    between = overlap(rows, columns) if among_parts else None
    for i, name in enumerate(names if among_parts else ()):
        for j in range(i + 1, len(names)):
            note(between[..., i, j], name, names[j])
    for other, solid in (obstacles or {}).items():
        corners = solid.corners if solid.pieces else solid.corners.unsqueeze(-3)
        depth = overlap(rows, Solid(corners.unsqueeze(-4), solid.faces, solid.edges)).amax(-1)
        for i, name in enumerate(names):
            note(depth[..., i], name, other)
    return found
