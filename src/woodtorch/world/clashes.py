from __future__ import annotations

from collections.abc import Mapping
from itertools import accumulate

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
    # Every board is made of the same kind of solid, so compare them at once. It is much faster.
    solids = {name: part.solids.unbind(-3) for name, part in parts.items()}
    boards = torch.stack(torch.broadcast_tensors(*(one for own in solids.values() for one in own)), -3)
    ends = list(accumulate(len(own) for own in solids.values()))
    own = [slice(end - len(one), end) for end, one in zip(ends, solids.values())]  # Which solids are each board's.
    rows = Solid(boards.unsqueeze(-3), tuple(_FACES.values()), _BOX_EDGES)
    columns = Solid(boards.unsqueeze(-4), rows.faces, rows.edges)

    def note(depth: Tensor, part: str, other: str) -> None:
        if bool((depth > tolerance).any()):
            found.append(Clash(part, other, depth))

    between = overlap(rows, columns) if among_parts else None
    for i, name in enumerate(names if among_parts else ()):
        for j in range(i + 1, len(names)):
            note(between[..., own[i], own[j]].flatten(-2).amax(-1), name, names[j])
    for other, solid in (obstacles or {}).items():
        corners = solid.corners if solid.pieces else solid.corners.unsqueeze(-3)
        depth = overlap(rows, Solid(corners.unsqueeze(-4), solid.faces, solid.edges)).amax(-1)
        for i, name in enumerate(names):
            note(depth[..., own[i]].amax(-1), name, other)
    return found
