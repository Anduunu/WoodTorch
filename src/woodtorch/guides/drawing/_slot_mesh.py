from __future__ import annotations

import torch

from woodtorch.board import DIMENSION, Slot
from woodtorch.mesh import Mesh, hexahedron
from woodtorch.placement import PlacedBoard

_DARK = (0.25, 0.20, 0.16)
_LEAST = 1.2  # Thinner lines than this are hard to see.
_PROUD = 0.05  # Just outside the wood, so that it shows.


def _slot_mesh(part: PlacedBoard, slot: Slot) -> Mesh:
    """A dark block where a saw stopped part way, just bigger than the slot so that it shows on the surface."""
    board = part.board
    ranges = {name: [-_PROUD, getattr(board, name).item() + _PROUD] for name in ("length", "width", "thickness")}
    for face, near, far in (
        (slot.measured_from, slot.near.item(), slot.far.item()), (slot.into, -_PROUD, slot.depth.item()),
    ):
        size = getattr(board, DIMENSION[face]).item()
        if face in ("end", "far_edge", "top"):
            near, far = size - far, size - near
        ranges[DIMENSION[face]] = [near, far]
    thin = ranges[DIMENSION[slot.measured_from]]
    extra = max(0.0, _LEAST - (thin[1] - thin[0])) / 2
    thin[0], thin[1] = thin[0] - extra, thin[1] + extra
    (x0, x1), (y0, y1), (z0, z1) = ranges["length"], ranges["width"], ranges["thickness"]
    outline = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
    corners = torch.tensor([(x, y, z) for z in (z0, z1) for x, y in outline], dtype=torch.float64)
    return hexahedron(corners @ part.rotation.detach().double().mT + part.position.detach().double(), _DARK)
