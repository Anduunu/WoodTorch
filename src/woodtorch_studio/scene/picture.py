from __future__ import annotations

from collections.abc import Mapping

import torch

from woodtorch.guides import board_item
from woodtorch.placement import PlacedBoard
from woodtorch.render import Camera, Item, paint
from woodtorch.world import Room, Solid
from woodtorch_studio.scene._mesh import _mesh
from woodtorch_studio.scene.floor_quads import floor_quads
from woodtorch_studio.scene.solid_quads import solid_quads
from woodtorch_studio.scene.wall_quads import wall_quads


def picture(
    room: Room, shapes: Mapping[str, Solid], parts: Mapping[str, PlacedBoard], *, close_up: bool,
    width: int = 900, height: int = 640,
) -> bytes:
    """A PNG of everything, or with ``close_up``, framed on the design."""
    items = [Item(_mesh(floor_quads(room)))] + [Item(_mesh(wall_quads(room, w))) for w in ("back", "right")]
    items += [Item(_mesh(solid_quads(solid))) for solid in shapes.values()]
    boards = [board_item(part) for part in parts.values()]
    framed = boards if close_up and boards else items + boards
    camera = Camera(torch.cat([item.mesh.points for item in framed]), width, height)
    return paint(items + boards, camera, detail=1)[0]
