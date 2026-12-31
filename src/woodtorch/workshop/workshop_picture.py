from __future__ import annotations

from collections.abc import Sequence

import torch

from woodtorch.guides import wood
from woodtorch.mesh import block, vector
from woodtorch.placement import rotation
from woodtorch.render import WHITE, Camera, Item, paint
from woodtorch.tools import Tool
from woodtorch.workshop.arranging.arrange import arrange
from woodtorch.workshop.at_rest.shelf_at_rest import shelf_at_rest
from woodtorch.workshop.at_rest.shelf_size import shelf_size
from woodtorch.workshop.at_rest.tool_at_rest import tool_at_rest
from woodtorch.workshop.shelf import SHELF
from woodtorch.workshop.things.tool_thing import tool_thing
from woodtorch.world import Room

_PLASTER = (0.95, 0.94, 0.92)


def workshop_picture(tools: Sequence[Tool], room: Room | None = None, width: int = 1300, height: int = 860) -> bytes:
    """A PNG of a workshop with these tools in it."""
    room = room or Room(2600, 1800, 2500, 200)
    things = {index: tool_thing(tool) for index, tool in enumerate(tools)}
    items = []
    for key, spot in arrange(room, things).items():
        at, turn = vector(spot.x, spot.y, spot.z), rotation("z", spot.turn).double()
        if key == SHELF:
            items.append(wood(shelf_at_rest(shelf_size(room)) @ turn.mT + at))
        else:
            items.append(Item(tool_at_rest(tools[key]).moved(at, turn)))
    x, y, z, thick = (v.item() for v in (room.width, room.depth, room.height, room.wall))
    items += [
        Item(block((0, 0, -40), (x + thick, y + thick, 0), _PLASTER)),
        Item(block((0, y, 0), (x + thick, y + thick, z), _PLASTER)), Item(block((x, 0, 0), (x + thick, y, z), _PLASTER)),
    ]
    camera = Camera(torch.cat([item.mesh.points for item in items]), width, height, margin=12)
    return paint(items, camera, background=WHITE, detail=1)[0]
