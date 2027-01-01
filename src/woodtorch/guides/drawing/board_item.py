from __future__ import annotations

from dataclasses import replace

import torch

from woodtorch.guides.colours import BRIGHT, BRIGHT_END, PALE, PALE_END
from woodtorch.guides.drawing._slot_mesh import _slot_mesh
from woodtorch.guides.drawing.wood import wood
from woodtorch.mesh import flat_faces, join
from woodtorch.placement import PlacedBoard
from woodtorch.render import Item


def board_item(part: PlacedBoard, label: str = "", *, bright: bool = True) -> Item:
    """A board where it is placed, with any laps cut out of it. Slots are drawn as dark lines."""
    slots = [_slot_mesh(part, slot) for slot in part.board.slots]
    if not part.board.laps:
        item = wood(part.corners, label, bright=bright)
        return replace(item, mesh=join([item.mesh, *slots])) if slots else item
    side, end = (BRIGHT, BRIGHT_END) if bright else (PALE, PALE_END)
    colours = [end if name.startswith(("start", "end", "shoulder")) else side for name in part.faces]
    mesh = flat_faces(part.every_face.corners, torch.tensor(colours, dtype=torch.float64))
    return Item(join([mesh, *slots]), label, look="wood")
