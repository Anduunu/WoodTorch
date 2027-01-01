from __future__ import annotations

import torch

from woodtorch.guides.colours import BRIGHT, BRIGHT_END, PALE, PALE_END
from woodtorch.guides.drawing.wood import wood
from woodtorch.mesh import flat_faces
from woodtorch.placement import PlacedBoard
from woodtorch.render import Item


def board_item(part: PlacedBoard, label: str = "", *, bright: bool = True) -> Item:
    """A board where it is placed, with any laps cut out of it."""
    if not part.board.laps:
        return wood(part.corners, label, bright=bright)
    side, end = (BRIGHT, BRIGHT_END) if bright else (PALE, PALE_END)
    colours = [end if name.startswith(("start", "end", "shoulder")) else side for name in part.faces]
    return Item(flat_faces(part.every_face.corners, torch.tensor(colours, dtype=torch.float64)), label, look="wood")
