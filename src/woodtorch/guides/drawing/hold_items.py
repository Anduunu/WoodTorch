from __future__ import annotations

from woodtorch.guides.drawing._peg_moves import _peg_moves
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.clamp_item import clamp_item
from woodtorch.guides.drawing.tool_item import IDENTITY, tool_item
from woodtorch.holding import Hold
from woodtorch.mesh import vector
from woodtorch.render import Item

_PEGS = ("front pegs", "back pegs")


def hold_items(hold: Hold, width: float) -> list[Item]:
    """The bench, and whatever holds a board of this width on it."""
    if hold.pegs:
        grip = {name: _peg_moves(hold, name, side * width / 2) for name, side in zip(_PEGS, (-1, 1))}
        return [tool_item(hold.bench, hold.middle, slide=grip)]
    turned = axes(vector(0, 1, 0), vector(-1, 0, 0), vector(0, 0, 1)) if hold.sideways else IDENTITY
    return [tool_item(hold.bench, hold.middle, turned, hide=_PEGS), *(clamp_item(spot) for spot in hold.spots)]
