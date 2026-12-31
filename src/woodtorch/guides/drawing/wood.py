from __future__ import annotations

from torch import Tensor

from woodtorch.guides.colours import BRIGHT, BRIGHT_END, PALE, PALE_END
from woodtorch.mesh import hexahedron
from woodtorch.render import Item


def wood(corners: Tensor, label: str = "", *, bright: bool = True) -> Item:
    colours = (BRIGHT, BRIGHT_END) if bright else (PALE, PALE_END)
    return Item(hexahedron(corners, *colours), label, look="wood")
