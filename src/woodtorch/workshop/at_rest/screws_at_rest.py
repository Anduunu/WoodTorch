from __future__ import annotations

from woodtorch.mesh import Mesh, block, join, lathe, vector
from woodtorch.placement import rotation
from woodtorch.workshop.at_rest._colours import _BRASS, _CARD


def screws_at_rest(length: float, diameter: float, count: int) -> Mesh:
    """An open box of screws. It is empty if there are none."""
    width, depth, height, side = max(90.0, length + 30), 74.0, 46.0, 3.0
    x, y = width / 2, depth / 2
    parts = [
        block((-x, -y, 0), (x, y, side), _CARD),
        block((-x, -y, side), (x, -y + side, height), _CARD), block((-x, y - side, side), (x, y, height), _CARD),
        block((-x, -y + side, side), (-x + side, y - side, height), _CARD),
        block((x - side, -y + side, side), (x, y - side, height), _CARD),
    ]
    r = diameter / 2
    screw = lathe([(0.1, 0), (r, diameter), (r, length - diameter), (2 * r, length)], _BRASS, 8)
    for i in range(min(count, 7)):
        turn = rotation("z", (-9, 7, -4, 10, -8, 3, 6)[i]).double() @ rotation("y", 90 if i % 2 else -90).double()
        middle = turn @ vector(0, 0, length / 2)
        at = vector((i % 3 - 1) * 4, (i - 3) * (depth - 26) / 6, height - 3 * r + (i % 2) * r)
        parts.append(screw.moved(at - middle, turn))
    return join(parts)
