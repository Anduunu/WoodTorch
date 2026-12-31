from __future__ import annotations

from woodtorch.world import Room
from woodtorch_studio.scene.quad import Quad

FLOOR_THICKNESS = 40.0  # Only for looks.


def floor_quads(room: Room) -> list[Quad]:
    x, y = (room.width + room.wall).item(), (room.depth + room.wall).item()
    low, high = [(px, py, -FLOOR_THICKNESS) for px, py in ((0, 0), (x, 0), (x, y), (0, y))], []
    high = [(px, py, 0.0) for px, py, _ in low]
    sides = [[low[i], low[(i + 1) % 4], high[(i + 1) % 4], high[i]] for i in range(4)]
    return [(quad, "") for quad in (low, high, *sides)]
