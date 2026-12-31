from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor

from woodtorch.mesh import vector
from woodtorch.render.camera import Camera
from woodtorch.render.colours import RED
from woodtorch.render.notes._head import _head


@dataclass(frozen=True, eq=False)
class Turn:
    """A curved arrow for turning something clockwise, seen from above."""

    centre: Tensor
    radius: float

    def points(self) -> list[Tensor]:
        return [self.centre]

    def draw(self, camera: Camera) -> str:
        angles = [math.radians(200 - 250 * i / 24) for i in range(25)]
        ring = [
            camera.spot(self.centre + self.radius * vector(math.cos(a), math.sin(a), 0))
            for a in angles
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in ring)
        (x0, y0), (x1, y1) = ring[-3], ring[-1]
        ends = (x1 + (x1 - x0) * 0.6, y1 + (y1 - y0) * 0.6, x1 - x0, y1 - y0)
        return "".join(
            f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="{width}"/>'
            for colour, width in (("#fff", 7), (RED, 4))
        ) + _head(*ends, 14, RED)
