from __future__ import annotations

import math
from dataclasses import dataclass

from torch import Tensor

from woodtorch.render.camera import Camera
from woodtorch.render.colours import RED


@dataclass(frozen=True, eq=False)
class Arrow:
    """A fat arrow showing which way something moves."""

    start: Tensor
    end: Tensor

    def points(self) -> list[Tensor]:
        return [self.start, self.end]

    def draw(self, camera: Camera) -> str:
        (x0, y0), (x1, y1) = camera.spot(self.start), camera.spot(self.end)
        length = math.hypot(x1 - x0, y1 - y0) or 1
        dx, dy = (x1 - x0) / length, (y1 - y0) / length
        head = min(16.0, length * 0.6)
        outline = [
            (along * dx - across * dy + x0, along * dy + across * dx + y0)
            for along, across in (
                (0, 4), (length - head, 4), (length - head, 10), (length, 0),
                (length - head, -10), (length - head, -4), (0, -4),
            )
        ]
        path = " ".join(f"{x:.1f},{y:.1f}" for x, y in outline)
        return f'<polygon points="{path}" fill="{RED}" stroke="#fff" stroke-width="1.5"/>'
