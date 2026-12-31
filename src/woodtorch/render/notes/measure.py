from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor

from woodtorch.render.camera import Camera
from woodtorch.render.colours import RED
from woodtorch.render.notes._head import _head
from woodtorch.render.notes._text_width import _text_width
from woodtorch.render.notes._write import _write


@dataclass(frozen=True, eq=False)
class Measure:
    """A measurement between two points, drawn to one side of them.

    ``avoid`` has the places of numbered marks, which mustn't hide the text.
    """

    start: Tensor
    end: Tensor
    side: Tensor
    text: str
    gap: float = 20
    avoid: Sequence[Tensor] = ()

    def points(self) -> list[Tensor]:
        return [self.start, self.end]

    def draw(self, camera: Camera) -> str:
        (x0, y0), (x1, y1) = camera.spot(self.start), camera.spot(self.end)
        (sx, sy), (ox, oy) = camera.spot(self.start + self.side), camera.spot(self.start)
        away = math.hypot(sx - ox, sy - oy) or 1
        gx, gy = (sx - ox) / away * self.gap, (sy - oy) / away * self.gap
        ax, ay, bx, by = x0 + gx, y0 + gy, x1 + gx, y1 + gy
        size = math.hypot(bx - ax, by - ay)
        lines = "".join(
            f'<line x1="{a:.1f}" y1="{b:.1f}" x2="{c:.1f}" y2="{d:.1f}" stroke="{RED}" '
            f'stroke-width="{w}"/>'
            for a, b, c, d, w in (
                (x0, y0, x0 + gx * 1.25, y0 + gy * 1.25, 1),
                (x1, y1, x1 + gx * 1.25, y1 + gy * 1.25, 1),
                (ax, ay, bx, by, 1.8),
            )
        )
        if size > 24:
            lines += _head(ax, ay, ax - bx, ay - by, 8, RED) + _head(bx, by, bx - ax, by - ay, 8, RED)
        # Short measurements have their text beside the line instead of on it.
        shift = 0 if size > _text_width(self.text) + 30 else 1
        # Otherwise it goes off centre, because letters are usually in the middle.
        along = 0.5 if shift else 0.3
        tx = ax + (bx - ax) * along + gx * 0.8 * shift
        ty = ay + (by - ay) * along + gy * 0.8 * shift
        half = _text_width(self.text) / 2 + 6
        marks = [camera.spot(point) for point in self.avoid]
        # A mark's number is above its cross.
        if shift and any(abs(tx - x) < half + 10 and -40 < ty - y < 18 for x, y in marks):
            # Go past the end of the line instead.
            dx, dy = (bx - ax) / (size or 1), (by - ay) / (size or 1)
            tx, ty = bx + dx * (half + 6), by + dy * (half + 6)
        tx = min(max(tx, half), camera.width - half)
        return lines + _write(tx, min(max(ty, 12), camera.height - 12), self.text)
