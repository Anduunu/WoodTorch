from __future__ import annotations

from dataclasses import dataclass
from html import escape

from torch import Tensor

from woodtorch.render.camera import Camera
from woodtorch.render.colours import RED


@dataclass(frozen=True, eq=False)
class Mark:
    """A pencilled cross, with an optional number."""

    point: Tensor
    text: str = ""

    def points(self) -> list[Tensor]:
        return [self.point]

    def draw(self, camera: Camera) -> str:
        x, y = camera.spot(self.point)
        cross = "".join(
            f'<path d="M{x - 5:.1f} {y - 5:.1f}l10 10m0 -10l-10 10" stroke="{c}" stroke-width="{w}"/>'
            for c, w in (("#fff", 5), (RED, 2.5))
        )
        if not self.text:
            return cross
        # In a red dot, so that it can't be read as part of a measurement beside it.
        return cross + (
            f'<circle cx="{x:.1f}" cy="{y - 17:.1f}" r="8.5" fill="{RED}" stroke="#fffdf8" '
            f'stroke-width="1.5"/><text x="{x:.1f}" y="{y - 11.5:.1f}" font-size="17" '
            f'text-anchor="middle" fill="#fff">{escape(self.text)}</text>'
        )
