from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape

import torch
from torch import Tensor

from woodtorch.render.camera import Camera
from woodtorch.render.colours import INK, PAPER
from woodtorch.render.item import Item
from woodtorch.render.notes._spread_out import _spread_out
from woodtorch.render.notes.note import Note
from woodtorch.render.painting.paint import paint


@dataclass(frozen=True, eq=False)
class Scene:
    """Items and notes, framed around ``focus`` or, if it is empty, everything."""

    items: Sequence[Item]
    notes: Sequence[Note] = ()
    focus: Sequence[Tensor] = field(default_factory=tuple)
    floor: float | None = None  # The height of a surface to cast shadows on.

    def svg(
        self, width: int, height: int, title: str, *, margin: float = 34,
        background: Sequence[float] = PAPER, smallest: float = 150,
    ) -> str:
        points = [p.reshape(-1, 3) for p in self.focus] or [i.mesh.points for i in self.items]
        points += [p.reshape(-1, 3) for note in self.notes for p in note.points()]
        camera = Camera(
            torch.cat(points).detach().double(), width, height, margin=margin, smallest=smallest
        )
        png, spots = paint(self.items, camera, background=background, floor=self.floor)
        _spread_out(spots)
        labels = "".join(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{8 + 2.5 * len(label):.1f}" fill="#fffdf8" '
            f'stroke="{INK}" stroke-width="1.2"/><text x="{x:.1f}" y="{y + 6:.1f}" '
            f'font-size="20" text-anchor="middle" fill="{INK}">{escape(label)}</text>'
            for label, (x, y) in ((k.split("#")[0], v) for k, v in spots.items())
        )
        data = base64.b64encode(png).decode()
        return (
            f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
            f'aria-label="{escape(title, quote=True)}"><image width="{width}" height="{height}" '
            f'href="data:image/png;base64,{data}"/>{labels}'
            f'{"".join(note.draw(camera) for note in self.notes)}</svg>'
        )
