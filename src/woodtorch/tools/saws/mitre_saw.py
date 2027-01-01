from __future__ import annotations

from pathlib import Path

import torch

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.connections import Advice
from woodtorch.cuts import Cut, Practicality, cut_depth
from woodtorch.tools.models import MODELS
from woodtorch.tools.saws._mm import _mm
from woodtorch.tools.saws.saw import Saw


class MitreSaw(Saw):
    """A saw in a guide that turns, so that it cuts square or sloping lines without following a pencil line.

    Its own fence and clamp hold the wood, so it needs no bench clamps. It only cuts right through, because nothing
    stops it part way. ``widest_square`` and ``widest_sloping`` are how wide a board it gets across at 90 and at 45 degrees.

    In the model, the wood lies along x against the front of the fence, which is at y = 0. The blade crosses it at
    x = 0, and the parts whose names start with "arm" turn about that point.
    """

    name = "mitre saw"
    use = "Turn it to the angle, hold the wood tight against the fence, and let the guide keep the blade straight."
    safety = "Clamp the wood to the saw, and keep both hands well clear of the blade."
    cad = MODELS / "mitre_saw.step"
    kept = "top"
    convenience = {"across": 3, "along": 1, "through": 1}
    shortest_held = 60.0  # Its clamp needs this much wood beside the cut.

    def __init__(
        self, kerf: Number, *, widest_square: Number = 150.0, widest_sloping: Number = 100.0, max_depth: Number = 90.0,
        cad: str | Path | None = None, label: str = "",
    ) -> None:
        super().__init__(kerf, cad=cad, label=label)
        self.widest_square, self.widest_sloping, self.max_depth = as_tensors(widest_square, widest_sloping, max_depth)
        for size in (self.widest_square, self.widest_sloping, self.max_depth):
            require((size > 0) & size.isfinite(), "Each size of a mitre saw must be positive and finite")

    def advice(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> Advice:
        cut = self._as_cut(at, angle)
        good, no = int(Practicality.GOOD), int(Practicality.IMPOSSIBLE)
        depth = cut_depth(board, cut)
        if cut.depth is not None or cut.direction != "across" or cut.into not in ("top", "bottom"):
            return Advice(
                torch.full_like(depth, no, dtype=torch.long), f"A {self.name} only cuts right through, across a board that lies flat.",
                "Use a tenon saw for this cut.", Practicality,
            )
        (angle,) = as_tensors(cut.angle, like=board.width)
        turned = (angle - 90).abs()
        widest = torch.where(turned < 0.5, self.widest_square, self.widest_sloping)
        fits = (turned <= 45.5) & (board.width <= widest) & (depth <= self.max_depth)
        rating = torch.where(fits, good, no)
        if bool(fits.all()):
            return Advice(rating, f"A {self.name} suits this cut.", "", Practicality)
        if bool((turned > 45.5).any()):
            return Advice(rating, f"A {self.name} only turns to 45 degrees.", "Use a tenon saw for this cut.", Practicality)
        return Advice(
            rating, f"This board is too big for a {self.name}, which gets across {_mm(widest.min())} here.",
            "Use a tenon saw, or a narrower board.", Practicality,
        )
