from pathlib import Path

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.connections import Advice
from woodtorch.cuts import Cut, Practicality, cut_along_grain, cut_depth, split
from woodtorch.tools._mm import _mm
from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class TenonSaw(Tool):
    """A hand saw for short, straight cuts, with a stiff back along the top of its blade.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.

    ``max_depth`` is how much blade there is below the back. The back is thicker than the cut, so
    the saw can go no deeper. ``max_along_grain`` is how far it can sensibly cut along the grain,
    which is a rule of thumb. It is half of ``blade_length`` unless you say otherwise.

    In the model, the blade runs along x with the handle at -x. The usual sizes match it.
    """

    name = "tenon saw"
    use = "Start with a few gentle pulls towards you, then use long, light strokes."
    safety = "Keep your fingers well away from the line."
    cad = MODELS / "tenon_saw.step"

    def __init__(
        self,
        kerf: Number,
        *,
        blade_length: Number = 300.0,
        max_depth: Number = 70.0,
        max_along_grain: Number | None = None,
        cad: str | Path | None = None,
        label: str = "",
    ) -> None:
        super().__init__(cad=cad, label=label)
        (self._kerf,) = as_tensors(kerf)
        self.blade_length, self.max_depth = as_tensors(blade_length, max_depth)
        (self.max_along_grain,) = as_tensors(self.blade_length / 2 if max_along_grain is None else max_along_grain)
        for size, what in (
            (self._kerf, "kerf"), (self.blade_length, "blade length"),
            (self.max_depth, "greatest depth"), (self.max_along_grain, "greatest distance along the grain"),
        ):
            require((size > 0) & size.isfinite(), f"Saw {what} must be positive and finite")
        self._kerf_input = kerf

    @property
    def kerf(self) -> Tensor:
        return self._kerf

    def advice(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> Advice:
        """How well this saw suits a cut, rated by ``Practicality``. Takes the same as ``cut``."""
        cut = self._as_cut(at, angle)
        depth, along = cut_depth(board, cut), cut_along_grain(board, cut)
        too_deep, too_far = depth > self.max_depth, along > self.max_along_grain
        rating = torch.where(too_far, int(Practicality.HARD), int(Practicality.GOOD))
        rating = torch.where(too_deep, int(Practicality.IMPOSSIBLE), rating)
        if bool(too_deep.any()):
            reason = (
                f"This cut is {_mm(depth.max())} deep, but a {self.name} can only go {_mm(self.max_depth.min())} deep, "
                "because the stiff back above its blade won't fit into the cut."
            )
            fix = (
                "Go in through a side where the wood is thinner, use thinner wood, or use a saw without a stiff back, "
                "such as a rip saw along the grain or a panel saw across it."
            )
        elif bool(too_far.any()):
            reason = f"This cut goes {_mm(along.max())} along the grain, which is slow and hard to keep straight with a {self.name}."
            fix = "Use a rip saw, or buy wood that is already the right size."
        else:
            reason, fix = f"A {self.name} suits this cut.", ""
        return Advice(rating, reason, fix, Practicality)

    def cut(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> tuple[Board, Board]:
        """Cut through ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. For a cut in any other direction, give a ``Cut`` instead of ``at``.

        Cuts that this saw can't make are refused. Those that are only hard are made, so see
        ``advice``. The recorded operation is described in ``split``.
        """
        cut = self._as_cut(at, angle)
        advice = self.advice(board, cut)
        if advice.worst is Practicality.IMPOSSIBLE:
            raise ValueError(f"{advice.reason} {advice.fix}")
        return split(board, cut, self._kerf_input)

    @staticmethod
    def _as_cut(at: Number | Cut, angle: Number) -> Cut:
        if not isinstance(at, Cut):
            return Cut("top", "start", at, angle)
        if isinstance(angle, Tensor) or angle != 90:
            raise ValueError("Give the angle to the Cut, not to the saw")
        return at
