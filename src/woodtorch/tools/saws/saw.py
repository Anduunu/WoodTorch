from __future__ import annotations

from pathlib import Path

from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.connections import Advice
from woodtorch.cuts import Cut, Practicality, split
from woodtorch.tools.tool import Tool


class Saw(Tool):
    """Base class for every saw. Subclasses say which cuts they suit, in ``advice``.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.

    ``by_hand`` says whether the saw moves and the wood is held still. With a machine, the
    wood moves instead.
    """

    by_hand: bool = True

    def __init__(self, kerf: Number, *, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(cad=cad, label=label, **sizes)
        (self._kerf,) = as_tensors(kerf)
        require((self._kerf > 0) & self._kerf.isfinite(), "Saw kerf must be positive and finite")
        self._kerf_input = kerf

    @property
    def kerf(self) -> Tensor:
        return self._kerf

    def advice(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> Advice:
        """How well this saw suits a cut, rated by ``Practicality``. Takes the same as ``cut``.

        This is only about the saw. ``holding`` says whether the wood can be held for it.
        """
        # TODO: Rank how convenient each cut is, so that someone with several saws is told to use the easiest.
        # GOOD, HARD and IMPOSSIBLE can't choose between two saws that both suit a cut. For example, a mitre saw is
        # easier for cutting a board to length, and a bandsaw for cutting along it. Then let a project have several saws.
        raise NotImplementedError(f"{type(self).__name__} must say which cuts it suits")

    def cut(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> tuple[Board, Board]:
        """Cut through ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. For a cut in any other direction, give a ``Cut`` instead of ``at``.

        Cuts that this saw can't make are refused. Those that are only hard are made, so see
        ``advice``. The recorded operation is described in ``split``.
        """
        cut = self._as_cut(at, angle)
        pieces = split(board, cut, self._kerf_input)
        advice = self.advice(board, cut)
        if advice.worst is Practicality.IMPOSSIBLE:
            raise ValueError(f"{advice.reason} {advice.fix}")
        return pieces

    @staticmethod
    def _as_cut(at: Number | Cut, angle: Number) -> Cut:
        if not isinstance(at, Cut):
            return Cut("top", "start", at, angle)
        if isinstance(angle, Tensor) or angle != 90:
            raise ValueError("Give the angle to the Cut, not to the saw")
        return at
