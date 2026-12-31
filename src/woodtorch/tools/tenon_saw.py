from pathlib import Path

from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.cuts import Cut, split
from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class TenonSaw(Tool):
    """A hand saw for straight cuts across a board.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.
    In the model, the blade runs along x with the handle at -x.
    """

    name = "tenon saw"
    use = "Start with a few gentle pulls towards you, then use long, light strokes."
    safety = "Keep your fingers well away from the line."
    cad = MODELS / "tenon_saw.step"

    def __init__(self, kerf: Number, *, cad: str | Path | None = None, label: str = "") -> None:
        super().__init__(cad=cad, label=label)
        (self._kerf,) = as_tensors(kerf)
        require((self._kerf > 0) & self._kerf.isfinite(), "Saw kerf must be positive and finite")
        self._kerf_input = kerf

    @property
    def kerf(self) -> Tensor:
        return self._kerf

    def cut(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> tuple[Board, Board]:
        """Cut through ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. For a cut in any other direction, give a ``Cut`` instead of ``at``.

        The recorded operation is described in ``split``.
        """
        if isinstance(at, Cut):
            if isinstance(angle, Tensor) or angle != 90:
                raise ValueError("Give the angle to the Cut, not to the saw")
            return split(board, at, self._kerf_input)
        return split(board, Cut("top", "start", at, angle), self._kerf_input)
