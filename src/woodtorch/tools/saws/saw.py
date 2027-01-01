from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board
from woodtorch.connections import Advice
from woodtorch.cuts import DIRECTIONS, Cut, Practicality, split
from woodtorch.tools.tool import Tool


class Saw(Tool):
    """Base class for every saw. Subclasses say which cuts they suit, in ``advice``.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.

    ``by_hand`` says whether the saw moves and the wood is held still. With a machine, the
    wood moves instead.

    ``convenience`` scores each ``Cut.direction``: 3 for what the saw is made for, 2 for what it does
    well, and 1 for what another saw would do more easily. ``rank_saws`` uses it to choose between
    saws that all suit a cut. The scores are rules of thumb. Every kind of saw must have them.
    """

    by_hand: bool = True
    convenience: Mapping[str, int]

    def __init_subclass__(cls, **options: object) -> None:
        """Refuse a new kind of saw that can't be ranked against the others."""
        super().__init_subclass__(**options)
        scores = getattr(cls, "convenience", {})
        if set(scores) != set(DIRECTIONS) or not set(scores.values()) <= {1, 2, 3}:
            raise TypeError(
                f"{cls.__name__} must say how convenient it is for each direction of cut, so that saws can be ranked. "
                'Set convenience to a score from 1 to 3 for each, such as {"across": 2, "along": 1, "through": 1}'
            )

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
        raise NotImplementedError(f"{type(self).__name__} must say which cuts it suits")

    def cut(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> tuple[Board, Board | None]:
        """Cut ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. For a cut in any other direction, give a ``Cut`` instead of ``at``.

        A ``Cut`` with a ``depth`` stops part way. Two of these that meet take a block off the end of
        a board, for a half-lap: one across it (the shoulder) and one into its end (the cheek). The
        first leaves a slot, so ``offcut`` is ``None``. The second gives the block that falls off.

        Cuts that this saw can't make are refused. Those that are only hard are made, so see
        ``advice``. The recorded operation is described in ``split``.
        """
        # TODO: A chisel, to finish a lap. Saws leave the cheek rough, so it is pared flat afterwards, which doesn't
        # change the shape. A chisel can also clear the waste between cuts across the board, which would allow longer
        # laps and laps in the middle. See docs/half-laps.md.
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
