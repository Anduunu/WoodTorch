import torch

from woodtorch._tensors import Number, require
from woodtorch.board import Board
from woodtorch.tools.models import MODELS
from woodtorch.tools.saws.saw import Saw

_PARALLEL = 0.01  # Degrees. Anything closer than this is as good as parallel.


class BandSaw(Saw):
    """A machine with a loop of blade that runs down through a table. The wood is pushed past it.

    It always has a fence, and every cut uses it: one end of the board slides along the fence,
    so the cut is parallel to that end, and that side can't be longer than the fence reaches.

    In the model, the teeth are at the origin, level with the top of the table, and face the
    front (-y). The column is on the left (-x). The parts whose names start with "fence" slide
    along x. As modelled, the fence is 100 mm to the left of the blade.

    Instructions can't explain how to use one yet.
    """

    name = "band saw"
    use = (
        "Lock the fence at the length you need, and lower the guides to just above the wood. Let the blade reach full "
        "speed, then push the wood slowly along the fence."
    )
    safety = (
        "Keep your fingers out of line with the blade, and use a push stick near the end of the cut. Wear eye protection, "
        "but no gloves or loose sleeves. Read the machine's manual first."
    )
    cad = MODELS / "band_saw.step"
    kept = "floor"
    by_hand = False
    fence_reach = 300.0
    max_thickness = 150.0
    sizes = {"fence_reach": "Furthest the fence goes from the blade", "max_thickness": "Thickest wood it can cut"}

    def cut(self, board: Board, at: Number, angle: Number = 90.0) -> tuple[Board, Board]:
        """As ``Saw.cut``, but refuses cuts that can't be made against the fence."""
        piece, offcut = super().cut(board, at, angle)
        require(
            board.thickness <= self.max_thickness,
            f"This wood is too thick for the {self.name}. Only {self.max_thickness:g} mm fits under its guides. "
            "Use thinner wood, or a hand saw",
        )
        # Either side can go against the fence, if its two ends are parallel.
        parallel = [(side.end_angle - side.start_angle).abs() < _PARALLEL for side in (piece, offcut)]
        require(
            parallel[0] | parallel[1],
            f"The {self.name}'s fence can't guide this cut, because it isn't parallel to either end of the board. "
            "Trim an end to the same angle with a hand saw first, or make this cut with a hand saw",
        )
        # How far the fence is from the blade, measured square to the blade.
        reaches = [side.length * torch.sin(torch.deg2rad(piece.end_angle)) <= self.fence_reach for side in (piece, offcut)]
        require(
            (parallel[0] & reaches[0]) | (parallel[1] & reaches[1]),
            f"This cut is too far from the end of the board for the {self.name}. Its fence only reaches {self.fence_reach:g} mm "
            "from the blade. Cut nearer to an end, or use a hand saw",
        )
        return piece, offcut
