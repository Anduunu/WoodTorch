import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors
from woodtorch.board import DIMENSION, OPPOSITE, Board
from woodtorch.connections import Advice
from woodtorch.cuts import Cut, Practicality, cut_depth, split
from woodtorch.tools.models import MODELS
from woodtorch.tools.saws.saw import Saw

_PARALLEL = 0.01  # Degrees. Anything closer than this is as good as parallel.


class BandSaw(Saw):
    """A machine with a loop of blade that runs down through a table. The wood is pushed past it.

    It always has a fence, and every cut uses it: one side of the board slides along the fence,
    so the cut is parallel to that side, and it can't be further away than the fence reaches.

    In the model, the teeth are at the origin, level with the top of the table, and face the
    front (-y). The column is on the left (-x). The parts whose names start with "fence" slide
    along x. As modelled, the fence is 100 mm to the left of the blade.

    Instructions can't explain how to use one yet. Nothing checks that fingers stay clear of the
    blade, or when a push stick is needed: see the TODO in ``find_hold``.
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
    convenience = {"across": 1, "along": 3, "through": 3}  # Long boards are awkward to slide sideways.
    fence_reach = 300.0
    max_thickness = 150.0
    sizes = {"fence_reach": "Furthest the fence goes from the blade", "max_thickness": "Thickest wood it can cut"}

    def advice(self, board: Board, at: Number | Cut, angle: Number = 90.0) -> Advice:
        cut = self._as_cut(at, angle)
        if cut.depth is not None:
            return self._rate(cut, *self._part_way(board, cut))
        sides, height = split(board, cut, self._kerf_input), cut_depth(board, cut)
        if cut.direction == "across":
            # A sloping cut needs an end that slopes the same way. The fence is set square to the blade.
            slope = sides[0].made_by.params[1]
            parallel = [(side.end_angle - side.start_angle).abs() < _PARALLEL for side in sides]
            away = [side.length * torch.sin(torch.deg2rad(slope)) for side in sides]
        else:
            away = [side.width if cut.direction == "along" else side.thickness for side in sides]
            parallel = [torch.ones_like(distance, dtype=torch.bool) for distance in away]
        return self._rate(cut, parallel, away, height)

    @staticmethod
    def _part_way(board: Board, cut: Cut) -> tuple[list[Tensor], list[Tensor], Tensor]:
        """As for a whole cut, but the teeth start at the face that the cut goes into, so the wood stands on another."""
        (at,) = as_tensors(cut.at, like=board.length)
        faces = (cut.measured_from, OPPOSITE[cut.measured_from])
        parallel = [
            (getattr(board, f"{face}_angle") - 90).abs() < _PARALLEL if cut.direction == "across" else torch.ones_like(at, dtype=torch.bool)
            for face in faces
        ]
        (height,) = {"length", "width", "thickness"} - {DIMENSION[cut.into], DIMENSION[cut.measured_from]}
        return parallel, [at, getattr(board, DIMENSION[cut.measured_from]) - at], getattr(board, height)

    def _rate(self, cut: Cut, parallel: list[Tensor], away: list[Tensor], height: Tensor) -> Advice:
        """``parallel`` and ``away`` say whether each side can go against the fence, and how far that is from the blade."""
        too_thick = height > self.max_thickness
        # Either side can go against the fence.
        unguided = ~(parallel[0] | parallel[1])
        too_far = ~((parallel[0] & (away[0] <= self.fence_reach)) | (parallel[1] & (away[1] <= self.fence_reach)))
        impossible = too_thick | unguided | too_far
        rating = torch.where(impossible, int(Practicality.IMPOSSIBLE), int(Practicality.GOOD))
        side = {"across": "end", "along": "edge", "through": "face"}[cut.direction]
        if bool(too_thick.any()):
            reason = f"This wood is too thick for the {self.name}. Only {self.max_thickness:g} mm fits under its guides."
            fix = "Use thinner wood, or a hand saw."
        elif bool(unguided.any()):
            reason = f"The {self.name}'s fence can't guide this cut, because it isn't parallel to either end of the board."
            fix = "Trim an end to the same angle with a hand saw first, or make this cut with a hand saw."
        elif bool(too_far.any()):
            reason = (
                f"This cut is too far from the {side} of the board for the {self.name}. Its fence only reaches "
                f"{self.fence_reach:g} mm from the blade."
            )
            fix = f"Cut nearer to an {side}, or use a hand saw." if side != "face" else "Use a hand saw."
        else:
            reason, fix = f"A {self.name} suits this cut.", ""
        return Advice(rating, reason, fix, Practicality)
