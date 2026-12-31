from __future__ import annotations

from torch import Tensor

from woodtorch.placement._faces import _FACES
from woodtorch.placement.face import Face
from woodtorch.placement.placed_board import PlacedBoard
from woodtorch.placement.touching import touching


def contacts(
    a: PlacedBoard, b: PlacedBoard, tolerance: float = 0.01
) -> dict[tuple[str, str], Tensor]:
    """Return the pairs of face names that touch, ``a``'s first.

    Each value says which batch items touch. Pairs that never touch are left out.
    This doesn't detect boards that pass through each other.
    """
    # Compare all the faces at once, in two extra dimensions, because it is much faster.
    of_a, of_b = a.every_face, b.every_face
    every_a = Face(of_a.corners.unsqueeze(-3), of_a.grain.unsqueeze(-2))
    every_b = Face(of_b.corners.unsqueeze(-4), of_b.grain.unsqueeze(-3))
    result = touching(every_a, every_b, tolerance)
    names = list(_FACES)
    found = result.flatten(0, -3).any(0) if result.dim() > 2 else result
    return {(names[i], names[j]): result[..., i, j] for i, j in found.nonzero().tolist()}
