"""Boards positioned in 3D, and which of their faces touch."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, remembered, require
from woodtorch.board import Board, cot_degrees

# Corner numbers for each face, anticlockwise seen from outside. Corners 0-3 are
# on the bottom (z = 0): start and end of the reference edge, then end and start
# of the far edge. Corners 4-7 are directly above them.
_FACES = {
    "bottom": (0, 3, 2, 1),
    "top": (4, 5, 6, 7),
    "reference_edge": (0, 1, 5, 4),
    "far_edge": (3, 7, 6, 2),
    "start": (0, 4, 7, 3),
    "end": (1, 2, 6, 5),
}
_FACE_CORNERS = [list(corners) for corners in _FACES.values()]


def rotation(axis: str, angle: Number) -> Tensor:
    """Return the matrix turning by ``angle`` degrees about "x", "y" or "z".

    Positive angles follow the right-hand rule. Combine turns with ``@``; the
    rightmost is applied first.
    """
    if axis not in ("x", "y", "z"):
        raise ValueError(f"Unknown axis {axis!r}. Choose from: x, y, z")
    (angle,) = as_tensors(angle)
    radians = torch.deg2rad(angle)
    c, s = torch.cos(radians), torch.sin(radians)
    one, zero = torch.ones_like(c), torch.zeros_like(c)
    entries = {
        "x": (one, zero, zero, zero, c, -s, zero, s, c),
        "y": (c, zero, s, zero, one, zero, -s, zero, c),
        "z": (c, -s, zero, s, c, zero, zero, zero, one),
    }[axis]
    return torch.stack(entries, dim=-1).unflatten(-1, (3, 3))


def _as_point(value: Sequence[Number] | Tensor, like: Tensor) -> Tensor:
    """Three numbers as a tensor of shape ``(..., 3)``. Tensors are returned unchanged."""
    if isinstance(value, Tensor):
        return value
    if len(value) != 3:
        raise ValueError("Position must have three coordinates")
    return torch.stack(torch.broadcast_tensors(*as_tensors(*value, like=like)), dim=-1)


@dataclass(frozen=True, eq=False)
class Face:
    """A flat, four-sided face.

    ``corners`` has shape ``(..., 4, 3)``. ``grain`` is a unit vector along the
    wood grain, with shape ``(..., 3)``.
    """

    corners: Tensor
    grain: Tensor

    @remembered(lambda face: (face.corners,))
    def normal(self) -> Tensor:
        """Unit vector pointing out of the wood."""
        first = self.corners[..., 1, :] - self.corners[..., 0, :]
        second = self.corners[..., 2, :] - self.corners[..., 1, :]
        return torch.nn.functional.normalize(torch.linalg.cross(first, second), dim=-1)

    @remembered(lambda face: (face.corners,))
    def inward(self) -> Tensor:
        """Unit vectors in the plane of the face, pointing in from each side: ``(..., 4, 3)``."""
        sides = self.corners.roll(-1, dims=-2) - self.corners
        across = torch.linalg.cross(self.normal.unsqueeze(-2).expand_as(sides), sides)
        return torch.nn.functional.normalize(across, dim=-1)

    @property
    def end_grain(self) -> Tensor:
        """How much the grain runs into the face: 0 is long grain, 1 is end grain."""
        return (self.normal * self.grain).sum(-1).abs()


def _made_from(part: PlacedBoard) -> tuple[Tensor, ...]:
    board = part.board
    return (
        part.position, part.rotation, board.length, board.width, board.thickness, board.start_angle, board.end_angle,
    )


class PlacedBoard:
    """A board at a position in 3D. Never modified.

    In the board's own frame, x runs along the reference edge, y across the width
    and z through the thickness. The board is turned by ``rotation``, a matrix of
    shape ``(..., 3, 3)``, then its origin is moved to ``position``: three
    numbers, or a tensor of shape ``(..., 3)``.
    """

    def __init__(
        self,
        board: Board,
        position: Sequence[Number] | Tensor = (0.0, 0.0, 0.0),
        rotation: Tensor | None = None,
    ) -> None:
        dtype, device = board.volume.dtype, board.volume.device
        position = _as_point(position, board.volume)
        if rotation is None:
            rotation = torch.eye(3)
        if position.shape[-1:] != (3,) or rotation.shape[-2:] != (3, 3):
            raise ValueError("Position must have shape (..., 3) and rotation (..., 3, 3)")
        self._board = board
        self._position = position.to(dtype=dtype, device=device)
        self._rotation = rotation.to(dtype=dtype, device=device)

        require(self._position.isfinite(), "Position must be finite")
        product = self._rotation @ self._rotation.mT
        identity = torch.eye(3, dtype=dtype, device=device)
        is_rotation = ((product - identity).abs() < 1e-5).all(-1).all(-1)
        is_rotation = is_rotation & (torch.linalg.det(self._rotation) > 0)
        require(is_rotation, "Rotation must turn the board without stretching or mirroring it")

    @property
    def board(self) -> Board:
        return self._board

    @property
    def position(self) -> Tensor:
        return self._position

    @property
    def rotation(self) -> Tensor:
        return self._rotation

    def mirrored(self, axis: str, at: Number) -> PlacedBoard:
        """Return this board reflected in the plane where ``axis`` equals ``at``.

        A board is the same either way up, so its mirror image is the same board
        turned over. This swaps its "top" and "bottom" faces.
        """
        if axis not in ("x", "y", "z"):
            raise ValueError(f"Unknown axis {axis!r}. Choose from: x, y, z")
        index = "xyz".index(axis)
        (at,) = as_tensors(at, like=self.position)
        signs = torch.ones_like(self.rotation[..., 0])
        signs[..., index] = -1
        turned_over = torch.ones_like(signs)
        turned_over[..., 2] = -1
        turned = self.rotation * signs.unsqueeze(-1) * turned_over.unsqueeze(-2)
        top = self.position + self.rotation[..., :, 2] * self.board.thickness.unsqueeze(-1)
        unit = torch.eye(3, dtype=self.position.dtype, device=self.position.device)[index]
        return PlacedBoard(self.board, top * signs + 2 * at.unsqueeze(-1) * unit, turned)

    def moved(self, by: Sequence[Number] | Tensor) -> PlacedBoard:
        """Return this board moved by three distances, without turning it."""
        return PlacedBoard(self.board, self.position + _as_point(by, self.position), self.rotation)

    @remembered(_made_from)
    def corners(self) -> Tensor:
        """The eight corners in 3D, with shape ``(..., 8, 3)``."""
        board = self.board
        start_far = board.width * cot_degrees(board.start_angle)
        end_far = board.length + board.width * cot_degrees(board.end_angle)
        zero = torch.zeros_like(board.length)
        outline = ((zero, zero), (board.length, zero), (end_far, board.width), (start_far, board.width))
        flat = [value for z in (zero, board.thickness) for x, y in outline for value in (x, y, z)]
        local = torch.stack(torch.broadcast_tensors(*flat), dim=-1).unflatten(-1, (8, 3))
        return local @ self.rotation.mT + self.position.unsqueeze(-2)

    @remembered(_made_from)
    def every_face(self) -> Face:
        """All six faces as one ``Face``, in an extra dimension before the last of its batch."""
        # Grain runs along the board's own x axis.
        return Face(self.corners[..., _FACE_CORNERS, :], self.rotation[..., None, :, 0])

    @remembered(_made_from)
    def _faces(self) -> dict[str, Face]:
        corners, grain = self.every_face.corners, self.rotation[..., :, 0]
        return {name: Face(corners[..., i, :, :], grain) for i, name in enumerate(_FACES)}

    @property
    def faces(self) -> dict[str, Face]:
        """All six faces by name.

        Names are "bottom", "top", "reference_edge", "far_edge", "start", "end".
        """
        return dict(self._faces)


def touching(a: Face, b: Face, tolerance: float = 0.01) -> Tensor:
    """Return whether two faces press flat against each other, for each batch item.

    They must face opposite ways, lie within ``tolerance`` millimetres of the same
    plane, and overlap by more than ``tolerance``. Meeting only along an edge or
    at a corner doesn't count.
    """
    normal = a.normal
    opposed = (normal * b.normal).sum(-1) < 0
    distances = ((b.corners - a.corners[..., :1, :]) * normal.unsqueeze(-2)).sum(-1)
    flat = (distances.abs() <= tolerance).all(-1)

    # Two convex shapes overlap unless a line along one of their sides separates them.
    overlaps = []
    for face in (a, b):
        spans_a, spans_b = a.corners @ face.inward.mT, b.corners @ face.inward.mT
        nearest_end = torch.minimum(spans_a.amax(-2), spans_b.amax(-2))
        furthest_start = torch.maximum(spans_a.amin(-2), spans_b.amin(-2))
        overlaps.append((nearest_end - furthest_start > tolerance).all(-1))
    return opposed & flat & overlaps[0] & overlaps[1]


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
