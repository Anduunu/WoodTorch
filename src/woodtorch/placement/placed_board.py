from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, remembered, require
from woodtorch.board import Board, cot_degrees
from woodtorch.placement._as_point import _as_point
from woodtorch.placement._faces import _FACES, _FACE_CORNERS
from woodtorch.placement._lapped_shape import _lapped_shape
from woodtorch.placement._made_from import _made_from
from woodtorch.placement._turned_over import _turned_over
from woodtorch.placement.face import Face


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

        A plain board is the same either way up, so its mirror image is the same board
        turned over. This swaps its "top" and "bottom" faces. If it has laps in those faces,
        the mirror image is a new board with them swapped too.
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
        return PlacedBoard(_turned_over(self.board), top * signs + 2 * at.unsqueeze(-1) * unit, turned)

    def moved(self, by: Sequence[Number] | Tensor) -> PlacedBoard:
        """Return this board moved by three distances, without turning it."""
        return PlacedBoard(self.board, self.position + _as_point(by, self.position), self.rotation)

    @remembered(_made_from)
    def corners(self) -> Tensor:
        """The eight corners in 3D, with shape ``(..., 8, 3)``, as if there were no laps."""
        board = self.board
        start_far = board.width * cot_degrees(board.start_angle)
        end_far = board.length + board.width * cot_degrees(board.end_angle)
        zero = torch.zeros_like(board.length)
        outline = ((zero, zero), (board.length, zero), (end_far, board.width), (start_far, board.width))
        flat = [value for z in (zero, board.thickness) for x, y in outline for value in (x, y, z)]
        local = torch.stack(torch.broadcast_tensors(*flat), dim=-1).unflatten(-1, (8, 3))
        return local @ self.rotation.mT + self.position.unsqueeze(-2)

    @remembered(_made_from)
    def _lapped(self) -> tuple[Tensor, dict[str, Tensor]]:
        """The solids and faces of a board with laps, in 3D."""
        solids, faces = _lapped_shape(self.board)
        place = lambda points: points @ self.rotation.mT + self.position.unsqueeze(-2)
        solids = solids @ self.rotation.mT.unsqueeze(-3) + self.position[..., None, None, :]
        return solids, {name: place(corners) for name, corners in faces.items()}

    @property
    def solids(self) -> Tensor:
        """The six-sided solids that it is made of, with shape ``(..., solids, 8, 3)``.

        A plain board is one. Each lap adds another, for the thinner wood beside it. Slots from
        cuts that stopped part way are too thin to matter, so these and ``faces`` leave them out.
        """
        return self._lapped[0] if self.board.laps else self.corners.unsqueeze(-3)

    @remembered(_made_from)
    def every_face(self) -> Face:
        """All the faces as one ``Face``, in an extra dimension before the last of its batch.

        They are in the same order as ``faces``.
        """
        if self.board.laps:
            corners = torch.stack(torch.broadcast_tensors(*self._lapped[1].values()), -3)
            return Face(corners, self.rotation[..., None, :, 0])
        # Grain runs along the board's own x axis.
        return Face(self.corners[..., _FACE_CORNERS, :], self.rotation[..., None, :, 0])

    @remembered(_made_from)
    def _faces(self) -> dict[str, Face]:
        corners, grain = self.every_face.corners, self.rotation[..., :, 0]
        return {name: Face(corners[..., i, :, :], grain) for i, name in enumerate(self._lapped[1] if self.board.laps else _FACES)}

    @property
    def faces(self) -> dict[str, Face]:
        """Every face by name.

        Names are "bottom", "top", "reference_edge", "far_edge", "start", "end". A lap at
        the end adds "cheek_at_end" and "shoulder_at_end". The two faces beside it become
        L-shaped, so each is in two parts: one into the top adds "reference_edge_at_end" and
        "far_edge_at_end". A lap at the start adds the same, ending in "_at_start".
        """
        return dict(self._faces)
