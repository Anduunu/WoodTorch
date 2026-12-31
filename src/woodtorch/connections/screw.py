from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.connections._depth import _depth
from woodtorch.connections._edge_distance import _edge_distance
from woodtorch.connections._face import _face
from woodtorch.connections.advice._advise import _advise
from woodtorch.connections.advice._not_touching import _not_touching
from woodtorch.connections.advice._problem import _Problem
from woodtorch.connections.advice.suitability import Suitability
from woodtorch.connections.joint import Joint
from woodtorch.connections.rules_of_thumb import EDGE_DIAMETERS, END_GRAIN_LIMIT, MIN_BITE
from woodtorch.placement import PlacedBoard


class Screw:
    """A countersunk wood screw, with its head flush with the surface.

    ``length`` and ``diameter`` are in millimetres.
    """

    def __init__(self, length: Number, diameter: Number) -> None:
        self._length, self._diameter = as_tensors(length, diameter)
        for name, value in (("length", self._length), ("diameter", self._diameter)):
            require((value > 0) & value.isfinite(), f"Screw {name} must be positive and finite")
        self._inputs = (length, diameter)

    @property
    def length(self) -> Tensor:
        return self._length

    @property
    def diameter(self) -> Tensor:
        return self._diameter

    @staticmethod
    def crosses(joint: Joint) -> bool:
        """Whether a screw passes through both of the faces it joins."""
        point = torch.stack(torch.broadcast_tensors(*joint.params[:3]), dim=-1)
        faces = (_face(part, name) for part, name in zip(joint.parts, joint.faces))
        return all(bool((_edge_distance(face, point) > 0).all()) for face in faces)

    def join(
        self,
        a: PlacedBoard,
        a_face: str,
        b: PlacedBoard,
        b_face: str,
        at: Sequence[Number] | Tensor,
    ) -> Joint:
        """Drive a screw through ``a`` and into ``b``, square to the faces.

        ``at`` is the 3D point where the screw crosses the joint. The joint is
        ``"screw"``, with params ``(x, y, z, length, diameter)``.
        """
        face_a, face_b = _face(a, a_face), _face(b, b_face)
        like = a.position
        coordinates = at.unbind(-1) if isinstance(at, Tensor) else tuple(at)
        if len(coordinates) != 3:
            raise ValueError("Screw position must have three coordinates")
        x, y, z, length, diameter = as_tensors(*coordinates, *self._inputs, like=like)
        point = torch.stack(torch.broadcast_tensors(x, y, z), dim=-1)
        point = point.to(dtype=like.dtype, device=like.device)
        require(point.isfinite(), "Screw position must be finite")

        direction = face_a.normal
        through = _depth(a, point, -direction)
        available = _depth(b, point, direction)
        bite = length - through
        edge = torch.minimum(_edge_distance(face_a, point), _edge_distance(face_b, point))
        off_plane = ((point - face_a.corners[..., 0, :]) * direction).sum(-1).abs() > 0.01

        advice = _advise(
            [
                _not_touching(face_a, face_b),
                _Problem(
                    off_plane | (edge <= 0),
                    Suitability.UNSUITABLE,
                    "The screw misses the place where the two boards meet.",
                    "Move it so that it passes through both faces.",
                ),
                _Problem(
                    bite <= 0,
                    Suitability.UNSUITABLE,
                    "The screw is too short to reach the second board.",
                    "Use a longer screw.",
                ),
                _Problem(
                    bite >= available,
                    Suitability.UNSUITABLE,
                    "The screw is so long that it would come out of the second board.",
                    "Use a shorter screw.",
                ),
                _Problem(
                    edge < EDGE_DIAMETERS * diameter,
                    Suitability.WEAK,
                    "The screw is close to an edge, so the wood may split.",
                    "Move it further in or use a thinner screw, and drill a pilot hole first.",
                ),
                _Problem(
                    face_b.end_grain > END_GRAIN_LIMIT,
                    Suitability.WEAK,
                    "The screw goes into end grain, where threads grip poorly.",
                    "Add a wooden support block and screw into its long grain instead.",
                ),
                _Problem(
                    (bite < MIN_BITE * length) & (available <= through),
                    Suitability.WEAK,
                    "Less than half of the screw is in the second board, so it has little to grip.",
                    "A longer screw would come out of the other side, so add glue or use a "
                    "thicker second board.",
                ),
                _Problem(
                    bite < MIN_BITE * length,
                    Suitability.WEAK,
                    "Less than half of the screw is in the second board, so it has little to grip.",
                    "Use a longer screw.",
                ),
            ],
            "The screw has a solid grip in long grain. Drill a pilot hole first.",
        )
        return Joint("screw", (a, b), (a_face, b_face), (x, y, z, length, diameter), advice)
