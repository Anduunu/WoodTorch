"""Screws and glue, with plain-English advice on whether they suit a joint.

Ratings are workshop rules of thumb for beginners. They are not strength
calculations and never mean that a design is safe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import torch
from torch import Tensor

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.placement import Face, PlacedBoard, touching

# Rules of thumb.
END_GRAIN_LIMIT = 0.5  # Grain meets the face at more than 30 degrees.
EDGE_DIAMETERS = 2.0  # Keep screws this many diameters from the edge of a joint.
MIN_BITE = 0.5  # At least this fraction of a screw should be in the second board.


class Suitability(IntEnum):
    UNSUITABLE = 0
    WEAK = 1
    GOOD = 2


@dataclass(frozen=True, eq=False)
class Advice:
    """How well a connection suits a joint.

    ``rating`` holds a ``Suitability`` value for each batch item. ``reason`` and
    ``fix`` describe the worst problem in the batch. ``fix`` is empty if there is
    nothing to fix.
    """

    rating: Tensor
    reason: str
    fix: str = ""

    @property
    def worst(self) -> Suitability:
        return Suitability(int(self.rating.min()))

    def __str__(self) -> str:
        return " ".join(part for part in (f"{self.worst.name.title()}:", self.reason, self.fix) if part)


@dataclass(frozen=True, eq=False)
class Joint:
    """Two boards joined at a pair of touching faces, stored as plain data.

    ``params`` has a fixed order for each ``kind``, documented by the connection
    that creates it.
    """

    kind: str
    parts: tuple[PlacedBoard, PlacedBoard]
    faces: tuple[str, str]
    params: tuple[Tensor, ...]
    advice: Advice


class _Problem(NamedTuple):
    found: Tensor
    rating: Suitability
    reason: str
    fix: str


def _advise(problems: Sequence[_Problem], good_reason: str) -> Advice:
    """Rate each batch item by its worst problem. Earlier problems are reported first."""
    ratings = [
        torch.where(p.found, int(p.rating), int(Suitability.GOOD)) for p in problems
    ]
    rating = torch.stack(torch.broadcast_tensors(*ratings)).amin(0)
    worst = int(rating.min())
    for problem in problems:
        if problem.rating == worst and bool(problem.found.any()):
            return Advice(rating, problem.reason, problem.fix)
    return Advice(rating, good_reason)


def combine_glue_and_screws(glue: Advice, screws: Sequence[Advice]) -> Advice:
    """Judge a joint that is both glued and screwed.

    Any unsuitable connection makes the joint unsuitable. Otherwise the better of
    the two decides, as long as every screw is that good.
    """
    screw_rating = torch.stack(torch.broadcast_tensors(*(s.rating for s in screws))).amin(0)
    best = torch.maximum(glue.rating, screw_rating)
    unsuitable = torch.minimum(glue.rating, screw_rating) == int(Suitability.UNSUITABLE)
    rating = torch.where(unsuitable, int(Suitability.UNSUITABLE), best)
    worst = Suitability(int(rating.min()))
    worst_screw = min(screws, key=lambda s: s.worst)
    if worst is Suitability.UNSUITABLE:
        culprit = min((glue, worst_screw), key=lambda advice: advice.worst)
        return Advice(rating, culprit.reason, culprit.fix)
    if worst is Suitability.WEAK:
        return Advice(rating, f"{glue.reason} {worst_screw.reason}", glue.fix)
    if glue.worst is Suitability.GOOD:
        return Advice(rating, "The glue holds this joint. The screws clamp it while the glue dries.")
    if worst_screw.worst is Suitability.GOOD:
        return Advice(rating, "The screws hold this joint. The glue adds little.")
    return Advice(rating, "Between them, the glue and screws suit this joint.")


def _face(part: PlacedBoard, name: str) -> Face:
    faces = part.faces
    if name not in faces:
        raise ValueError(f"Unknown face {name!r}. Choose from: {', '.join(faces)}")
    return faces[name]


def _not_touching(a: Face, b: Face) -> _Problem:
    return _Problem(
        ~touching(a, b),
        Suitability.UNSUITABLE,
        "These faces don't sit flat against each other.",
        "Move the boards so that the two faces meet with no gap.",
    )


class Glue:
    """Ordinary wood glue."""

    def join(self, a: PlacedBoard, a_face: str, b: PlacedBoard, b_face: str) -> Joint:
        """Glue two faces together. The joint is ``"glue"``, with no params."""
        face_a, face_b = _face(a, a_face), _face(b, b_face)
        end_grain = torch.maximum(face_a.end_grain, face_b.end_grain)
        advice = _advise(
            [
                _not_touching(face_a, face_b),
                _Problem(
                    end_grain > END_GRAIN_LIMIT,
                    Suitability.WEAK,
                    "At least one face is end grain, which soaks up glue and holds it poorly.",
                    "Add screws, or rearrange the joint so that two long-grain faces meet.",
                ),
            ],
            "Both faces are long grain, which wood glue holds well.",
        )
        return Joint("glue", (a, b), (a_face, b_face), (), advice)


def _depth(part: PlacedBoard, point: Tensor, direction: Tensor) -> Tensor:
    """Distance from ``point``, on or in the board, to where ``direction`` leaves it."""
    distances = []
    for face in part.faces.values():
        normal = face.normal
        speed = (normal * direction).sum(-1)
        gap = (normal * (face.corners[..., 0, :] - point)).sum(-1)
        leaves = speed > 1e-6
        # Swap in a safe divisor first, so unused faces can't produce NaN gradients.
        distance = gap / torch.where(leaves, speed, torch.ones_like(speed))
        distances.append(torch.where(leaves, distance, torch.full_like(distance, torch.inf)))
    return torch.stack(torch.broadcast_tensors(*distances)).amin(0)


def _edge_distance(face: Face, point: Tensor) -> Tensor:
    """Distance from ``point`` to the nearest side of ``face``. Negative is outside."""
    sides = face.corners.roll(-1, dims=-2) - face.corners
    inward = torch.linalg.cross(face.normal.unsqueeze(-2).expand_as(sides), sides)
    inward = torch.nn.functional.normalize(inward, dim=-1)
    return ((point.unsqueeze(-2) - face.corners) * inward).sum(-1).amin(-1)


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
