from __future__ import annotations

import torch

from woodtorch.connections._face import _face
from woodtorch.connections.advice._advise import _advise
from woodtorch.connections.advice._not_touching import _not_touching
from woodtorch.connections.advice._problem import _Problem
from woodtorch.connections.advice.suitability import Suitability
from woodtorch.connections.joint import Joint
from woodtorch.connections.rules_of_thumb import END_GRAIN_LIMIT
from woodtorch.placement import PlacedBoard, contacts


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

    def join_all(self, a: PlacedBoard, b: PlacedBoard) -> tuple[Joint, ...]:
        """Glue every pair of faces that touch, such as a half-lap's cheeks and shoulders.

        There is a joint for each pair, best first. ``combine_glue`` judges them together.
        """
        joints = [self.join(a, a_face, b, b_face) for a_face, b_face in contacts(a, b)]
        if not joints:
            raise ValueError("These boards don't touch, so there is nothing to glue. Move them together with no gap")
        return tuple(sorted(joints, key=lambda joint: joint.advice.worst, reverse=True))
