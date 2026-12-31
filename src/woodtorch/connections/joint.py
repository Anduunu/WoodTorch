from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.connections.advice.advice import Advice
from woodtorch.placement import PlacedBoard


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
