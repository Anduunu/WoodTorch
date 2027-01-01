"""Records of how parts were made."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from torch import Tensor

if TYPE_CHECKING:
    from woodtorch.board import Board


@dataclass(frozen=True, eq=False)
class Operation:
    """One step of work, stored as plain data.

    ``params`` and ``faces``, which are names of faces on the inputs, have a fixed order for
    each ``kind``, documented by whatever creates it.
    """

    kind: str
    inputs: tuple[Board, ...]
    params: tuple[Tensor, ...]
    faces: tuple[str, ...] = ()
