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

    ``params`` has a fixed order for each ``kind``, documented by the tool that
    creates it.
    """

    kind: str
    inputs: tuple[Board, ...]
    params: tuple[Tensor, ...]
