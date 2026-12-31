from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from woodtorch import workshop
from woodtorch.mesh import Mesh


@dataclass(frozen=True, eq=False)
class _Kept:
    """Something kept in the workshop, and what it looks like. Wood has ``boards`` instead of a mesh."""

    entry: dict
    thing: workshop.Thing
    mesh: Callable[[], Mesh] | None = None
    look: str = ""  # Changes when its mesh would.
    boards: tuple[torch.Tensor, ...] = ()
    to_buy: bool = False
