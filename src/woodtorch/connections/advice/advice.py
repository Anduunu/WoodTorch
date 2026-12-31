from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

from torch import Tensor

from woodtorch.connections.advice.suitability import Suitability


@dataclass(frozen=True, eq=False)
class Advice:
    """How well a connection suits a joint, or a saw suits a cut.

    ``rating`` holds a value from ``scale`` for each batch item, where lower is worse.
    ``reason`` and ``fix`` describe the worst problem in the batch. ``fix`` is empty if there
    is nothing to fix.
    """

    rating: Tensor
    reason: str
    fix: str = ""
    scale: type[IntEnum] = Suitability

    @property
    def worst(self) -> IntEnum:
        return self.scale(int(self.rating.min()))

    def __str__(self) -> str:
        return " ".join(part for part in (f"{self.worst.name.title()}:", self.reason, self.fix) if part)
