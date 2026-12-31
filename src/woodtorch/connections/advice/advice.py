from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from woodtorch.connections.advice.suitability import Suitability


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
