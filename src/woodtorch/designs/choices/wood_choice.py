from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from woodtorch.designs.choices.choice import Choice


@dataclass(frozen=True)
class WoodChoice(Choice):
    """Which wood to buy. ``length`` names the size that says how long it is.

    ``section`` names those for its thickness and width, if they can be chosen. ``suits`` says whether the design can be
    made in a thickness and width, whichever of them it can be.
    """

    wood: str
    length: str
    suits: Callable[[float, float], bool]
    section: tuple[str, str] | None = None

    @property
    def names(self) -> tuple[str, ...]:
        return (*(self.section or ()), self.length)
