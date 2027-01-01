from __future__ import annotations

from dataclasses import dataclass

from woodtorch.designs.choices.choice import Choice


@dataclass(frozen=True)
class SizeChoice(Choice):
    """How big the whole design is one way, in millimetres. ``axis`` is "x", "y" or "z"."""

    name: str
    axis: str

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,)
