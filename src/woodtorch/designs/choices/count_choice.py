from __future__ import annotations

from dataclasses import dataclass

from woodtorch.designs.choices.choice import Choice


@dataclass(frozen=True)
class CountChoice(Choice):
    """How many there are of something. Leave it out to have it worked out."""

    name: str

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,)
