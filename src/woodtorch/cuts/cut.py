from __future__ import annotations

from dataclasses import dataclass

from woodtorch._tensors import Number
from woodtorch.board import OPPOSITE

DIRECTIONS = ("across", "along", "through")  # The values of ``Cut.direction``.


@dataclass(frozen=True, eq=False)
class Cut:
    """Where a straight cut goes in a board, using the names of the board's faces.

    The saw goes in through the face ``into``. The line is ``at`` millimetres from the face
    ``measured_from``, and the cut runs level with that face. For example, a cut across the
    board is measured from "start", one along it from "reference_edge", and one that makes it
    thinner from "bottom".

    ``angle`` follows the convention in ``Board``. It is only for cuts across the board that go
    in through the top or bottom.

    ``depth`` is how far in the saw goes before it stops. Leave it out to go right through.

    ``waste`` is the face on the side of the line that the kerf comes out of, so the other side is
    exactly the size asked for. Unless you say otherwise, it is the side that wasn't measured.
    """

    into: str
    measured_from: str
    at: Number
    angle: Number = 90.0
    depth: Number | None = None
    waste: str | None = None

    def __post_init__(self) -> None:
        for name in (self.into, self.measured_from):
            if name not in OPPOSITE:
                raise ValueError(f"Unknown face {name!r}. Choose from: {', '.join(OPPOSITE)}")
        if self.measured_from in (self.into, OPPOSITE[self.into]):
            others = ", ".join(name for name in OPPOSITE if name not in (self.into, OPPOSITE[self.into]))
            raise ValueError(
                f"A cut into the {self.into} can't be measured from the {self.measured_from}, because that "
                f"is how deep the saw goes, not where the line is. Measure from one of: {others}"
            )

        sides = (self.measured_from, OPPOSITE[self.measured_from])
        if self.waste is None:
            object.__setattr__(self, "waste", sides[1])
        elif self.waste not in sides:
            raise ValueError(f"The waste is on one side of the line, so it must be {sides[0]!r} or {sides[1]!r}")

    @property
    def direction(self) -> str:
        """"across" the board, "along" it, or "through" its thickness, which makes it thinner."""
        if self.measured_from in ("start", "end"):
            return "across"
        return "along" if self.measured_from in ("reference_edge", "far_edge") else "through"

    @property
    def can_be_angled(self) -> bool:
        return self.into in ("top", "bottom") and self.direction == "across"
