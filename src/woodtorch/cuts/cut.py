from __future__ import annotations

from dataclasses import dataclass

from woodtorch._tensors import Number

_OPPOSITE = {
    "start": "end", "end": "start",
    "top": "bottom", "bottom": "top",
    "reference_edge": "far_edge", "far_edge": "reference_edge",
}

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
    """

    into: str
    measured_from: str
    at: Number
    angle: Number = 90.0

    def __post_init__(self) -> None:
        for name in (self.into, self.measured_from):
            if name not in _OPPOSITE:
                raise ValueError(f"Unknown face {name!r}. Choose from: {', '.join(_OPPOSITE)}")
        if self.measured_from in (self.into, _OPPOSITE[self.into]):
            others = ", ".join(name for name in _OPPOSITE if name not in (self.into, _OPPOSITE[self.into]))
            raise ValueError(
                f"A cut into the {self.into} can't be measured from the {self.measured_from}, because that "
                f"is how deep the saw goes, not where the line is. Measure from one of: {others}"
            )

    @property
    def direction(self) -> str:
        """"across" the board, "along" it, or "through" its thickness, which makes it thinner."""
        if self.measured_from in ("start", "end"):
            return "across"
        return "along" if self.measured_from in ("reference_edge", "far_edge") else "through"

    @property
    def can_be_angled(self) -> bool:
        return self.into in ("top", "bottom") and self.direction == "across"
