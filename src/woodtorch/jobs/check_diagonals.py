from dataclasses import dataclass

from woodtorch.jobs.act import Act


@dataclass(frozen=True, eq=False)
class CheckDiagonals(Act):
    """Make sure that a frame is square, by measuring from corner to corner both ways."""

    diagonal: float = 0.0
    within: float = 2.0

    def how(self, kit):
        return [(("tape",), (
            f"Measure from corner to corner, both ways. Both must be about {self.diagonal:.0f} mm, and within {self.within:.0f} mm of each other. "
            "If they aren't, push the corners of the longer one together."
        ))]
