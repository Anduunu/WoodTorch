from pathlib import Path

from woodtorch.tools.clamps.clamp import Clamp
from woodtorch.tools.models import MODELS


class QuickClamp(Clamp):
    """A bar clamp that is tightened with one hand, by squeezing a trigger."""

    name = "quick-release clamp"
    use = "Push the jaw up to the wood, then squeeze the trigger until nothing can move. A small lever lets go."
    cad = MODELS / "quick_clamp.step"
    opens = 300.0
    pad = 15.0
    reach, bar_back, back = 80.0, 108.0, 200.0
    lower_jaw, upper_jaw, handle = 38.0, 78.0, 78.0
    sizes = {"opens": "Widest opening"}

    def __init__(self, *, count: int = 2, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(count=count, cad=cad, label=label, **sizes)
        self.name = f"{self.opens:g} mm quick-release clamp"  # They are sold by this size.

    @property
    def bar_length(self) -> float:
        return self.opens + 100

    def part_scale(self, part: str) -> tuple[float, float, float]:
        # Longer ones have the same jaws on a longer bar.
        if part != "bar" or self.cad != type(self).cad:
            return (1.0, 1.0, 1.0)
        return (1.0, 1.0, self.bar_length / (type(self).opens + 100))
