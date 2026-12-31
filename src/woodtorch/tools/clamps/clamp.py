from pathlib import Path

from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Clamp(Tool):
    """An F-clamp. Its jaws slide along a bar, and a screw tightens them.

    The origin is on the lower jaw, with the bar at -x. The upper jaw is ``model_gap`` above
    it, and the model's parts whose names start with "upper jaw" slide to fit the work.

    ``clamping`` uses the sizes here to find where a clamp fits. Those along x are measured
    from the middle of the pads, and must match the model.

    ``count`` is how many you have. Two are enough for any step, and with only one, some
    joints are clamped in turn.
    """

    name = "F-clamp"
    use = "Slide the jaw down to the wood, then turn the handle until nothing can move."
    cad = MODELS / "clamp.step"
    model_gap = 50.0
    opens = 140.0  # The most wood that fits between the pads.
    pad = 13.0  # The radius of a pad.
    reach, bar_back, back = 86.0, 108.0, 108.0  # The front and back of the bar, and the back of everything.
    lower_jaw, upper_jaw, handle = 30.0, 48.0, 155.0  # How far each sticks out from the wood.

    def __init__(self, *, count: int = 2, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(cad=cad, label=label, **sizes)
        if count != int(count) or count < 1:
            raise ValueError("The number of clamps must be a whole number, and at least 1")
        self.count = int(count)

    @property
    def bar_length(self) -> float:
        """How far the bar goes above the lower pad."""
        return self.opens + 50
