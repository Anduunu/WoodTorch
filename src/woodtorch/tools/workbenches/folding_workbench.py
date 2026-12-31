from woodtorch.tools.models import MODELS
from woodtorch.tools.workbenches.workbench import Workbench


class FoldingWorkbench(Workbench):
    """A folding A-frame bench whose top is a pair of jaws with pegs.

    The model's parts called "front pegs" and "back pegs" slide along y to grip
    the edges of a board. As modelled, they grip at y = 0.
    """

    name = "folding workbench"
    use = "Turn the handles until the pegs grip both edges of the wood."
    safety = "Check that the legs are locked open before you lean on it."
    cad = MODELS / "folding_workbench.step"
    top_length = 610.0
    top_width = 240.0
    top_thickness = 25.0
    max_grip = 200.0
    sizes = {**Workbench.sizes, "max_grip": "Widest board it can grip"}

    def grips(self, width: float) -> bool:
        return width <= self.max_grip
