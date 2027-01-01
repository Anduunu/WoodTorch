from woodtorch.tools.models import MODELS
from woodtorch.tools.workbenches.workbench import Workbench

# Measured from the end of the bench, to match the model.
_USUAL_PEGS = (105.0, 505.0)
_HOLES = tuple(65.0 + 80 * i for i in range(7))  # Where the pegs can be moved to.
_PEG = 14.0  # Half the width of a peg.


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
    jaws_open = 100.0  # From the model. The widest grip has the pegs in their outer holes, about 50 mm back on each side.
    sizes = {**Workbench.sizes, "max_grip": "Widest board it can grip"}

    def pegs(self, held: float) -> tuple[float, float] | None:
        stretch = self.top_length / FoldingWorkbench.top_length
        near, far = (distance * stretch for distance in _USUAL_PEGS)
        if far + _PEG <= held:
            return near, far
        holes = [hole * stretch for hole in _HOLES if hole * stretch + _PEG <= held]
        return (holes[0], holes[-1]) if len(holes) > 1 else None

    def grips(self, width: float) -> bool:
        return width <= self.max_grip
