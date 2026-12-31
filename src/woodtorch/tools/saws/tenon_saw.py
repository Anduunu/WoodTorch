from woodtorch.tools.models import MODELS
from woodtorch.tools.saws.saw import Saw


class TenonSaw(Saw):
    """A hand saw for straight cuts across a board.

    In the model, the blade runs along x with the handle at -x.
    """

    name = "tenon saw"
    use = "Start with a few gentle pulls towards you, then use long, light strokes."
    safety = "Keep your fingers well away from the line."
    cad = MODELS / "tenon_saw.step"
