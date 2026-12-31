from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class TapeMeasure(Tool):
    """The origin is where the tape leaves the case. The tape runs along -x."""

    name = "tape measure"
    use = "Hook the end over the wood and read the number at your mark."
    kept = "top"
    everyday = True
    cad = MODELS / "tape_measure.step"
