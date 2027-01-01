from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Chisel(Tool):
    name = "chisel"
    use = "Take thin slices, with the flat side of the blade against the wood."
    safety = "Keep both hands behind the edge, and never cut towards yourself."
    cad = MODELS / "chisel.step"
