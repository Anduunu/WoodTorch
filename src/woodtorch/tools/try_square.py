from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class TrySquare(Tool):
    """The blade draws along +y from the origin, and the stock runs along -x."""

    name = "try square"
    use = "Press the thick part against the edge of the wood, then draw along the thin part."
    everyday = True
    cad = MODELS / "try_square.step"
