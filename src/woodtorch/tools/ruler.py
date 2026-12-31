from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Ruler(Tool):
    """The drawing edge runs along x, centred on the origin."""

    name = "ruler"
    use = "Line it up with both marks, then draw along it."
    everyday = True
    cad = MODELS / "ruler.step"
