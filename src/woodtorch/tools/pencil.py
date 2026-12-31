from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Pencil(Tool):
    name = "pencil"
    use = "Keep it sharp. A thin line is an accurate line."
    everyday = True
    cad = MODELS / "pencil.step"
