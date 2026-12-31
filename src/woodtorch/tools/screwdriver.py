from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Screwdriver(Tool):
    name = "screwdriver"
    use = "Push down firmly as you turn, so that it doesn't slip."
    cad = MODELS / "screwdriver.step"
    length = 220.0
    sizes = {"length": "Length"}
