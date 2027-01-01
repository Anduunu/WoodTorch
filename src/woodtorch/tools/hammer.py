from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Hammer(Tool):
    name = "hammer"
    use = "Hold it near the end of the handle and tap gently."
    safety = "Wear eye protection."
    cad = MODELS / "hammer.step"
