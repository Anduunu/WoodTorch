from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class Drill(Tool):
    name = "drill"
    use = "Hold it upright and let the bit do the work."
    safety = "Wear eye protection. Keep your other hand away from where the bit could come out."
    cad = MODELS / "drill.step"
    length = 205.0  # Space needed above the wood, including the bit.
    sizes = {"length": "Length, including the bit"}
