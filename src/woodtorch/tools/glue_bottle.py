from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class GlueBottle(Tool):
    name = "wood glue"
    use = "A thin wavy line is enough. Wipe off any that squeezes out."
    kept = "top"
    cad = MODELS / "glue_bottle.step"
