from woodtorch.tools.models import MODELS
from woodtorch.tools.tool import Tool


class DrillBits(Tool):
    """Wood bits from 2 mm up to ``largest``, and a countersink."""

    name = "drill bits"
    use = "Choose the size that the step asks for. The countersink makes room for a screw's head."
    cad = MODELS / "drill_bits.step"
    largest = 10.0
    sizes = {"largest": "Largest bit"}
