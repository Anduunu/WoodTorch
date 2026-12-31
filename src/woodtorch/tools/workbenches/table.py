from woodtorch.tools.models import MODELS
from woodtorch.tools.workbenches.workbench import Workbench


class Table(Workbench):
    """A big, sturdy table. It can't grip the wood, so clamps are needed."""

    name = "sturdy table"
    use = "Clamp the wood down near the edge. Protect the top with scrap wood."
    cad = MODELS / "table.step"
    top_length = 1400.0
    top_width = 700.0
    top_thickness = 30.0
