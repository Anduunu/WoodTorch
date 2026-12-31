from __future__ import annotations

from woodtorch.guides import IDENTITY, tool_item
from woodtorch.mesh import Mesh, vector
from woodtorch.placement import rotation
from woodtorch.tools import GlueBottle, Tool
from woodtorch.workshop.at_rest._hanging import _hanging
from woodtorch.workshop.at_rest._rest import _rest


def tool_at_rest(tool: Tool) -> Mesh:
    """A tool as it is kept, wherever its ``kept`` says that is."""
    if tool.kept == "wall":
        return _hanging(tool)
    # Glue is modelled as it is used, with its nozzle down.
    turn = rotation("x", 180).double() if isinstance(tool, GlueBottle) else IDENTITY
    return _rest(tool_item(tool, vector(0, 0, 0), turn).mesh, False)
