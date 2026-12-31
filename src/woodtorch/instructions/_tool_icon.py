from __future__ import annotations

from woodtorch.guides import tool_item
from woodtorch.instructions._pictures import _Pictures
from woodtorch.mesh import vector
from woodtorch.tools import Tool


def _tool_icon(pictures: _Pictures, tool: Tool) -> str:
    return pictures.icon(f"tool {tool.name} {tool.label}", tool_item(tool, vector(0, 0, 0)))
