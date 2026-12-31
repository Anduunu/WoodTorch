from __future__ import annotations

from woodtorch.tools import Clamp, Tool, Workbench


def tool_key(tool: Tool) -> object:
    """What makes a tool a separate thing to fetch. Two benches are, even if they are alike."""
    return id(tool) if isinstance(tool, (Workbench, Clamp)) else tool.name
