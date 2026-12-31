from __future__ import annotations

from woodtorch.tools import Tool, Workbench
from woodtorch.workshop.at_rest.tool_at_rest import tool_at_rest
from woodtorch.workshop.things.thing import Thing


def tool_thing(tool: Tool) -> Thing:
    low, high = tool_at_rest(tool).bounds
    top = (tool.top_length, tool.top_width) if isinstance(tool, Workbench) else None
    return Thing(tool.kept, tuple((high - low).tolist()), top)
