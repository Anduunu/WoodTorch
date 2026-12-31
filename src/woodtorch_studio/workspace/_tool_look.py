from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from woodtorch import workshop
from woodtorch.mesh import Mesh
from woodtorch_studio import tool_shelf


@lru_cache(maxsize=256)
def _tool_look(facts: str, models: Path) -> tuple[Mesh, workshop.Thing]:
    tool = tool_shelf.make_tool({"name": "", **json.loads(facts)}, models)
    return workshop.tool_at_rest(tool), workshop.tool_thing(tool)
