from __future__ import annotations

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import KINDS


def usual_sizes(kind: str) -> dict[str, float]:
    tool = KINDS[kind]
    kerf = {"kerf": tool.kerf.item()} if isinstance(tool, t.Saw) else {}
    return {**kerf, **{name: getattr(tool, name) for name in tool.sizes}}
