from __future__ import annotations

from woodtorch_studio.tool_shelf.is_counted import is_counted


def standard_tool(kind: str) -> dict:
    return {"name": kind, "kind": kind, "sizes": {}, "model": None, **({"have": 1} if is_counted(kind) else {})}
