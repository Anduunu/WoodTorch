from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from woodtorch_studio.workspace import Workspace


def _tools(workspace: Workspace) -> list[dict]:
    return [
        {
            "name": name, "description": action.description, "inputSchema": action.schema,
            "annotations": {"readOnlyHint": action.read_only, "destructiveHint": False, "openWorldHint": False},
        }
        for name, action in workspace.actions.items() if action.for_ai
    ]
