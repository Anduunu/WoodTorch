from __future__ import annotations

import base64
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from woodtorch_studio.workspace import Workspace


def _call(workspace: Workspace, params: dict) -> dict:
    name, arguments = params.get("name"), params.get("arguments") or {}
    try:
        result = workspace.do_for_ai(name, arguments)
    except ValueError as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}
    if isinstance(result, bytes):
        data = base64.b64encode(result).decode()
        return {"content": [{"type": "image", "data": data, "mimeType": "image/png"}]}
    return {"content": [{"type": "text", "text": result}]}
