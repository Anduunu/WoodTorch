from __future__ import annotations

from typing import TYPE_CHECKING

from woodtorch_studio.mcp._call import _call
from woodtorch_studio.mcp._error import _error
from woodtorch_studio.mcp._tools import _tools
from woodtorch_studio.mcp.guide import GUIDE

if TYPE_CHECKING:
    from woodtorch_studio.workspace import Workspace

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")


def answer(workspace: Workspace, request: object) -> dict | None:
    """Answer one message. Notifications need no answer, so they get ``None``."""
    if not isinstance(request, dict) or not isinstance(request.get("method"), str):
        return _error(None, -32600, "Expected one JSON-RPC request")
    if "id" not in request:
        return None
    method, params = request["method"], request.get("params") or {}
    if not isinstance(params, dict):
        return _error(request["id"], -32602, "Expected named params")
    if method == "initialize":
        asked = params.get("protocolVersion")
        result = {
            "protocolVersion": asked if asked in VERSIONS else VERSIONS[0],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "woodtorch-studio", "version": "0.0.1"},
            "instructions": GUIDE,
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": _tools(workspace)}
    elif method == "tools/call":
        result = _call(workspace, params)
    else:
        return _error(request["id"], -32601, f"Unknown method {method}")
    return {"jsonrpc": "2.0", "id": request["id"], "result": result}
