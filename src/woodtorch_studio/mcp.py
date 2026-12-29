"""Lets any AI that speaks the Model Context Protocol use the Studio.

This is the small part of MCP's "streamable HTTP" transport that tools need: every
request gets a single JSON answer.
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Loading it is slow, and the server shows a page first.
    from woodtorch_studio.workspace import Workspace

VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
GUIDE = Path(__file__).with_name("guide.md").read_text(encoding="utf-8")


def _tools(workspace: Workspace) -> list[dict]:
    return [
        {
            "name": name, "description": action.description, "inputSchema": action.schema,
            "annotations": {"readOnlyHint": action.read_only, "destructiveHint": False, "openWorldHint": False},
        }
        for name, action in workspace.actions.items() if action.for_ai
    ]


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


def _error(request_id: object, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
