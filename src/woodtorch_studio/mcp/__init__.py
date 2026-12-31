"""Lets any AI that speaks the Model Context Protocol use the Studio.

This is the small part of MCP's "streamable HTTP" transport that tools need: every
request gets a single JSON answer.
"""

# Don't import woodtorch here or in this folder. It loads PyTorch, which is slow, and the page opens first to say so.
from woodtorch_studio.mcp.answer import VERSIONS, answer
from woodtorch_studio.mcp.guide import GUIDE

__all__ = [
    "GUIDE",
    "VERSIONS",
    "answer",
]
