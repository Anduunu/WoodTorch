"""How the chat panel talks to an AI. No particular AI is built in.

An assistant changes the design through the Studio's MCP server, like any other MCP
client. It only needs to pass on messages and hand back what the AI says.
"""

from woodtorch_studio.assistants.assistant import Assistant
from woodtorch_studio.assistants.claude_code.claude_code import ClaudeCode
from woodtorch_studio.assistants.reply import Reply

__all__ = [
    "Assistant",
    "ClaudeCode",
    "Reply",
]
