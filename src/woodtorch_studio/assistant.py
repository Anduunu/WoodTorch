"""How the chat panel talks to an AI. No particular AI is built in.

An assistant changes the design through the Studio's MCP server, like any other MCP
client. It only needs to pass on messages and hand back what the AI says.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import NamedTuple


class Reply(NamedTuple):
    """Part of an answer. ``kind`` is "text", or "doing" for a short progress note."""

    kind: str
    text: str


class Assistant(ABC):
    about = ""  # Anything the person should know before using it, such as who pays.

    @abstractmethod
    def reply(self, message: str, mcp_url: str, careful: bool = False) -> Iterator[Reply]:
        """Answer a message, remembering the conversation so far.

        The AI should use the tools at ``mcp_url``. ``careful`` means that it is about to make a
        full design, so a slower and better model may be worth it. Otherwise, be quick. Raise ``RuntimeError`` with a
        plain-English message if something goes wrong.
        """

    def get_ready(self, mcp_url: str) -> None:
        """Do anything slow that comes before an answer, because a message may be on its way.

        This must return at once, and must not use any of the person's AI usage.
        """

    @abstractmethod
    def forget(self) -> None:
        """Start a new conversation."""
