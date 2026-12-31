from __future__ import annotations

from collections.abc import Sequence
from html import escape

from woodtorch.guides import Card
from woodtorch.instructions._how_many import _how_many
from woodtorch.instructions._pictures import _Pictures
from woodtorch.instructions._tool_icon import _tool_icon
from woodtorch.tools import Tool


def _tool_tiles(pictures: _Pictures, title: str, tools: list[Tool], cards: Sequence[tuple[str, Card]]) -> str:
    """A titled group of tools for the front of the booklet, or nothing if it is empty."""
    if not tools:
        return ""
    tiles = "".join(
        f'<div class="tile">{_tool_icon(pictures, tool)}{_how_many(tool, (card for _, card in cards))}<b>{escape(tool.name)}</b>'
        + (f"<p><i>{escape(tool.label)}</i></p>" if tool.label else "")
        + f"<p>{escape(tool.use)}</p>"
        + (f'<p class="safe">{escape(tool.safety)}</p>' if tool.safety else "")
        + "</div>"
        for tool in tools
    )
    return f'<h3 class="group">{escape(title)}</h3><div class="grid small">{tiles}</div>'
