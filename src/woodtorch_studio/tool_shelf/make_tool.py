from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import KINDS
from woodtorch_studio.tool_shelf.usual_sizes import usual_sizes


def make_tool(entry: Mapping, models: Path) -> t.Tool:
    """Make a tool from its saved description. Standard tools are named after their type."""
    label = entry["name"] if entry["name"] != entry["kind"] else ""
    cad = models / f"{entry['model']}.step" if entry["model"] else None
    count = {"count": entry["have"]} if "have" in entry else {}
    return type(KINDS[entry["kind"]])(cad=cad, label=label, **count, **{**usual_sizes(entry["kind"]), **entry["sizes"]})
