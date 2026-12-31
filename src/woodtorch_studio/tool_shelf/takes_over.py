from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from woodtorch_studio.tool_shelf.jobs import JOB_OF, NOT_USED_YET
from woodtorch_studio.tool_shelf.make_tool import make_tool


def takes_over(entry: Mapping, current: Mapping | None) -> bool:
    """Whether a new tool is used before the one used now. A longer clamp of the same type isn't,
    because the shorter one is easier to handle."""
    if JOB_OF[entry["kind"]] in NOT_USED_YET:
        return False
    if current is None or JOB_OF[entry["kind"]] != "clamp":
        return True
    new, old = (make_tool({**one, "model": None}, Path()) for one in (entry, current))
    return type(new) is not type(old) or new.opens < old.opens
