from __future__ import annotations

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import KINDS, STARTING_KERF


def usual_sizes(kind: str) -> dict[str, float]:
    if isinstance(KINDS[kind], t.TenonSaw):
        return {"kerf": STARTING_KERF}
    return {name: getattr(KINDS[kind], name) for name in KINDS[kind].sizes}
