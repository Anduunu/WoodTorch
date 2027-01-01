from __future__ import annotations

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import EXTRA, JOBS, JOB_OF, KINDS, NOT_USED_YET
from woodtorch_studio.tool_shelf.standard_tool import standard_tool


def new_workshop() -> dict:
    """What people start with: enough for shelves and the like, with two of the same clamp."""
    tools = [
        standard_tool(kind) for kind, tool in KINDS.items()
        if not isinstance(tool, (t.QuickClamp, t.DrillDriver)) and JOB_OF[kind] not in (*EXTRA, *NOT_USED_YET)
    ]
    return {
        "tools": [{**entry, "have": 2} if "have" in entry else entry for entry in tools],
        "chosen": {job: tools[0].name for job, (_, tools) in JOBS.items() if job not in (*EXTRA, *NOT_USED_YET)},
    }
