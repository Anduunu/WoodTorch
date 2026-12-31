from __future__ import annotations

from woodtorch_studio.tool_shelf.jobs import COUNTED, JOB_OF


def is_counted(kind: str) -> bool:
    return JOB_OF[kind] in COUNTED
