from __future__ import annotations

from collections.abc import Mapping, Sequence

from woodtorch import tools as t
from woodtorch_studio.tool_shelf.jobs import JOBS, NOT_USED_YET


def make_toolbox(chosen: Mapping[str, t.Tool], others: Mapping[str, Sequence[t.Tool]]) -> t.Toolbox:
    """``others`` has the rest of the tools for the jobs in ``USES_ALL``."""
    tools = {job: chosen.get(job) for job in JOBS if job not in ("saw", *NOT_USED_YET)}
    return t.Toolbox(**tools, other_benches=tuple(others["bench"]), other_clamps=tuple(others["clamp"]))
