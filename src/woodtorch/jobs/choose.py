from __future__ import annotations

from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.technique import Technique


def choose(job: Job, kit: Kit) -> Technique | None:
    """The best way to do a job with these tools, or ``None`` if there isn't one."""
    return next((one for one in job.techniques(kit) if not one.lacks and all(tool in kit for tool in one.tools)), None)
