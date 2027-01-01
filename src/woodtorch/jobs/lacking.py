from __future__ import annotations

from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit


def lacking(job: Job, kit: Kit) -> list[tuple[str, ...]]:
    """What to get before a job can be done. Any one tool of each group will do. Empty if the kit is enough."""
    missing = [
        tuple(dict.fromkeys((*one.lacks, *(tool for tool in one.tools if tool not in kit)))) for one in job.techniques(kit)
    ]
    always = [tool for tool in missing[0] if all(tool in tools for tools in missing)]  # Whichever way it is done.
    other = [[tool for tool in tools if tool not in always] for tools in missing]
    fewest = min(other, key=len)
    if len(fewest) == 1:
        fewest = [tuple(dict.fromkeys(tools[0] for tools in other if len(tools) == 1))]
    else:
        fewest = [(tool,) for tool in fewest]
    return [*((tool,) for tool in always), *fewest]
