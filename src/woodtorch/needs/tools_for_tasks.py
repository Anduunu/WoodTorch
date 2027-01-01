from __future__ import annotations

from woodtorch.jobs import lacking
from woodtorch.project import Project


def tools_for_tasks(project: Project) -> set[str]:
    """What the tasks in this project use, named after the fields of ``Toolbox``, and "saw".

    Where the kit has no way to do a job, the first tool that would make it possible is named instead.
    """
    kit, needed = project.kit, set()
    for task in project.tasks:
        for job, technique in zip(task.every_job, task.techniques(kit)):
            needed |= {group[0] for group in lacking(job, kit)} if technique is None else set(technique.tools)
    return {"drill" if name == "driver" else name for name in needed}
