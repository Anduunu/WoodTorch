from __future__ import annotations

from dataclasses import dataclass, field

from woodtorch.cutting_list import Batch
from woodtorch.jobs import Act, Drive, Job, Kit, Technique, choose


@dataclass(frozen=True, eq=False)
class Task:
    """One step, as the jobs that it takes. The reader's tools decide how each is done.

    ``name`` is short and never shown. ``makes`` names the pieces, from ``Project.make``, that it cuts or shapes, and ``adds``
    the parts that are in their places once it is done. ``stock`` names the boards that it cuts from. ``needs`` is what to
    fetch: pieces, with how many of each. ``uses`` names supplies. ``repeat`` says how to do it again for the other
    ``times`` - 1, so both are needed or neither. ``table`` is a list to follow, such as what to cut from each length.
    """

    name: str
    title: str
    jobs: tuple[Job, ...]
    check: Act
    makes: tuple[str, ...] = ()
    adds: tuple[str, ...] = ()
    stock: tuple[str, ...] = ()
    needs: tuple[tuple[str, int], ...] = ()
    uses: tuple[str, ...] = ()
    times: int = 1
    repeat: Act | None = None
    table: tuple[tuple[str, str], ...] = ()
    cuts: tuple[Batch, ...] = ()  # The pieces that it saws off longer wood.
    on_floor: bool = False
    warning: str = ""
    note: str = ""  # Said after the last picture, such as how long to leave glue.
    section: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        if (self.times > 1) != (self.repeat is not None):
            raise ValueError(f"The task {self.name!r} must say how to repeat it if it is done more than once, and only then")

    @property
    def every_job(self) -> tuple[Job, ...]:
        return (*self.jobs, *([] if self.repeat is None else [self.repeat]), self.check)

    def techniques(self, kit: Kit) -> list[Technique | None]:
        """How to do each job with these tools. ``None`` where there is no way."""
        return [choose(job, kit) for job in self.every_job]

    @property
    def screws(self) -> tuple[tuple[float, float, int], ...]:
        """Each size of wood screw that it uses, as its diameter, length and how many."""
        return tuple(size for job in self.every_job if isinstance(job, Drive) for size in job.screws)
