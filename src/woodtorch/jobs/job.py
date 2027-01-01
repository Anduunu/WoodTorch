from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from woodtorch.jobs.kit import Kit
from woodtorch.jobs.technique import Technique


class Job(ABC):
    """Something that has to be done, described by what must result. Its techniques say how, with different tools.

    Tools may change the method, but never a size. So every size belongs to the job, and no technique may change one.
    """

    @abstractmethod
    def techniques(self, kit: Kit) -> Sequence[Technique]:
        """Every way to do it, best first, whether or not this kit has the tools."""
