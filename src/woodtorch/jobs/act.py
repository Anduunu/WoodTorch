from __future__ import annotations

from abc import abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field

from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.move import Move
from woodtorch.jobs.picture import Picture
from woodtorch.jobs.technique import Technique


@dataclass(frozen=True, eq=False)
class Act(Job):
    """A job that takes one move. ``says`` is what to do and where, without naming a tool. ``how`` adds the rest.

    ``also`` lists more tools that it takes, such as a drill where ``says`` is "drill as before".
    """

    verb: str
    says: str
    picture: Picture = field(default_factory=Picture)
    also: tuple[str, ...] = field(default=(), kw_only=True)

    @abstractmethod
    def how(self, kit: Kit) -> Sequence[tuple[tuple[str, ...], str]]:
        """The tools and the words of each technique, best first."""

    def techniques(self, kit: Kit) -> Sequence[Technique]:
        return [Technique((Move(self.verb, f"{self.says} {words}".strip(), self.picture, tuple(dict.fromkeys((*tools, *self.also)))),)) for tools, words in self.how(kit)]
