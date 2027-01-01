from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from woodtorch.designs.choices.choice import Choice
from woodtorch.designs.worked_out import WorkedOut
from woodtorch.project import Project


@dataclass(frozen=True)
class Design:
    """A whole design that is worked out from a few sizes.

    ``build`` takes the project's name, then any of the sizes that its ``choices`` name, ``toolbox`` and ``saw``. ``work_out``
    takes only the sizes, and is quick. Both raise ``ValueError`` for sizes that it can't be made in. ``title`` and ``about``
    describe it to someone who is choosing what to make.
    """

    title: str
    about: str
    build: Callable[..., Project]
    work_out: Callable[..., WorkedOut]
    choices: tuple[Choice, ...]

    @property
    def sizes(self) -> tuple[str, ...]:
        """The names of every size."""
        return tuple(name for choice in self.choices for name in choice.names)
