from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.setup import Setup
from woodtorch.project import JoinStep


class Method(ABC):
    """How one way of joining is explained. Order matters: glue comes before screws.

    ``prepare`` has whatever is easier before any glue is spread.

    ``later`` has the setups for when the same is done again.
    """

    def __init__(self, setup: Setup, later: Sequence[Setup] = ()) -> None:
        self.setup, self.later, self.tools = setup, later, setup.shop.tools

    @abstractmethod
    def needs(self, step: JoinStep) -> list[Need]: ...

    def prepare(self) -> list[Action]:
        return []

    @abstractmethod
    def actions(self) -> list[Action]: ...

    @abstractmethod
    def check(self) -> str: ...

    def warning(self) -> str:
        return ""
