from __future__ import annotations

from abc import ABC, abstractmethod

from woodtorch.guides.benches.on_benches import on_benches
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.card import Card
from woodtorch.guides.cards.need import Need
from woodtorch.guides.tool_key import tool_key
from woodtorch.guides.workshop import Workshop
from woodtorch.tools import Clamp, Tool


class Guide(ABC):
    """Base behaviour for explaining any operation.

    Subclasses fill in the parts of the pattern. They can't change its order, and
    they must always prepare, do something and finish with a check.
    """

    def __init__(self, shop: Workshop, step) -> None:
        self.shop, self.step, self.tools = shop, step, shop.tools

    @abstractmethod
    def title(self) -> str: ...

    @abstractmethod
    def needs(self) -> list[Need]: ...

    @abstractmethod
    def prepare(self) -> list[Action]: ...

    @abstractmethod
    def perform(self) -> list[Action]: ...

    @abstractmethod
    def check(self) -> Action: ...

    def repeat(self) -> list[Action]:
        """How to do the same again, if the step is done more than once."""
        return []

    def badge(self) -> str:
        return ""

    def place(self) -> str:
        """Where to work."""
        return on_benches(self.tools.benches[:1])

    def warning(self) -> str:
        return ""

    def clamps(self) -> tuple[Clamp, ...]:
        """The clamps used at the same time."""
        return ()

    def table(self) -> tuple[tuple[str, str], ...]:
        """A list to follow, shown above the pictures."""
        return ()

    def closing(self) -> str:
        """Something to say after the last picture."""
        return ""

    def card(self) -> Card:
        prepare, perform, repeat = self.prepare(), self.perform(), self.repeat()
        if not prepare or not perform:
            raise ValueError(f"{type(self).__name__} must both prepare and perform")
        if bool(self.badge()) != bool(repeat):
            raise ValueError(f"{type(self).__name__} must explain how to repeat the step")
        actions = [*prepare, *perform, *repeat, self.check()]
        tools: dict[object, Tool] = {}
        for action in actions:
            for tool in action.tools:
                tools.setdefault(tool_key(tool), tool)
        return Card(
            self.title(), self.badge(), self.place(), tuple(self.needs()),
            tuple(tools.values()), tuple(actions), self.warning(), self.clamps(), self.table(), self.closing(),
        )
