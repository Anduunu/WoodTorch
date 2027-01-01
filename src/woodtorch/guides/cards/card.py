from __future__ import annotations

from dataclasses import dataclass

from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.tools import Clamp, Tool


@dataclass(frozen=True, eq=False)
class Card:
    """A complete step, ready to be laid out."""

    title: str
    badge: str
    place: str
    needs: tuple[Need, ...]
    tools: tuple[Tool, ...]
    actions: tuple[Action, ...]
    warning: str = ""
    clamps: tuple[Clamp, ...] = ()  # Those used at the same time.
    table: tuple[tuple[str, str], ...] = ()  # A list to follow, such as what to cut from each length.
    closing: str = ""  # Said after the last picture.
