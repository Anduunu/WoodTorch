from __future__ import annotations

from woodtorch.guides.by_step import GUIDES
from woodtorch.guides.cards.card import Card
from woodtorch.guides.workshop import Workshop
from woodtorch.needs import missing_tools
from woodtorch.project import JoinStep, Project


def make_cards(project: Project) -> list[tuple[str, Card]]:
    """Every step as a card, in build order, with the section it belongs to."""
    shop = Workshop(project)
    missing = missing_tools(project)
    if missing:
        raise ValueError(" ".join(str(one) for one in missing).rstrip("."))
    cards = []
    for section, step in project.build_order():
        cards.append((section, GUIDES[type(step)](shop, step).card()))
        if isinstance(step, JoinStep):
            shop.finish(step)
    return cards
