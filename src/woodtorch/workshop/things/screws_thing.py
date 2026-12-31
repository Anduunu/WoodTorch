from __future__ import annotations

from woodtorch.workshop.things.thing import Thing


def screws_thing(length: float) -> Thing:
    return Thing("top", (max(90.0, length + 30), 74.0, 46.0))
