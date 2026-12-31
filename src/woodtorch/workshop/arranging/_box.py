from __future__ import annotations

from woodtorch.workshop.arranging._across import _across
from woodtorch.workshop.arranging.box import Box
from woodtorch.workshop.arranging.spot import Spot
from woodtorch.workshop.things.thing import Thing


def _box(thing: Thing, spot: Spot) -> Box:
    x, y = _across(thing.size, spot.turn)
    if thing.kept in ("wall", "lean"):
        if spot.place["on"] == "right":
            return (spot.x - x, spot.y - y / 2, spot.z), (spot.x, spot.y + y / 2, spot.z + thing.size[2])
        return (spot.x - x / 2, spot.y - y, spot.z), (spot.x + x / 2, spot.y, spot.z + thing.size[2])
    return (spot.x - x / 2, spot.y - y / 2, spot.z), (spot.x + x / 2, spot.y + y / 2, spot.z + thing.size[2])
