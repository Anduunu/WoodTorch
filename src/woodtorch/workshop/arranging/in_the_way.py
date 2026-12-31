from __future__ import annotations

from collections.abc import Hashable, Mapping

from woodtorch.workshop.arranging._box import _box
from woodtorch.workshop.arranging._touches import _touches
from woodtorch.workshop.arranging.spot import Spot
from woodtorch.workshop.things.thing import Thing


def in_the_way(key: Hashable, things: Mapping[Hashable, Thing], spots: Mapping[Hashable, Spot]) -> bool:
    """Whether something overlaps anything else in the workshop."""
    mine = _box(things[key], spots[key])
    return any(_touches(mine, _box(thing, spots[other])) for other, thing in things.items() if other != key)
