from __future__ import annotations

from collections.abc import Hashable, Iterable, Mapping, Sequence

from woodtorch.workshop.arranging._workshop import _Workshop
from woodtorch.workshop.arranging.spot import Spot
from woodtorch.workshop.at_rest.shelf_size import shelf_size
from woodtorch.workshop.shelf import SHELF
from woodtorch.workshop.things.thing import Thing
from woodtorch.world import Room, Solid


def arrange(
    room: Room, things: Mapping[Hashable, Thing], places: Mapping[Hashable, Mapping] | None = None,
    shapes: Iterable[Solid] = (),
) -> dict[Hashable, Spot]:
    """Say where each thing goes.

    ``places`` says where some of them were put, as the ``place`` of an earlier ``Spot``. The rest
    go wherever there is space. If small things have no worktop, a ``SHELF`` is put up too.
    """
    places, workshop = places or {}, _Workshop(room, shapes)
    # Worktops come before the things that stand on them.
    order = {kept: i for i, kept in enumerate(("floor", "lean", "wall", "top"))}
    ordered = sorted(things.items(), key=lambda pair: order[pair[1].kept])

    def fill(group: Sequence[tuple[Hashable, Thing]]) -> None:
        waiting = []
        for key, thing in group:
            spot = workshop.spot(thing, places[key]) if key in places else None
            if spot is None:
                waiting.append((key, thing))
            else:
                workshop.put(key, thing, spot)
        for key, thing in waiting:
            workshop.add(key, thing)

    small = [pair for pair in ordered if pair[1].kept == "top"]
    on_shelf = any(places[key].get("bench") == SHELF for key, _ in small if key in places)
    if small and (on_shelf or not any(thing.top for thing in things.values())):
        size = shelf_size(room)
        ordered.insert(0, (SHELF, Thing("wall", size, size[:2])))
    fill([pair for pair in ordered if pair[1].top])
    fill([pair for pair in ordered if not pair[1].top and pair[1].kept != "top"])
    fill(small)
    return workshop.spots
