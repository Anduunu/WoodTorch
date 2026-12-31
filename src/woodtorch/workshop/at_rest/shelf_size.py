from __future__ import annotations

from woodtorch.world import Room

_SHELF_SIZE = (1200.0, 160.0, 18.0)


def shelf_size(room: Room) -> tuple[float, float, float]:
    return (min(_SHELF_SIZE[0], room.width.item() - 100), *_SHELF_SIZE[1:])
