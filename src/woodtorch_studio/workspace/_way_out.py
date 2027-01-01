from __future__ import annotations

from collections.abc import Mapping

from woodtorch.placement import PlacedBoard
from woodtorch.world import Room, Solid, board_solid, overlap
from woodtorch_studio.workspace._bounds import _bounds
from woodtorch_studio.workspace._mm import _mm
from woodtorch_studio.workspace.clash_tolerance import CLASH_TOLERANCE


def _way_out(room: Room, parts: Mapping[str, PlacedBoard], names: list[str], other: str) -> str:
    """How to stop some parts from going into something in the room."""
    if other not in room.solids:
        return f"The wood goes into “{other}”. Move one of them out of the way."
    low, high = _bounds({name: parts[name] for name in names})
    if other == "floor":
        return f"The wood goes into the floor. Move it up by {_mm(-low[2])}."
    if other == "ceiling":
        far = _mm(high[2] - room.height.item())
        return f"The wood goes into the ceiling. Move it down by {far}, or make it shorter."
    axis, way = (1, "forward") if other == "back wall" else (0, "left")
    wall = room.solids[other]
    far = 0.0
    for name in names:
        board = board_solid(parts[name])
        solids = parts[name].solids  # Each of them against each piece of the wall.
        hit = overlap(Solid(solids.unsqueeze(-3), board.faces, board.edges), wall).amax(0) > CLASH_TOLERANCE
        front = wall.corners[..., axis].amin(-1)[hit]
        far = max(far, (solids[..., axis].max() - front.min()).item())
    return f"The wood goes into the {other}. Move it {way} by {_mm(far)}, or carve a space in the wall for it."
