from __future__ import annotations

from woodtorch.placement import PlacedBoard


def part_solids(part: PlacedBoard) -> dict:
    """What the page needs to draw a part with laps: the 8 corners of each solid that it is made of. Empty for a plain board."""
    if not part.board.laps:
        return {}
    return {"solids": [[[round(value, 2) for value in corner] for corner in solid] for solid in part.solids.tolist()]}
