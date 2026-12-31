from __future__ import annotations

from collections.abc import Mapping

from woodtorch.placement import PlacedBoard


def rough_shapes(parts: Mapping[str, PlacedBoard]) -> dict[str, dict[str, list[float]]]:
    """Each part as a box or a sloping line, in the form that a rough sketch uses."""
    shapes = {}
    for name, part in parts.items():
        low, high = part.corners.amin(0), part.corners.amax(0)
        square = (part.rotation.abs() > 0.999).sum() == 3
        if square:
            shapes[name] = {"box": [round(v, 1) + 0.0 for v in (*low.tolist(), *(high - low).tolist())]}
        else:
            # The board runs along its own x, from its start to its end.
            half = part.rotation[:, 0] * part.board.length / 2
            middle = (low + high) / 2
            shapes[name] = {"line": [round(v, 1) + 0.0 for v in (*(middle - half).tolist(), *(middle + half).tolist())]}
    return shapes
