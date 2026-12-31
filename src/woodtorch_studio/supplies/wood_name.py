from __future__ import annotations

from collections.abc import Mapping

from woodtorch_studio.supplies.close_enough import CLOSE_ENOUGH
from woodtorch_studio.supplies.common import COMMON


def wood_name(entry: Mapping) -> str:
    """What someone might call some wood, such as "1x2, 1.8 m"."""
    size = next(
        (name for name, one in COMMON.items() if all(abs(one[side] - entry[side]) <= CLOSE_ENOUGH for side in one)),
        f"{entry['width']:g} x {entry['thickness']:g}",
    )
    kind = "" if entry["wood"] == "pine" else f"{entry['wood']} "
    return f"{kind}{size}, {round(entry['length'] / 1000, 2):g} m"
