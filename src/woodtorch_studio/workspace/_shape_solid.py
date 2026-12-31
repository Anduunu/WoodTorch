from __future__ import annotations

from collections.abc import Mapping

from woodtorch.world import Box, Cylinder, Slope, Solid


def _shape_solid(entry: Mapping) -> Solid:
    size = entry["width"], entry["depth"], entry["height"]
    place = (entry["x"], entry["y"], entry["z"]), entry["turn"]
    if entry["kind"] == "cylinder":
        return Cylinder(size[0], size[2], *place).solid
    if entry["kind"] == "slope":
        return Slope(*size, *place, upside_down=entry["upside_down"]).solid
    return Box(*size, *place).solid
