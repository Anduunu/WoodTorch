from __future__ import annotations

from collections.abc import Iterable, Mapping

from woodtorch.designs import WoodChoice


def woods_for(choice: WoodChoice, wood: Iterable[Mapping]) -> list[dict]:
    """The wood in a workshop that a design can be made from, with the design's ``sizes`` for each. What they already have comes first."""
    found = []
    for entry in wood:
        # Designs use whole millimetres, and nobody can measure rough wood better than that.
        section = tuple(float(round(side)) for side in sorted((entry["thickness"], entry["width"])))
        if entry["wood"] == choice.wood and choice.suits(*section):
            sizes = {**dict(zip(choice.section or (), section)), choice.length: entry["length"]}
            found.append({"name": entry["name"], "have": entry["have"], "sizes": sizes})
    return sorted(found, key=lambda one: not one["have"])
