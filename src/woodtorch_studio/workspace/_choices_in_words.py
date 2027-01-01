from __future__ import annotations

import math
from collections.abc import Mapping

_SIDES = {"x": "left to right", "y": "front to back", "z": "up"}


def _choices_in_words(measured: Mapping) -> dict[str, str]:
    """What an AI can change about a design that is made to measure, from ``_choices``: each size's name, and what it can be."""
    found = {}
    for one in measured["choices"]:
        if one["kind"] == "size":
            found[one["name"]] = f"{one['text']}, {_SIDES[one['axis']]}: {math.ceil(one['least'])} to {math.floor(one['most'])} mm"
        elif one["kind"] == "count":
            found[one["name"]] = f"{one['text']}: {', '.join(str(option['value']) for option in one['options'])}, or null to have it worked out"
        else:
            names = *(one["section"] or (None, None)), one["name"]
            for name, side in zip(names, ("thickness", "width", "length")):
                if name is not None:
                    found[name] = f"{one['text']}, its {side}: {one[side]:g} mm now"
    return found
