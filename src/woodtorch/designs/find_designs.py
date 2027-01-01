from __future__ import annotations

import warnings
from functools import cache
from importlib.metadata import entry_points

from woodtorch.designs.design import Design


@cache
def find_designs() -> dict[str, Design]:
    """Every design that is made to measure, by the name that plans use.

    They come from packages that are installed beside WoodTorch, so that each can be kept private, shared or sold on its own.
    A package offers a ``Design`` as an entry point in the group "woodtorch.designs". To try one that isn't in a package, add it
    to this dictionary.
    """
    found = {}
    for entry in entry_points(group="woodtorch.designs"):
        try:
            design = entry.load()
            if not isinstance(design, Design):
                raise TypeError(f"{entry.value} isn't a Design")
        except Exception as error:  # One that is broken mustn't hide the others.
            warnings.warn(f"The design {entry.name!r} can't be used. {type(error).__name__}: {error}", stacklevel=2)
        else:
            found[entry.name] = design
    return found
