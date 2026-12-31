from __future__ import annotations

from collections.abc import Mapping

from torch import Tensor

from woodtorch.plan.formulas.evaluate import evaluate
from woodtorch.plan.formulas.functions import FUNCTIONS


def plan_sizes(plan: Mapping) -> dict[str, Tensor]:
    """The plan's named sizes. Each may use those before it."""
    sizes: dict[str, Tensor] = {}
    given = plan.get("sizes", {})
    if not isinstance(given, Mapping):
        raise ValueError("'sizes' must be a set of named values")
    for name, value in given.items():
        if not isinstance(name, str) or not name.isidentifier() or name in FUNCTIONS:
            raise ValueError(f"{name!r} can't be the name of a size. Use letters and underscores")
        sizes[name] = evaluate(value, sizes)
    return sizes
