from __future__ import annotations

from collections.abc import Mapping

from woodtorch.designs import Design, resize
from woodtorch.plan.editing._plain_sizes import _plain_sizes
from woodtorch.plan.formulas.evaluate import evaluate
from woodtorch.plan.reading.plan_sizes import plan_sizes


def _resize_design(design: Design, plan: Mapping, given: Mapping) -> dict[str, float]:
    """The sizes of a plan that names a design, after changing some of them. They are then numbers, not formulas."""
    now = {name: value.item() for name, value in plan_sizes(plan).items()}
    changes = {name: None if value is None else evaluate(value, {}).item() for name, value in given.items()}
    return _plain_sizes(resize(design, now, changes))
