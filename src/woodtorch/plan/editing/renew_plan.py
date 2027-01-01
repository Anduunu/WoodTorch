from __future__ import annotations

from collections.abc import Mapping

from woodtorch.designs import find_designs, resize
from woodtorch.plan.editing._plain_sizes import _plain_sizes
from woodtorch.plan.reading.plan_sizes import plan_sizes


def renew_plan(plan: Mapping) -> dict:
    """A plan that was saved a while ago, made to suit its design as it is now.

    Designs change. Sizes that this one no longer has are left out, and so are numbers of things that it no longer allows, so
    that they are worked out again. A plan that still works is the same, and so is one that this can't put right.
    """
    design = find_designs().get(str(plan.get("design")))
    if design is None:
        return dict(plan)
    try:
        now = {name: value.item() for name, value in plan_sizes(plan).items()}
        known = {name: value for name, value in now.items() if name in design.sizes}
        try:
            design.work_out(**known)
        except ValueError:
            return {**plan, "sizes": _plain_sizes(resize(design, known, {}))}
    except ValueError:
        return dict(plan)
    return dict(plan) if known == now else {**plan, "sizes": _plain_sizes(known)}
