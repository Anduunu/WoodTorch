from __future__ import annotations

from collections.abc import Mapping

from woodtorch.designs import find_designs
from woodtorch.plan.reading._reader import _Reader
from woodtorch.plan.reading.plan_sizes import plan_sizes
from woodtorch.project import Project
from woodtorch.tools import Saw, Toolbox

DESIGN_FIELDS = ("name", "design", "sizes")


def _build_design(plan: Mapping, toolbox: Toolbox | None, saw: Saw | None) -> Project:
    """Build a plan that names one of ``find_designs`` instead of listing its parts."""
    sizes = plan_sizes(plan)
    with _Reader(plan, "The plan", sizes, DESIGN_FIELDS) as whole:
        name, kind = whole.text("name"), whole.text("design")
        design = find_designs().get(kind)
        if design is None:
            others = f". Installed: {', '.join(find_designs())}" if find_designs() else ""
            raise ValueError(f"The design {kind!r} isn't installed on this computer, so install the package that it comes in{others}")
    unknown = [size for size in sizes if size not in design.sizes]
    if unknown:
        raise ValueError(f"This design has no size called {unknown[0]!r}. Use: {', '.join(design.sizes)}")
    return design.build(name, toolbox=toolbox, saw=saw, **{key: value.item() for key, value in sizes.items()})
