from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

from woodtorch.designs import find_designs
from woodtorch.plan.editing._merge_sizes import _merge_sizes
from woodtorch.plan.editing._resize_design import _resize_design
from woodtorch.plan.editing._which import _which
from woodtorch.plan.editing.lists import PLAN_LISTS
from woodtorch.plan.reading._entries import _entries


def edit_plan(
    plan: Mapping, *, name: str | None = None, sizes: Mapping | None = None, mirror: Mapping | None = None,
    change: Sequence[Mapping] = (), add: Sequence[Mapping] = (), remove: Sequence[Mapping] = (),
) -> dict:
    """A copy of a plan with some of it changed. ``build_project`` checks the result.

    - ``sizes``: only the sizes to change or add. ``None`` removes one. If the plan names a design, see ``woodtorch.designs.resize``.
    - ``change``: each has ``list`` (such as "parts"), ``which`` and ``set``, the fields
      to change.
    - ``add``: each has ``list``, ``entry`` and optionally ``before``, as for ``which``.
    - ``remove``: each has ``list`` and ``which``.

    ``which`` is a board's or part's name, the piece that a cut makes, "a to b" for a join,
    or a number counting from 1. It always means the plan as it was before any changes.
    """
    new = copy.deepcopy(dict(plan))
    if name is not None:
        new["name"] = name
    if mirror is not None:
        new["mirror"] = dict(mirror)
    if sizes is not None:
        design = find_designs().get(str(new.get("design")))
        new["sizes"] = _merge_sizes(new.get("sizes", {}), sizes) if design is None else _resize_design(design, new, sizes)
    lists = {kind: list(_entries(new, kind)) for kind in PLAN_LISTS}
    for one in change:
        index = _which(plan, one["list"], one["which"])
        lists[one["list"]][index] = {**lists[one["list"]][index], **one["set"]}
    gone = {(one["list"], _which(plan, one["list"], one["which"])) for one in remove}
    extra: dict[tuple[str, int], list[Mapping]] = {}
    for one in add:
        kind, before = one["list"], one.get("before")
        if kind not in lists:
            raise ValueError(f"There is no list called {kind!r}. Use: {', '.join(PLAN_LISTS)}")
        index = len(lists[kind]) if before is None else _which(plan, kind, before)
        extra.setdefault((kind, index), []).append(one["entry"])
    for kind, entries in lists.items():
        result = []
        for index in range(len(entries) + 1):
            result += extra.get((kind, index), [])
            if index < len(entries) and (kind, index) not in gone:
                result.append(entries[index])
        if result or kind in new:
            new[kind] = result
    return new
