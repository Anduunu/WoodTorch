from __future__ import annotations

from collections.abc import Mapping

from woodtorch.plan.editing.lists import PLAN_LISTS, _LABELS


def can_edit(plan: object) -> bool:
    """Whether a plan is tidy enough for ``edit_plan``, even if it can't be built."""

    def names(value: object) -> bool:
        return isinstance(value, str) or (isinstance(value, list) and all(isinstance(one, str) for one in value))

    return (
        isinstance(plan, Mapping) and isinstance(plan.get("sizes", {}), Mapping)
        and all(isinstance(plan.get(kind, []), list) for kind in PLAN_LISTS)
        and all(isinstance(entry, Mapping) for kind in PLAN_LISTS for entry in plan.get(kind, []))
        and all(names(entry.get(side)) for entry in plan.get("joins", []) for side in ("a", "b"))
        and all(isinstance(_LABELS[kind](entry), str | None) for kind in PLAN_LISTS for entry in plan.get(kind, []))
    )
