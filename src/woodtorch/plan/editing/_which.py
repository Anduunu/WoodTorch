from __future__ import annotations

from collections.abc import Mapping

from woodtorch.plan.editing.lists import PLAN_LISTS, _LABELS
from woodtorch.plan.reading._entries import _entries


def _which(plan: Mapping, kind: str, which: str | int) -> int:
    """Where an entry is in one of a plan's lists, from its label or its number."""
    if kind not in _LABELS:
        raise ValueError(f"There is no list called {kind!r}. Use: {', '.join(PLAN_LISTS)}")
    labels = [_LABELS[kind](entry) for entry in _entries(plan, kind)]
    if not isinstance(which, str):
        if isinstance(which, bool) or which != int(which) or not 1 <= which <= len(labels):
            raise ValueError(f"There is no number {which} in {kind}, which has {len(labels)}. Count from 1")
        return int(which) - 1
    found = [index for index, label in enumerate(labels) if label == which]
    if len(found) == 1:
        return found[0]
    if found:
        numbers = " and ".join(str(index + 1) for index in found)
        raise ValueError(f"Several {kind} are called {which!r}. Say which by its number: {numbers}")
    known = "; ".join(label for label in labels if label) or "none yet"
    raise ValueError(f"There is nothing called {which!r} in {kind}. There are: {known}")
