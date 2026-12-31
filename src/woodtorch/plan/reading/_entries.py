from __future__ import annotations

from collections.abc import Mapping, Sequence


def _entries(plan: Mapping, key: str) -> Sequence:
    entries = plan.get(key, [])
    if not isinstance(entries, Sequence) or isinstance(entries, str):
        raise ValueError(f"{key!r} must be a list")
    return entries
