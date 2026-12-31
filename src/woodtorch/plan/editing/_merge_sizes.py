from __future__ import annotations

from collections.abc import Mapping


def _merge_sizes(old: Mapping, given: Mapping) -> dict:
    """Change, add or (with ``None``) remove sizes. A size can only use those before it, so
    new ones go just before the next old one in ``given``, or at the end."""
    merged, new = dict(old), {}
    for name, value in given.items():
        if value is None:
            if name not in merged:
                raise ValueError(f"There is no size called {name!r} to remove")
            del merged[name]
        elif name in merged:
            merged[name] = value
            earlier = list(merged).index(name)
            entries = list(merged.items())
            merged = dict([*entries[:earlier], *new.items(), *entries[earlier:]])
            new = {}
        else:
            new[name] = value
    return {**merged, **new}
