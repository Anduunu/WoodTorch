from __future__ import annotations

from collections.abc import Mapping


def _plain_sizes(sizes: Mapping[str, float]) -> dict[str, float]:
    """With whole numbers written as 600, not 600.0."""
    return {name: int(value) if value == int(value) else value for name, value in sizes.items()}
