from __future__ import annotations


def _sizes(query: dict[str, str]) -> dict[str, float | str]:
    return {name: value if name == "wood" else float(value) for name, value in query.items()}
