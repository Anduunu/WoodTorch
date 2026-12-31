from __future__ import annotations


def _note(schema: dict, description: str) -> dict:
    return {**schema, "description": description}
