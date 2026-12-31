from __future__ import annotations


def _each(description: str, properties: dict, required: tuple[str, ...]) -> dict:
    one = {"type": "object", "properties": properties, "required": list(required), "additionalProperties": False}
    return {"type": "array", "items": one, "description": description}
