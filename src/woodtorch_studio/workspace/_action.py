from __future__ import annotations

from woodtorch_studio.workspace.action import Action


def _action(description: str, properties: dict | None = None, required=(), *, read_only=False, for_ai=True,
            from_sketch=False):
    schema = {
        "type": "object", "properties": properties or {}, "required": list(required),
        "additionalProperties": False,
    }

    def mark(method):
        method.action = Action(method, description, schema, read_only, for_ai, from_sketch)
        return method

    return mark
