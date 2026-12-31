from __future__ import annotations

import math
from collections.abc import Mapping


def check(value: object, schema: Mapping, where: str = "") -> None:
    """Raise ``ValueError`` unless a value fits a schema. Covers what the actions use."""
    kinds = {"object": Mapping, "array": list, "string": str, "number": (int, float), "boolean": bool}
    kind, name = schema.get("type"), where or "This"
    if isinstance(kind, list):  # Any one of these will do.
        if not any(isinstance(value, kinds[one]) for one in kind) or isinstance(value, bool):
            raise ValueError(f"{name} must be a {' or a '.join(kind)}")
        kind = "number" if isinstance(value, (int, float)) else None
    if kind and (not isinstance(value, kinds[kind]) or (kind == "number" and isinstance(value, bool))):
        raise ValueError(f"{name} must be {'an' if kind in ('object', 'array') else 'a'} {kind}")
    if kind == "object":
        known = schema.get("properties", {})
        for key in schema.get("required", ()):
            if key not in value:
                raise ValueError(f"{key!r} is missing")
        for key, one in value.items():
            if key in known:
                check(one, known[key], key.replace("_", " ").capitalize())
            elif not schema.get("additionalProperties", True):
                raise ValueError(f"There is no field called {key!r}. Use: {', '.join(known)}")
    if kind == "array":
        least, most = schema.get("minItems", 0), schema.get("maxItems", math.inf)
        if not least <= len(value) <= most:
            raise ValueError(f"{name} must have {least if least == most else f'{least} to {most}'} things in it, not {len(value)}")
        for index, one in enumerate(value, 1):
            check(one, schema["items"], f"{name} {index}")
    if kind == "number":
        if not math.isfinite(value):
            raise ValueError(f"{name} must be an ordinary number")
        if value <= schema.get("exclusiveMinimum", -math.inf):
            raise ValueError(f"{name} must be more than {schema['exclusiveMinimum']}")
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError(f"{name} must be from {schema.get('minimum', 0):g} to {schema['maximum']:g}")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError(f"{name} must be one of: {', '.join(schema['enum'])}")
    if kind == "string" and not schema.get("minLength", 0) <= len(value.strip()) <= schema.get("maxLength", 10**6):
        raise ValueError(f"{name} must be 1 to {schema.get('maxLength')} letters long")
