from __future__ import annotations

import json
from collections.abc import Mapping


def plan_text(plan: Mapping) -> str:
    """A design as text, to save in a file. ``read_plan`` reads it again."""
    return json.dumps(plan, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
