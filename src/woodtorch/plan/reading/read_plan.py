from __future__ import annotations

import json


def read_plan(text: str) -> dict:
    """Read a saved design. It is only data, so opening one from someone else can't run any code.

    ``text`` is what is in the file. Work saved by the Studio itself, such as a backup of
    ``workspace.json``, will do too: the design is taken out of it. ``build_project`` then says
    whether the plan can be made."""
    try:
        plan = json.loads(text.removeprefix("\ufeff"))  # Some editors put this mark at the start.
    except (ValueError, RecursionError):
        raise ValueError("This isn't a saved design. Look for a file that ends in .json") from None
    if isinstance(plan, dict) and not plan.keys() & {"parts", "design"} and "plan" in plan:
        plan = plan["plan"]
        if plan is None:
            raise ValueError("There is no design in this file, only a room")
    if not isinstance(plan, dict) or not plan.keys() & {"parts", "design"}:
        raise ValueError("This isn't a saved design, because it doesn't say where any parts go")
    return plan
