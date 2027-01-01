from __future__ import annotations

from collections.abc import Iterable, Mapping

from woodtorch.designs import CountChoice, SizeChoice, find_designs
from woodtorch.plan import plan_sizes
from woodtorch_studio import supplies


def _choices(plan: Mapping, wood: Iterable[Mapping]) -> dict | None:
    """What the person can choose about a design that is made to measure, for the page. ``None`` for any other design."""
    if "design" not in plan:
        return None
    design, given = find_designs()[plan["design"]], {name: value.item() for name, value in plan_sizes(plan).items()}
    worked, wood, choices = design.work_out(**given), list(wood), []
    for choice in design.choices:
        if isinstance(choice, SizeChoice):
            least, most = worked.ranges[choice.name]
            choices.append({"kind": "size", "text": choice.text, "name": choice.name, "axis": choice.axis, "value": worked.values[choice.name], "least": least, "most": most})
        elif isinstance(choice, CountChoice):
            choices.append({
                "kind": "count", "text": choice.text, "name": choice.name, "value": worked.values[choice.name], "given": choice.name in given,
                "options": [{"value": count, "text": text} for count, text in worked.options[choice.name].items()],
            })
        else:
            thickness, width, length = worked.woods[choice.length]
            choices.append({
                "kind": "wood", "text": choice.text, "name": choice.length, "thickness": thickness, "width": width, "length": length, "section": choice.section,
                "options": supplies.woods_for(choice, wood),
            })
    return {"choices": choices, "notes": worked.notes}
