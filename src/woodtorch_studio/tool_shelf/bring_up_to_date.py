from __future__ import annotations

from collections.abc import Mapping

from woodtorch_studio.tool_shelf.is_counted import is_counted

_RENAMED = {"clamp": "F-clamp"}  # Kinds that older versions called something else.


def bring_up_to_date(saved: Mapping) -> None:
    """Bring tools saved by an older version up to date."""
    names = {entry["name"] for entry in saved["tools"]}
    for old, new in _RENAMED.items():
        for entry in saved["tools"]:
            if entry["kind"] == old:
                entry["kind"] = new
                if entry["name"] == old and new not in names:
                    entry["name"] = new
                    for job, name in saved["chosen"].items():
                        if name == old:
                            saved["chosen"][job] = new
    for entry in saved["tools"]:
        if is_counted(entry["kind"]):
            entry.setdefault("have", 2)  # Instructions used to assume this.
