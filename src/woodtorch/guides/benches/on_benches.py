from __future__ import annotations

from collections.abc import Sequence

from woodtorch.tools import Workbench


def on_benches(benches: Sequence[Workbench]) -> str:
    names = [bench.name for bench in benches]
    if len(names) == 1:
        return f"On the {names[0]}"
    if names[0] == names[1]:
        return f"Across two {names[0]}{'es' if names[0].endswith('ch') else 's'}"
    return f"Across the {names[0]} and the {names[1]}"
