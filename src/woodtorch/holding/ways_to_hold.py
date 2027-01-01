from __future__ import annotations

from woodtorch.holding.way import Way
from woodtorch.tools import CLAMPS, FoldingWorkbench, Table, Toolbox


def ways_to_hold(toolbox: Toolbox) -> list[Way]:
    """Every way to hold wood in two places, best first.

    Those that only use the toolbox come first. The others need something that isn't in it,
    which ``missing_tools`` explains.
    """
    benches = toolbox.benches or (FoldingWorkbench(), Table())
    pairs = [(clamp, clamp) for clamp in toolbox.clamps if clamp.count > 1]
    if not pairs and len(toolbox.clamps) > 1:
        pairs = [toolbox.clamps[:2]]  # One each of two kinds.
    to_get = [(clamp, clamp) for clamp in (*toolbox.clamps, *CLAMPS) if (clamp, clamp) not in pairs]
    owned = [way for bench in benches for way in (Way(bench), *(Way(bench, pair) for pair in pairs))]
    return owned + [Way(bench, pair) for pair in to_get for bench in benches]
