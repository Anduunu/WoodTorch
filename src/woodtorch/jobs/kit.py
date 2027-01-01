from __future__ import annotations

from collections.abc import Collection

from woodtorch.tools import Clamp, DrillDriver, Saw, Tool, Toolbox, Workbench


class Kit:
    """The tools that somebody can use, by the names of the fields in ``Toolbox``, and "saw" for a hand saw.

    "driver" is a drill that can also put screws in. ``only`` names the ones that they really have, if that is fewer.
    """

    def __init__(self, toolbox: Toolbox, saw: Saw | None = None, only: Collection[str] | None = None) -> None:
        self.toolbox = toolbox
        self._tools: dict[str, Tool | None] = {**vars(toolbox), "saw": saw}
        del self._tools["other_benches"], self._tools["other_clamps"]
        if only is not None:
            self._tools = {name: tool for name, tool in self._tools.items() if name in only}
        self._tools["driver"] = self._tools.get("drill") if isinstance(self._tools.get("drill"), DrillDriver) else None
        self.benches: tuple[Workbench, ...] = toolbox.benches if only is None or "bench" in only else ()
        self.clamps: tuple[Clamp, ...] = toolbox.clamps if only is None or "clamp" in only else ()
        self._tools["bench"], self._tools["clamp"] = (next(iter(group), None) for group in (self.benches, self.clamps))

    def __contains__(self, name: str) -> bool:
        return self._tools.get(name) is not None

    def __getitem__(self, name: str) -> Tool:
        return self._tools[name]
