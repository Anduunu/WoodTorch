from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Missing:
    """A job that nothing in the toolbox can do. ``tools`` names those that could."""

    job: str
    tools: tuple[str, ...]
    why: str
    instead: str
    more: bool = False  # Whether they have one, but need another.

    def __str__(self) -> str:
        some = "another" if self.more else "some" if self.job == "glue" else "an" if self.tools[0].startswith("F-") else "a"
        names = " or ".join(filter(None, (", ".join(self.tools[:-1]), self.tools[-1])))
        return f"This needs {some} {names}, {self.why}. {self.instead}"
