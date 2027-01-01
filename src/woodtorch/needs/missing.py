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
    steps: tuple[str, ...] = ()  # The titles of the tasks that need it.

    def __str__(self) -> str:
        plural = self.tools[0].endswith("s")
        some = "more" if self.more and plural else "some" if plural else "another" if self.more else "some" if self.job == "glue" else "an" if self.tools[0].startswith("F-") else "a"
        names = " or ".join(filter(None, (", ".join(self.tools[:-1]), self.tools[-1])))
        where = ""
        if self.steps:
            others = len(self.steps) - 1
            where = f" It is for the step {self.steps[0]!r}" + (f" and {others} other{'s' if others > 1 else ''}." if others else ".")
        return f"This needs {some} {names}, {self.why}.{where} {self.instead}".strip()
