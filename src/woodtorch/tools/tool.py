import math
from collections.abc import Mapping
from pathlib import Path


class Tool:
    """Base class for every tool.

    Subclasses set ``name``, ``use`` (how to use it, in a sentence), ``cad`` and,
    if there is something to watch out for, ``safety``. Set ``everyday`` for tools
    that are always to hand. The booklet lists those once, at the front, instead of
    on every step. ``kept`` says where it is in a workshop: on the "wall", on "top" of a
    workbench or on the "floor". ``sizes`` describes any attributes, in millimetres, that differ
    from one real tool to another.
    """

    name: str
    use: str
    safety: str = ""
    everyday: bool = False
    kept: str = "wall"
    cad: Path
    label: str = ""  # What its owner calls it.
    sizes: Mapping[str, str] = {}

    def __init__(self, *, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        if cad is not None:
            self.cad = Path(cad)
        if label:
            self.label = label
        for name, value in sizes.items():
            if name not in self.sizes:
                known = ", ".join(self.sizes) or "none"
                raise ValueError(f"A {self.name} has no size called {name!r}. Its sizes: {known}")
            if not (math.isfinite(value) and value > 0):
                raise ValueError(f"The {self.sizes[name].lower()} must be more than zero")
            setattr(self, name, float(value))

    @property
    def model_scale(self) -> tuple[float, float, float]:
        """How much to stretch the CAD model, so that it is drawn at its real size."""
        return (1.0, 1.0, 1.0)

    def part_scale(self, part: str) -> tuple[float, float, float]:
        """How much to stretch one part of the model, for tools that only differ in one part."""
        return self.model_scale

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
