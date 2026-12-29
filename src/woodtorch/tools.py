"""Tools that work on boards, and the benches they are used on.

Every tool has its own CAD model, a STEP file in millimetres. The model's origin
is the point that does the work, such as the tip of a drill bit, and +z points
away from the wood. To add a brand's tool, subclass the general one and set
``cad``, or describe your own: ``Drill(label="My drill", length=180)``. Any tool
also takes ``cad="path/to/model.step"``.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch

from woodtorch._tensors import Number, as_tensors, require
from woodtorch.board import Board, cot_degrees
from woodtorch.operation import Operation


MODELS = Path(__file__).parent / "models"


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


class TapeMeasure(Tool):
    """The origin is where the tape leaves the case. The tape runs along -x."""

    name = "tape measure"
    use = "Hook the end over the wood and read the number at your mark."
    kept = "top"
    everyday = True
    cad = MODELS / "tape_measure.step"


class Pencil(Tool):
    name = "pencil"
    use = "Keep it sharp. A thin line is an accurate line."
    everyday = True
    cad = MODELS / "pencil.step"


class TrySquare(Tool):
    """The blade draws along +y from the origin, and the stock runs along -x."""

    name = "try square"
    use = "Press the thick part against the edge of the wood, then draw along the thin part."
    everyday = True
    cad = MODELS / "try_square.step"


class Ruler(Tool):
    """The drawing edge runs along x, centred on the origin."""

    name = "ruler"
    use = "Line it up with both marks, then draw along it."
    everyday = True
    cad = MODELS / "ruler.step"


class Drill(Tool):
    name = "drill"
    use = "Hold it upright and let the bit do the work."
    safety = "Wear eye protection. Keep your other hand away from where the bit could come out."
    cad = MODELS / "drill.step"
    length = 205.0  # Space needed above the wood, including the bit.
    sizes = {"length": "Length, including the bit"}


class Screwdriver(Tool):
    name = "screwdriver"
    use = "Push down firmly as you turn, so that it doesn't slip."
    cad = MODELS / "screwdriver.step"
    length = 220.0
    sizes = {"length": "Length"}


class GlueBottle(Tool):
    name = "wood glue"
    use = "A thin wavy line is enough. Wipe off any that squeezes out."
    kept = "top"
    cad = MODELS / "glue_bottle.step"


class Clamp(Tool):
    """An F-clamp. Its jaws slide along a bar, and a screw tightens them.

    The origin is on the lower jaw, with the bar at -x. The upper jaw is ``model_gap`` above
    it, and the model's parts whose names start with "upper jaw" slide to fit the work.

    ``clamping.py`` uses the sizes here to find where a clamp fits. Those along x are measured
    from the middle of the pads, and must match the model.

    ``count`` is how many you have. Two are enough for any step, and with only one, some
    joints are clamped in turn.
    """

    name = "F-clamp"
    use = "Slide the jaw down to the wood, then turn the handle until nothing can move."
    cad = MODELS / "clamp.step"
    model_gap = 50.0
    opens = 140.0  # The most wood that fits between the pads.
    pad = 13.0  # The radius of a pad.
    reach, bar_back, back = 86.0, 108.0, 108.0  # The front and back of the bar, and the back of everything.
    lower_jaw, upper_jaw, handle = 30.0, 48.0, 155.0  # How far each sticks out from the wood.

    def __init__(self, *, count: int = 2, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(cad=cad, label=label, **sizes)
        if count != int(count) or count < 1:
            raise ValueError("The number of clamps must be a whole number, and at least 1")
        self.count = int(count)

    @property
    def bar_length(self) -> float:
        """How far the bar goes above the lower pad."""
        return self.opens + 50


class QuickClamp(Clamp):
    """A bar clamp that is tightened with one hand, by squeezing a trigger."""

    name = "quick-release clamp"
    use = "Push the jaw up to the wood, then squeeze the trigger until nothing can move. A small lever lets go."
    cad = MODELS / "quick_clamp.step"
    opens = 300.0
    pad = 15.0
    reach, bar_back, back = 80.0, 108.0, 200.0
    lower_jaw, upper_jaw, handle = 38.0, 78.0, 78.0
    sizes = {"opens": "Widest opening"}

    def __init__(self, *, count: int = 2, cad: str | Path | None = None, label: str = "", **sizes: float) -> None:
        super().__init__(count=count, cad=cad, label=label, **sizes)
        self.name = f"{self.opens:g} mm quick-release clamp"  # They are sold by this size.

    @property
    def bar_length(self) -> float:
        return self.opens + 100

    def part_scale(self, part: str) -> tuple[float, float, float]:
        # Longer ones have the same jaws on a longer bar.
        if part != "bar" or self.cad != type(self).cad:
            return (1.0, 1.0, 1.0)
        return (1.0, 1.0, self.bar_length / (type(self).opens + 100))


CLAMPS = (Clamp(), QuickClamp(opens=300), QuickClamp(opens=450))  # The usual ones, smallest first.


class Workbench(Tool):
    """Base class for whatever the work is done on.

    ``top_length`` runs along x and ``top_width`` along y, in millimetres. The
    model's origin is the centre of the top surface.
    """

    top_length: float
    top_width: float
    top_thickness: float
    kept = "floor"
    max_work_height = 400.0  # Anything taller is awkward to reach on a bench.
    sizes = {
        "top_length": "Length of the top",
        "top_width": "Width of the top",
        "top_thickness": "Thickness of the top",
    }

    @property
    def model_scale(self) -> tuple[float, float, float]:
        # The packaged models match the class's own sizes. Other models are left alone.
        general = type(self)
        if self.cad != general.cad:
            return (1.0, 1.0, 1.0)
        return (self.top_length / general.top_length, self.top_width / general.top_width, 1.0)

    def grips(self, width: float) -> bool:
        """Whether the bench itself can hold a board of this width, without clamps."""
        return False

    def fits(self, length: float, width: float, height: float) -> bool:
        """Whether an assembly can be worked on here, rather than on the floor.

        Flat work may stick out by up to a quarter of the bench at each side.
        """
        if height > self.max_work_height:
            return False
        overhang = 1.5 if height <= 100 else 1.0
        return length <= self.top_length * overhang and width <= self.top_width * overhang


class FoldingWorkbench(Workbench):
    """A folding A-frame bench whose top is a pair of jaws with pegs.

    The model's parts called "front pegs" and "back pegs" slide along y to grip
    the edges of a board. As modelled, they grip at y = 0.
    """

    name = "folding workbench"
    use = "Turn the handles until the pegs grip both edges of the wood."
    safety = "Check that the legs are locked open before you lean on it."
    cad = MODELS / "folding_workbench.step"
    top_length = 610.0
    top_width = 240.0
    top_thickness = 25.0
    max_grip = 200.0
    sizes = {**Workbench.sizes, "max_grip": "Widest board it can grip"}

    def grips(self, width: float) -> bool:
        return width <= self.max_grip


class Table(Workbench):
    """A big, sturdy table. It can't grip the wood, so clamps are needed."""

    name = "sturdy table"
    use = "Clamp the wood down near the edge. Protect the top with scrap wood."
    cad = MODELS / "table.step"
    top_length = 1400.0
    top_width = 700.0
    top_thickness = 30.0


@dataclass(frozen=True)
class Toolbox:
    """The tools used in the instructions. Swap any of them for your own.

    Use ``None`` for a tool that you don't have, such as ``Toolbox(clamp=None)``.
    ``missing_tools`` then says whether a project needs it.

    If you have more than one bench, put the rest in ``other_benches``. Each step uses the
    first that suits it, starting with ``bench``, and long or wide work goes across two.
    In the same way, ``other_clamps`` has any more kinds of clamp.
    """

    bench: Workbench | None = field(default_factory=FoldingWorkbench)
    tape: TapeMeasure | None = field(default_factory=TapeMeasure)
    pencil: Pencil | None = field(default_factory=Pencil)
    square: TrySquare | None = field(default_factory=TrySquare)
    ruler: Ruler | None = field(default_factory=Ruler)
    clamp: Clamp | None = field(default_factory=Clamp)
    drill: Drill | None = field(default_factory=Drill)
    screwdriver: Screwdriver | None = field(default_factory=Screwdriver)
    glue: GlueBottle | None = field(default_factory=GlueBottle)
    other_benches: tuple[Workbench, ...] = ()
    other_clamps: tuple[Clamp, ...] = ()

    @property
    def benches(self) -> tuple[Workbench, ...]:
        return (() if self.bench is None else (self.bench,)) + tuple(self.other_benches)

    @property
    def clamps(self) -> tuple[Clamp, ...]:
        return (() if self.clamp is None else (self.clamp,)) + tuple(self.other_clamps)

    def clamp_for(self, thickness: float) -> Clamp | None:
        """The first clamp that opens wide enough for this much wood and bench."""
        return next((clamp for clamp in self.clamps if clamp.opens >= thickness), next(iter(self.clamps), None))

    def bench_for_sawing(self, width: float) -> Workbench | None:
        """The first bench that can hold a board of this width, by itself or with clamps."""
        able = [bench for bench in self.benches if self.clamps or bench.grips(width)]
        return next(iter(able or self.benches), None)


class TenonSaw(Tool):
    """A hand saw for straight cuts across a board.

    ``kerf`` is the width of the cut in millimetres, measured square to the blade.
    In the model, the blade runs along x with the handle at -x.
    """

    name = "tenon saw"
    use = "Start with a few gentle pulls towards you, then use long, light strokes."
    safety = "Keep your fingers well away from the line."
    cad = MODELS / "tenon_saw.step"

    def __init__(self, kerf: Number, *, cad: str | Path | None = None, label: str = "") -> None:
        super().__init__(cad=cad, label=label)
        (self._kerf,) = as_tensors(kerf)
        require((self._kerf > 0) & self._kerf.isfinite(), "Saw kerf must be positive and finite")
        self._kerf_input = kerf

    @property
    def kerf(self) -> torch.Tensor:
        return self._kerf

    def cut(self, board: Board, at: Number, angle: Number = 90.0) -> tuple[Board, Board]:
        """Cut through ``board`` and return ``(piece, offcut)``.

        ``piece`` measures exactly ``at`` along the reference edge, so the whole
        kerf comes out of the offcut. ``angle`` follows the convention in
        ``Board``. The recorded operation is ``"saw_cut"`` with params
        ``(at, angle, kerf)``.
        """
        # Convert the original kerf so that a plain number follows the board's dtype.
        at, angle, kerf = as_tensors(at, angle, self._kerf_input, like=board.length)
        require((angle > 0) & (angle < 180), "Cut angle must be between 0 and 180 degrees")

        # An angled blade removes more than its kerf along the edge.
        kerf_along_edge = kerf / torch.sin(torch.deg2rad(angle))
        offcut_length = board.length - at - kerf_along_edge

        piece_far = at + board.width * (cot_degrees(angle) - cot_degrees(board.start_angle))
        offcut_far = offcut_length + board.width * (
            cot_degrees(board.end_angle) - cot_degrees(angle)
        )
        fits = (at > 0) & (piece_far > 0) & (offcut_length > 0) & (offcut_far > 0)
        require(fits, "Cut must pass through both long edges and leave wood on each side")

        operation = Operation("saw_cut", (board,), (at, angle, kerf))
        shared = {"width": board.width, "thickness": board.thickness, "wood": board.wood}
        piece = Board._from_operation(
            operation, 0, length=at, start_angle=board.start_angle, end_angle=angle, **shared
        )
        offcut = Board._from_operation(
            operation, 1, length=offcut_length, start_angle=angle, end_angle=board.end_angle, **shared
        )
        return piece, offcut
