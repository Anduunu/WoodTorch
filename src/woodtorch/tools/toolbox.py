from dataclasses import dataclass, field

from woodtorch.tools.clamps.clamp import Clamp
from woodtorch.tools.drill import Drill
from woodtorch.tools.glue_bottle import GlueBottle
from woodtorch.tools.pencil import Pencil
from woodtorch.tools.ruler import Ruler
from woodtorch.tools.screwdriver import Screwdriver
from woodtorch.tools.tape_measure import TapeMeasure
from woodtorch.tools.try_square import TrySquare
from woodtorch.tools.workbenches.folding_workbench import FoldingWorkbench
from woodtorch.tools.workbenches.workbench import Workbench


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
