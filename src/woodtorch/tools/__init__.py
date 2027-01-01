"""Tools that work on boards, and the benches they are used on.

Every tool has its own CAD model, a STEP file in millimetres. The model's origin
is the point that does the work, such as the tip of a drill bit, and +z points
away from the wood. To add a brand's tool, subclass the general one and set
``cad``, or describe your own: ``Drill(label="My drill", length=180)``. Any tool
also takes ``cad="path/to/model.step"``.
"""

from woodtorch.tools.chisel import Chisel
from woodtorch.tools.clamps.clamp import Clamp
from woodtorch.tools.clamps.quick_clamp import QuickClamp
from woodtorch.tools.clamps.usual_clamps import CLAMPS
from woodtorch.tools.drill import Drill
from woodtorch.tools.drill_bits import DrillBits
from woodtorch.tools.drill_driver import DrillDriver
from woodtorch.tools.glue_bottle import GlueBottle
from woodtorch.tools.hammer import Hammer
from woodtorch.tools.models import MODELS
from woodtorch.tools.pencil import Pencil
from woodtorch.tools.ruler import Ruler
from woodtorch.tools.saws.band_saw import BandSaw
from woodtorch.tools.saws.mitre_saw import MitreSaw
from woodtorch.tools.saws.rank_saws import rank_saws
from woodtorch.tools.saws.saw import Saw
from woodtorch.tools.saws.tenon_saw import TenonSaw
from woodtorch.tools.screwdriver import Screwdriver
from woodtorch.tools.tape_measure import TapeMeasure
from woodtorch.tools.tool import Tool
from woodtorch.tools.toolbox import Toolbox
from woodtorch.tools.try_square import TrySquare
from woodtorch.tools.workbenches.folding_workbench import FoldingWorkbench
from woodtorch.tools.workbenches.table import Table
from woodtorch.tools.workbenches.workbench import Workbench

__all__ = [
    "CLAMPS",
    "MODELS",
    "BandSaw",
    "Chisel",
    "Clamp",
    "Drill",
    "DrillBits",
    "DrillDriver",
    "FoldingWorkbench",
    "GlueBottle",
    "Hammer",
    "MitreSaw",
    "Pencil",
    "QuickClamp",
    "Ruler",
    "Saw",
    "Screwdriver",
    "Table",
    "TapeMeasure",
    "TenonSaw",
    "Tool",
    "Toolbox",
    "TrySquare",
    "Workbench",
    "rank_saws",
]
