"""What has to be done to build something, apart from the tools that do it.

A ``Job`` says what must result: a hole of some size, a notch, parts that are glued. Its ``techniques`` are the ways to
do that, best first, and ``choose`` takes the first that a ``Kit`` has the tools for. So the same design gives different
instructions to people with different tools, and no size ever changes. ``lacking`` says what to get if there is no way.

To add a tool, give the jobs that it is good for another technique. To add an operation, add a job.
"""

from woodtorch.jobs.act import Act
from woodtorch.jobs.bore import Bore
from woodtorch.jobs.by_hand import ByHand
from woodtorch.jobs.check_diagonals import CheckDiagonals
from woodtorch.jobs.choose import choose
from woodtorch.jobs.copy_marks import CopyMarks
from woodtorch.jobs.drive import Drive
from woodtorch.jobs.fixing import Fixing
from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.lacking import lacking
from woodtorch.jobs.measure import Measure
from woodtorch.jobs.move import Move
from woodtorch.jobs.near import near
from woodtorch.jobs.picture import Picture
from woodtorch.jobs.point import Point
from woodtorch.jobs.press_together import PressTogether
from woodtorch.jobs.repeat_cuts import RepeatCuts
from woodtorch.jobs.saw_across import SawAcross
from woodtorch.jobs.saw_notch import SawNotch
from woodtorch.jobs.side_names import SIDE_NAMES
from woodtorch.jobs.spot import Spot
from woodtorch.jobs.spread_glue import SpreadGlue
from woodtorch.jobs.square_line import SquareLine
from woodtorch.jobs.tap_in import TapIn
from woodtorch.jobs.technique import Technique
from woodtorch.jobs.trim_flush import TrimFlush

__all__ = [
    "SIDE_NAMES",
    "Act",
    "Bore",
    "ByHand",
    "CheckDiagonals",
    "CopyMarks",
    "Drive",
    "Fixing",
    "Job",
    "Kit",
    "Measure",
    "Move",
    "Picture",
    "Point",
    "PressTogether",
    "RepeatCuts",
    "SawAcross",
    "SawNotch",
    "Spot",
    "SpreadGlue",
    "SquareLine",
    "TapIn",
    "Technique",
    "TrimFlush",
    "choose",
    "lacking",
    "near",
]
