from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from woodtorch.board import DIMENSION, OPPOSITE, Board
from woodtorch.cuts import Cut
from woodtorch.jobs._between import _between
from woodtorch.jobs._corner import _corner
from woodtorch.jobs._direction import _direction
from woodtorch.jobs._held import _held
from woodtorch.jobs._mm import _mm
from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.move import Move
from woodtorch.jobs.picture import Picture
from woodtorch.jobs.side_names import SIDE_NAMES
from woodtorch.jobs.spot import Spot
from woodtorch.jobs.technique import Technique
from woodtorch.placement import PlacedBoard
from woodtorch.tools import TenonSaw

_FACES = {"width": ("reference_edge", "far_edge"), "thickness": ("bottom", "top")}


@dataclass(frozen=True, eq=False)
class SawNotch(Job):
    """Take a block out of one end of a board, which leaves a lap. It is sawn as two cuts: the shoulder, then the cheek.

    ``end`` and ``into`` are the faces that the block comes out of, and ``length`` and ``depth`` its sizes, as in ``Lap``.
    ``called`` is what the person calls that end. ``gauge`` says what else marks the sizes, such as an offcut of the
    wood that will sit in the notch.
    """

    board: Board
    end: str
    into: str
    length: float
    depth: float
    called: str = "end"
    gauge: str = ""

    def _notched(self) -> Board:
        """The board afterwards. Any saw that can do it leaves the same shape."""
        saw, whole = TenonSaw(0.5), getattr(self.board, DIMENSION[self.into])
        slotted, _ = saw.cut(self.board, Cut(self.into, self.end, self.length, depth=self.depth, waste=self.end))
        return saw.cut(slotted, Cut(self.end, OPPOSITE[self.into], whole - self.depth, depth=self.length))[0]

    def techniques(self, kit: Kit) -> Sequence[Technique]:
        up = _FACES["thickness" if DIMENSION[self.into] == "width" else "width"][1]  # A side, to lie it down on.
        away = self.board.length.item() - self.length if self.end == "end" else self.length
        edge, stand, lacks = _held(self.board, self.into, away, kit, f"on its {SIDE_NAMES[OPPOSITE[self.into]]}")
        flat, lie, also = _held(self.board, up, away, kit, f"on its {SIDE_NAMES[OPPOSITE[up]]}")
        name, sides = SIDE_NAMES[self.into], (OPPOSITE[up], up)
        beside = "edges" if name == "side" else "sides"  # What is next to the face that it is cut into.

        def on(part, inwards: float, deep: float, side: str):
            return _corner(part, {self.end: inwards, self.into: deep, side: 0})

        shoulder = tuple(on(edge.part, self.length, 0, side) for side in sides)
        depth = tuple(on(flat.part, one, self.depth, up) for one in (0, self.length))
        down = tuple(on(flat.part, self.length, deep, up) for deep in (0, self.depth))
        tip = on(edge.part, 0, 0, sides[0])
        across = _direction(*shoulder)
        focus = tuple(on(edge.part, one, deep, side) for one in (0, self.length + 90) for deep in (0, self.depth * 2) for side in sides)
        below = tuple(on(flat.part, one, deep, side) for one in (0, self.length + 90) for deep in (0, self.depth * 2) for side in sides)
        boards = {"": edge.part}, {"": flat.part}
        mark = Move(
            "Mark", f"On the {name}, mark {_mm(self.length)} from the {self.called}." + (f" {self.gauge}" if self.gauge else ""),
            Picture(boards=boards[0], measures=((tip, shoulder[0], tuple(-one for one in across), _mm(self.length)),), lines=(shoulder,), focus=focus,
                    spots={"pencil": Spot(shoulder[0])}), ("tape", "pencil"),
        )
        deep = Move(
            "Mark", f"On both {beside}, draw a line {_mm(self.depth)} in from the {name}, from the {self.called} to the first line. Shade the waste.",
            Picture(boards=boards[1], lines=(depth, down), focus=below, spots={"pencil": Spot(depth[1])},
                    measures=((down[0], down[1], _direction(depth[0], depth[1]), _mm(self.depth)),)), ("tape", "pencil"),
        )
        first = Move(
            "Saw", f"Saw straight down on the waste side of the line. Stop at the depth line, {_mm(self.depth)} down. Watch both {beside}.",
            Picture(boards=boards[0], steady=edge, lines=(shoulder,), focus=focus,
                    spots={"saw": Spot(_between(on(edge.part, self.length, self.depth * 0.6, sides[0]), on(edge.part, self.length, self.depth * 0.6, sides[1])), along=across)}), ("saw",),
        )
        second = Move(
            "Saw", f"Saw in from the {self.called} along the depth line, on the waste side, until the block drops off.",
            Picture(boards=boards[1], steady=flat, lines=(depth, down), focus=below, spots={"saw": Spot(_between(*depth, 0.3), along=_direction(*depth))}), ("saw",),
        )
        saw = kit["saw"] if "saw" in kit else None
        if saw is not None:
            # The same saw cuts as ``Saw.cut`` makes, which refuses any that it can't.
            waste, whole = self.end, getattr(self.board, DIMENSION[self.into])
            slotted, _ = saw.cut(self.board, Cut(self.into, self.end, self.length, depth=self.depth, waste=waste))
            saw.cut(slotted, Cut(self.end, OPPOSITE[self.into], whole - self.depth, depth=self.length))
        corner = on(flat.part, self.length, self.depth, up)
        rough = Picture(boards={"": PlacedBoard(self._notched(), flat.part.position, flat.part.rotation)}, focus=below)
        clean = Picture(boards=rough.boards, focus=below, spots={"chisel": Spot(corner, away=tuple(-one for one in _direction(*depth)))})
        tidy = (
            Move("Tidy", "Slice off any ridge in the notch with the chisel, a little at a time, until its floor is flat.", clean, ("chisel",)),
            Move("Tidy", "Take off any ridge in the corner with the tip of the saw. Then rub the floor flat with 80 grit paper round a square offcut.", rough),
        )
        square = tuple(
            Move("Draw", f"{how} Carry it down both {beside}.", Picture(
                boards=boards[0], lines=(shoulder,), focus=focus, spots={tool: Spot(shoulder[0], along=across), "pencil": Spot(shoulder[1])}), (tool, "pencil"))
            for tool, how in (("square", f"Square the line across the {name}."), ("ruler", f"Draw the line straight across the {name} with the ruler."))
        )
        return [Technique((mark, line, deep, stand, first, lie, second, last), (*lacks, *also)) for last in tidy for line in square]
