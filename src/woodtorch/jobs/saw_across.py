from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from woodtorch.board import Board
from woodtorch.cuts import Cut, Practicality
from woodtorch.jobs._between import _between
from woodtorch.jobs._corner import _corner
from woodtorch.jobs._direction import _direction
from woodtorch.jobs._held import _held
from woodtorch.jobs._mm import _mm
from woodtorch.jobs.job import Job
from woodtorch.jobs.kit import Kit
from woodtorch.jobs.move import Move
from woodtorch.jobs.picture import Picture
from woodtorch.jobs.spot import Spot
from woodtorch.jobs.technique import Technique
from woodtorch.placement import PlacedBoard


@dataclass(frozen=True, eq=False)
class SawAcross(Job):
    """Cut a piece off the start of ``board``, square, exactly ``at`` long."""

    board: Board
    at: float
    piece: str  # What to call it, such as "the first leg".

    def techniques(self, kit: Kit) -> Sequence[Technique]:
        guided = self._by_mitre_saw(kit)
        try:
            by_hand = self._by_hand(kit)
        except ValueError:  # It is too short to clamp to a bench, but it may still fit the saw's own clamp.
            if guided is None:
                raise
            by_hand = []
        return [*([] if guided is None else [guided]), *by_hand]

    def _by_mitre_saw(self, kit: Kit) -> Technique | None:
        saw = kit["mitre_saw"] if "mitre_saw" in kit else None
        if saw is None or max(self.at, self.board.length.item() - self.at) < saw.shortest_held:
            return None
        if saw.advice(self.board, Cut("top", "start", self.at)).worst is Practicality.IMPOSSIBLE:
            return None
        part = PlacedBoard(self.board, (-self.at, -self.board.width.item(), 0))
        size, where = (_corner(part, {end: gone, "reference_edge": 0, "top": 0}) for end, gone in (("start", 0), ("start", self.at)))
        at = {"mitre_saw": Spot((0.0, 0.0, 0.0))}
        measure = (size, where, (0.0, -1.0, 0.0), _mm(self.at))
        return Technique((
            Move("Measure", f"Mark {_mm(self.at)} from the squared end for {self.piece}.", Picture(
                boards={"": part}, measures=(measure,), spots={"tape": Spot(where), "pencil": Spot(where)}), ("tape", "pencil")),
            Move("Hold it", "Set the saw square. Push the wood against its fence, with the mark at the edge of the blade and the waste beyond it. Clamp it.",
                 Picture(boards={"": part}, spots=at, focus=self._near(part)), ("bench", "mitre_saw")),
            Move("Saw", f"Saw straight down through it. The saw keeps {self.piece} square.", Picture(boards={"": part}, spots=at, focus=self._near(part)), ("mitre_saw",)),
        ))

    def _by_hand(self, kit: Kit) -> list[Technique]:
        steady, hold, lacks = _held(self.board, "top", self.at, kit, "flat")
        part = steady.part
        start, near, far = (_corner(part, one) for one in (
            {"start": 0, "reference_edge": 0, "top": 0}, {"start": self.at, "reference_edge": 0, "top": 0}, {"start": self.at, "far_edge": 0, "top": 0},
        ))
        across, line, focus = _direction(near, far), ((near, far),), self._near(part)
        measure = Move(
            "Measure", f"Hook the tape on the squared end. Mark {_mm(self.at)} for {self.piece}.",
            Picture(boards={"": part}, measures=((start, near, (0.0, -1.0, 0.0), _mm(self.at)),), spots={"tape": Spot(near), "pencil": Spot(near)}), ("tape", "pencil"),
        )
        saw = Move(
            "Saw", "Saw on the waste side, so that the line stays on the piece you keep. Hold the waste for the last few strokes.",
            Picture(boards={"": part}, steady=steady, lines=line, spots={"saw": Spot(_between(near, far), along=across)}, focus=focus), ("saw",),
        )
        return [Technique((measure, Move("Draw", says, Picture(
            boards={"": part}, lines=line, spots={tool: Spot(near, along=across), "pencil": Spot(far)}, focus=focus), (tool, "pencil")), hold, saw), lacks) for tool, says in (
                ("square", "Hold the square tight against the edge and draw across. Carry the line round the other sides."),
                ("ruler", "Mark the same length on the far edge, and join the marks with the ruler. Carry the line round the other sides."),
        )]

    def _near(self, part: PlacedBoard) -> tuple:
        """The wood on each side of the cut."""
        length = self.board.length.item()
        return tuple(
            _corner(part, {"start": min(max(self.at + away, 0.0), length), edge: 0, level: 0})
            for away in (-120, 120) for edge in ("reference_edge", "far_edge") for level in ("top", "bottom")
        )
