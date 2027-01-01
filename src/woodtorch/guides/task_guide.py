from __future__ import annotations

from woodtorch.guides.benches.on_benches import on_benches
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.drawing.board_item import board_item
from woodtorch.guides.drawing.picture_scene import picture_scene
from woodtorch.guides.drawing.shortened import shortened
from woodtorch.guides.guide import Guide
from woodtorch.guides.workshop import Workshop
from woodtorch.jobs import Move, Technique
from woodtorch.mesh import screw_mesh
from woodtorch.placement import PlacedBoard
from woodtorch.project import Task
from woodtorch.render import Item
from woodtorch.tools import Clamp

_LONG = 8  # Times its width. Longer pieces are drawn shortened, or they are too thin to see.


class TaskGuide(Guide):
    """Explains a task with the best technique that these tools allow for each of its jobs."""

    step: Task

    def __init__(self, shop: Workshop, step: Task) -> None:
        super().__init__(shop, step)
        self.techniques = step.techniques(shop.kit)
        if None in self.techniques:
            raise ValueError(f"These tools can't do every part of {step.title!r}")

    def _actions(self, technique: Technique, *, verb: str = "") -> list[Action]:
        kit = self.shop.kit
        return [
            Action(verb or move.verb, move.says, picture_scene(move.picture, self.shop, move.tools), tuple(
                tool for name in move.tools for tool in (dict.fromkeys(self._clamps(move)) if name == "clamp" else [kit[name]])
            )) for move in technique.moves
        ]

    def _clamps(self, move: Move) -> tuple[Clamp, ...]:
        """Every clamp that a move takes at once. Without a picture of them, it is two, because one lets the wood turn."""
        if "clamp" not in move.tools:
            return ()
        if move.picture.steady is not None and move.picture.steady.hold.clamps:
            return tuple(move.picture.steady.hold.clamps)
        return tuple(clamp for clamp in self.shop.kit.clamps for _ in range(clamp.count))[: len(move.picture.grips) or 2]

    def clamps(self) -> tuple[Clamp, ...]:
        return max((self._clamps(move) for technique in self.techniques for move in technique.moves), key=len)

    def title(self) -> str:
        return self.step.title

    def badge(self) -> str:
        return f"x{self.step.times}" if self.step.times > 1 else ""

    def place(self) -> str:
        return "On the floor" if self.step.on_floor else on_benches(self.shop.kit.benches[:1])

    def warning(self) -> str:
        return self.step.warning

    def table(self) -> tuple[tuple[str, str], ...]:
        return self.step.table

    def closing(self) -> str:
        return self.step.note

    def needs(self) -> list[Need]:
        pieces = [(f"{self.shop.letter_of(board)}: {name}", count, board) for name, count in self.step.needs for board in [self.shop.project.made[name].board]]
        screws = {(diameter, length): 0 for diameter, length, _ in self.step.screws}
        for diameter, length, count in self.step.screws:
            screws[diameter, length] += count
        return [
            Need(count, label, board_item(PlacedBoard(board if board.length < _LONG * board.width or board.laps else shortened(board))))
            for label, count, board in pieces
        ] + [Need(count, f"screw {size[0]:g} x {size[1]:g} mm", Item(screw_mesh(size[1], size[0]))) for size, count in screws.items() if count]

    def prepare(self) -> list[Action]:
        return self._jobs()[:1]

    def perform(self) -> list[Action]:
        return self._jobs()[1:]

    def _jobs(self) -> list[Action]:
        return [action for technique in self.techniques[: len(self.step.jobs)] for action in self._actions(technique)]

    def repeat(self) -> list[Action]:
        return [] if self.step.repeat is None else self._actions(self.techniques[-2], verb="Repeat")

    def check(self) -> Action:
        return self._actions(self.techniques[-1], verb="Check")[-1]
