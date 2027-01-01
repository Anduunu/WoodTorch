from __future__ import annotations

from torch import Tensor

from woodtorch.board import cot_degrees
from woodtorch.guides.benches.level_with import level_with
from woodtorch.guides.benches.on_benches import on_benches
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.colours import TAPE
from woodtorch.guides.drawing._tip import _tip
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.hold_items import hold_items
from woodtorch.guides.drawing.lean import lean
from woodtorch.guides.drawing.piece_item import piece_item
from woodtorch.guides.drawing.shortened import shortened
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.guides.drawing.wood import wood
from woodtorch.guides.guide import Guide
from woodtorch.guides.words.mm import mm
from woodtorch.guides.workshop import Workshop
from woodtorch.mesh import block, join, strip, vector
from woodtorch.needs import number, uses_square
from woodtorch.placement import PlacedBoard
from woodtorch.project import CutStep
from woodtorch.render import RED_PENCIL, Item, Measure, Note, Scene
from woodtorch.tools import Clamp, Tool, Workbench

_UNSUPPORTED = 400.0  # How far a board may stick out past a bench before its end needs a rest.


class CutGuide(Guide):
    """Measure, draw the line, hold the wood, saw, repeat, check."""

    step: CutStep

    def __init__(self, shop: Workshop, step: CutStep) -> None:
        super().__init__(shop, step)
        if not step.saw.by_hand:
            raise ValueError(
                f"WoodTorch can't explain how to use a {step.saw.name} yet, because its instructions are for holding the "
                "wood still and moving the saw. Make this cut with a TenonSaw instead"
            )
        board, piece = step.board, step.piece
        _, self.rest = step.saw.cut(board, piece.length, piece.end_angle)
        self.width, self.thick = number(board.width), number(board.thickness)
        self.near, self.far = number(piece.length), number(piece.far_length)
        self.start_far = self.width * number(cot_degrees(board.start_angle))
        self.end_far = self.start_far + self.far
        self.square = uses_square(step, self.tools)
        self.waste = step.name is None
        self.hold = step.hold
        self.bench = self.hold.bench
        self.rest_is_longer = self._bench_x() > self.near
        self.support, self.support_x = self._find_support()
        self.letter = "" if self.waste else shop.letter_of(piece)

    # Pieces of the scene. The board's near corner is at x = 0, y = 0.

    def _wood(self, cut: bool = False) -> list[Item]:
        gap = 0.0 if not cut else 40.0
        board = self.step.board
        kerf = number(board.length) - self.near - number(self.rest.length)
        piece = PlacedBoard(self.step.piece, (-gap, 0, 0)).corners
        rest = PlacedBoard(self.rest, (self.near + kerf, 0, 0)).corners
        return [
            wood(piece, self.letter, bright=not self.waste), wood(rest, bright=self.waste)
        ]

    def _bench_x(self) -> float:
        """The middle of the bench, with the cut just off its end."""
        return self.hold.middle[0].item()

    def _find_support(self) -> tuple[Workbench | None, float]:
        """A second bench for the far end of a long board, and where its middle goes."""
        away = 1 if self.rest_is_longer else -1
        tip = number(self.step.board.length) if self.rest_is_longer else 0.0
        end = self._bench_x() + away * self.bench.top_length / 2
        if (tip - end) * away <= _UNSUPPORTED:
            return None, 0.0
        for other in level_with(self.bench, self.tools.benches):
            half = other.top_length / 2
            # Under the end of the board, but clear of the first bench.
            return other, away * max((tip * away) - half, end * away + 40 + half)
        return None, 0.0

    def _bench(self) -> list[Item]:
        """The bench, holding the longer side of the board, and any support for its end."""
        items = hold_items(self.hold, self.width)
        if self.support is not None:
            middle = vector(self.support_x, self.width / 2, 0)
            items.append(tool_item(self.support, middle, hide=("front pegs", "back pegs")))
        return items

    def clamps(self) -> tuple[Clamp, ...]:
        return self.hold.clamps

    def _focus(self, *extra: Tensor, tight: bool = False) -> list[Tensor]:
        low = min(self.near, self.end_far) - 90 if tight else 0.0
        high = max(self.near, self.end_far) + 90
        corners = [vector(x, y, z) for x in (low, high) for y in (0, self.width) for z in (0, 50)]
        return [*corners, *extra]

    def _measures(self) -> list[Note]:
        z = self.thick
        notes: list[Note] = [
            Measure(vector(0, 0, z), vector(self.near, 0, z), vector(0, -1, 0), mm(self.near))
        ]
        if not self.square:
            notes.append(
                Measure(
                    vector(self.start_far, self.width, z), vector(self.end_far, self.width, z),
                    vector(0, 1, 0), mm(self.far),
                )
            )
        return notes

    def _tape(self) -> list[Item]:
        z, end = self.thick, self.near + 22
        return [
            Item(join([block((-1.5, 3, z - 9), (0, 19, z + 1), TAPE),
                       block((0, 3, z), (end + 2, 19, z + 0.6), TAPE)])),
            tool_item(self.tools.tape, vector(end, 11, z)),
        ]

    def _line(self, start: float = 0.0, end: float = 1.0) -> Item:
        a, b = vector(self.near, 0, self.thick), vector(self.end_far, self.width, self.thick)
        return Item(strip(a + (b - a) * start, a + (b - a) * end, 2.6, 0.4, RED_PENCIL), outline=False, look="colour")

    def _pencil(self, along: float) -> Item:
        x = self.near + (self.end_far - self.near) * along
        tip = vector(x, self.width * along, self.thick)
        return tool_item(self.tools.pencil, tip, lean(vector(1, 0.3, 0), 28))

    # The pattern.

    def place(self) -> str:
        return on_benches([self.bench])

    def title(self) -> str:
        if self.waste:
            return f"Trim the end{'s' if len(self.step.sources) > 1 else ''} of {self.step.stock}"
        return f"Cut {self.step.name} ({self.letter})"

    def badge(self) -> str:
        return f"x{self.step.times}" if self.step.times > 1 else ""

    def needs(self) -> list[Need]:
        return [Need(len(self.step.sources), self.step.stock, piece_item(shortened(self.step.board)))]

    def prepare(self) -> list[Action]:
        tools = self.tools
        if self.square:
            measure = f"Hook the tape on the end. Mark {mm(self.near)}."
            guide = tool_item(tools.square, vector(self.near, 0, self.thick))
            draw = "Hold the square tight against the edge. Draw a line across."
            guide_tool: Tool = tools.square
        else:
            measure = f"Mark {mm(self.near)} on the near edge and {mm(self.far)} on the far edge."
            across = vector(self.end_far - self.near, self.width, 0)
            across = across / across.norm()
            towards_rest = vector(across[1].item(), -across[0].item(), 0)
            middle = vector((self.near + self.end_far) / 2, self.width / 2, self.thick)
            guide = tool_item(
                tools.ruler, middle, axes(-across, towards_rest, vector(0, 0, 1))
            )
            draw = "Join the two marks with a straight line."
            guide_tool = tools.ruler
        ticks = [self._line(0.55, 0.9)] if self.square else [self._line(0, 0.2), self._line(0.8, 1)]
        tape, marker = self._tape(), self._pencil(0.75 if self.square else 0.95)
        return [
            Action(
                "Measure", measure,
                Scene([*self._bench(), *self._wood(), *ticks, *tape, marker], self._measures(),
                      self._focus(tape[1].mesh.points)),
                (tools.tape, tools.pencil),
            ),
            Action(
                "Draw", draw,
                Scene([*self._bench(), *self._wood(), self._line(0, 0.8), guide, self._pencil(0.8)], (),
                      self._focus(guide.mesh.points, tight=True)),
                (guide_tool, tools.pencil),
            ),
        ]

    def perform(self) -> list[Action]:
        bench = self.bench
        items = [*self._bench(), *self._wood(), self._line()]
        hold = Action(
            "Hold it",
            ("Clamp the wood in two places" if self.hold.clamps else "Grip the wood")
            + ", with the line just past the end of the bench."
            + (" Rest the far end on your other bench." if self.support is not None else ""),
            Scene(items, (), [vector(*p) for p in self._hold_corners()]),
            (bench, *([self.support] if self.support is not None else []), *dict.fromkeys(self.hold.clamps)),
        )
        across = vector(self.end_far - self.near, self.width, 0)
        across = across / across.norm()
        level = axes(across, vector(-across[1].item(), across[0].item(), 0), vector(0, 0, 1))
        kerf = number(self.step.saw.kerf) / 2
        middle = vector((self.near + self.end_far) / 2 + kerf, self.width / 2, self.thick * 0.45)
        saw = tool_item(self.step.saw, middle, level @ _tip(8))
        caption = (
            "Saw along the line. Throw the small piece away." if self.waste
            else f"Saw just past the line, so that the whole line stays on {self.letter}."
        )
        cut = Action(
            "Saw", caption,
            Scene([*items, saw], (), self._focus(saw.mesh.points, tight=True)),
            (self.step.saw,),
        )
        return [hold, cut]

    def _hold_corners(self):
        half, away = self.bench.top_length / 2, 1 if self.rest_is_longer else -1
        edge = self._bench_x() - away * half
        inside = edge + away * 2 * half
        if self.support is not None:
            inside = self.support_x + away * self.support.top_length / 2
        ends = (min(edge - 60, inside), max(edge + 60, inside))
        return [(x, y, z) for x in ends for y in (-120, self.width + 120) for z in (-120, 40)]

    def repeat(self) -> list[Action]:
        times, each = self.step.times, [source.times for source in self.step.sources]
        if times < 2:
            return []
        tape = self._tape()
        done = wood(PlacedBoard(self.step.piece, (0, -self.width - 60, 0)).corners, f"{self.letter}#1")
        if max(each) == 1:
            others = "other board" if times == 2 else f"other {times - 1} boards"
            caption = (
                f"Trim the {others} in the same way." if self.waste
                else f"Cut {self.letter} from {'the' if times == 2 else 'each of the'} {others} too."
            )
        else:
            again = "again" if times == 2 else f"until you have {times}"
            caption = f"Cut {self.letter or 'it'} {again}. Always measure from the new end."
            if len(each) > 1:
                caption += " When a board is too short, start the next."
        return [Action(
            "Repeat", caption,
            Scene([*self._wood(), done, *tape], self._measures()[:1],
                  self._focus(tape[1].mesh.points, done.mesh.points)),
            (self.tools.tape,),
        )]

    def check(self) -> Action:
        if self.waste:
            return Action(
                "Check", "The end is now at an angle, ready for the next cut.",
                Scene(self._wood(cut=True), (), self._focus(tight=True)),
            )
        items, spacing = [], self.width + max(25.0, self.width * 0.3)
        for i in range(self.step.times):
            corners = PlacedBoard(self.step.piece, (0, i * spacing, 0)).corners
            items.append(wood(corners, f"{self.letter}#{i}"))
        caption = (
            f"Check that it is {mm(self.near)} long. Write {self.letter} on it."
            if self.step.times == 1
            else f"Hold them side by side. They must be the same length. Write {self.letter} on each."
        )
        return Action("Check", caption, Scene(items, self._measures()[:1]), (self.tools.pencil,))
