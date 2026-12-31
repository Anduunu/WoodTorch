from __future__ import annotations

import math
from collections.abc import Sequence

from torch import Tensor

from woodtorch.board import cot_degrees
from woodtorch.connections import Joint
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.colours import HOLE
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.guides.methods.method import Method
from woodtorch.guides.setup import Setup
from woodtorch.guides.words._marks import _marks
from woodtorch.guides.words.mm import mm
from woodtorch.guides.words.side_name import side_name
from woodtorch.mesh import lathe, screw_mesh, vector
from woodtorch.needs import number
from woodtorch.project import JoinStep
from woodtorch.render import Item, Mark, Measure, Scene, Turn


class ScrewMethod(Method):
    """Mark each place while the parts are dry, drill pilot holes, then drive the screws."""

    def prepare(self) -> list[Action]:
        return [self._mark()]

    def __init__(self, setup: Setup, later: Sequence[Setup] = ()) -> None:
        super().__init__(setup, later)
        self.tops = setup.screw_tops()
        # Clamps stay on until a screw holds each joint, if there is room to drill.
        self.first = setup.first_screws or list(range(len(self.tops)))
        self.clamps = setup.clamps() if setup.first_screws else []
        # Show one that isn't hidden behind the wood, if there is one.
        self.shown = next((i for i in self.first if setup.in_view(self.tops[i][1])), self.first[0])
        joint = self.tops[0][0]
        self.length, self.diameter = (number(v) for v in joint.params[3:])

    def needs(self, step: JoinStep) -> list[Need]:
        count = sum(len(c.screws) for c in step.connections)
        return [
            Need(count, f"screw {self.diameter:g} x {self.length:g} mm",
                 Item(screw_mesh(self.length, self.diameter)))
        ]

    def _distances(self, joint: Joint, top: Tensor):
        """From a mark to the nearest end and edge of the top part."""
        part, pose = joint.parts[0], self.setup.pose
        turned = pose.rotation @ part.rotation.detach().double()
        origin = pose(part.position)
        along, across, _ = ((top - origin) @ turned).tolist()
        width = number(part.board.width)
        to_start = along - across * number(cot_degrees(part.board.start_angle))
        end = number(part.board.length) + across * number(cot_degrees(part.board.end_angle))
        ends = (to_start, -turned[:, 0], -part.rotation[:, 0]), (end - along, turned[:, 0], part.rotation[:, 0])
        edges = (across, -turned[:, 1], -part.rotation[:, 1]), (width - across, turned[:, 1], part.rotation[:, 1])
        return min(ends, key=lambda e: round(e[0], 3)), min(edges, key=lambda e: round(e[0], 3))

    def _mark(self) -> Action:
        """Measure each mark, unless another one is the same distance in."""
        setup, notes = self.setup, []
        focus = [vector(x, y, 0) + top for _, top in self.tops for x in (-90, 90) for y in (-60, 60)]
        groups: dict[tuple[str, int, int], list[str]] = {}
        marks = [top for _, top in self.tops]
        for count, (joint, top) in enumerate(self.tops, 1):
            (end, end_way, end_side), (edge, edge_way, edge_side) = self._distances(joint, top)
            on = setup.shop.letter(next(c.a for c in setup.connections if joint in c.joints))
            key = on, round(end), round(edge)
            if key not in groups:
                notes += [
                    Measure(top, top + end_way * end, -edge_way, mm(end), gap=26, avoid=marks),
                    Measure(top, top + edge_way * edge, -end_way, mm(edge), gap=26, avoid=marks),
                ]
                focus += [top + end_way * (end + 30), top + edge_way * (edge + 30)]
                groups[key] = [
                    f"On {on}, mark {mm(end)} from the {side_name(end_side)} end and "
                    f"{mm(edge)} from the {side_name(edge_side)} edge."
                ]
            else:
                groups[key].append("")
            notes.append(Mark(top, str(count) if len(self.tops) > 1 else ""))
        texts = [
            text[0] + (
                f" Mark {'both' if len(text) == 2 else f'all {len(text)}'} places the same distance in."
                if len(text) > 1 else ""
            )
            for text in groups.values()
        ]
        return Action(
            "Mark", " ".join(texts),
            Scene(setup.items(), notes, focus),  # Close to the marks, as the part may be long.
            (self.tools.tape, self.tools.pencil),
        )

    def _room(self, needed: float, tool: str) -> str:
        first, later = (
            min((one.space_above(top) for one in setups for _, top in one.screw_tops()), default=math.inf)
            for setups in ([self.setup], self.later)
        )
        space = min(first, later)
        if space >= needed:
            return ""
        start = "Only" if first < needed else "Later ones have only"
        return f" {start} {space:.0f} mm of space above, so use a short {tool}."

    def _close_up(self, tool: Item) -> list[Tensor]:
        top = self.tops[self.shown][1]
        around = [top + vector(x, y, z) for x in (-110, 110) for y in (-70, 70) for z in (-30, 0)]
        return [*around, tool.mesh.points]

    def actions(self) -> list[Action]:
        setup, tools = self.setup, self.tools
        top = self.tops[self.shown][1]
        many = len(self.first) > 1
        hole = lathe([(self.diameter * 0.45, 0), (self.diameter * 0.45, 0.5)], HOLE, 16)
        holes = [Item(hole.moved(self.tops[i][1]), look="colour") for i in self.first if i != self.shown]
        rest = [i for i in range(len(self.tops)) if i not in self.first]
        near = [i for i in rest if (self.tops[i][1] - top).norm() < 200]
        waiting = [Mark(self.tops[i][1], str(i + 1)) for i in near]
        towards_you = axes(vector(0.35, 0.94, 0), vector(-0.94, 0.35, 0), vector(0, 0, 1))
        # The bit is shown part of the way into the wood.
        drill = tool_item(tools.drill, top - vector(0, 0, 14), towards_you)
        stick_out = self.length * 0.45
        screw = Item(screw_mesh(self.length, self.diameter).moved(top + vector(0, 0, stick_out - self.length)))
        driver = tool_item(tools.screwdriver, top + vector(0, 0, stick_out))
        handle = top + vector(0, 0, stick_out + 150)
        them = "each mark" if many else "the mark"
        clamps, off = self.clamps, ""
        if clamps:
            off = f" Then take the clamp{'s' if len(clamps) > 1 else ''} off"
            off += (
                "." if not rest else ", and drill and screw the other mark." if len(rest) == 1
                else f", and drill and screw the other {len(rest)} marks."
            )
        if rest:
            them = f"{_marks(self.first)}, clear of the clamp{'s' if len(clamps) > 1 else ''}"
        if setup.takes_turns:
            off = ""  # It moves to the next joint instead.
        return [
            Action(
                "Drill",
                f"Drill a thin pilot hole {self.length:.0f} mm deep at {them}. Tape on the bit shows when to stop."
                + self._room(tools.drill.length, "drill"),
                Scene([*setup.items(), *clamps, *holes, drill], waiting, self._close_up(drill)),
                (tools.drill,),
            ),
            Action(
                "Screw",
                f"Turn {'each screw' if many else 'the screw'} clockwise until its head is level with the wood."
                + self._room(tools.screwdriver.length + self.length, "screwdriver") + off,
                Scene([*setup.items(), *clamps, *holes, screw, driver], [Turn(handle, 34), *waiting], self._close_up(driver)),
                (tools.screwdriver,),
            ),
            *([self._move_clamp()] if setup.takes_turns else []),
        ]

    def _move_clamp(self) -> Action:
        """With only one clamp, hold the second joint once a screw holds the first."""
        setup = self.setup
        now, clamps = setup.screws_in_turn(1), setup.clamps(1)
        rest = len(self.tops) - len(self.first) - len(now)
        caption = (
            f"Move the clamp to the other {'joint' if len(setup.connections) == 2 else 'outer joint'}. Drill and screw "
            f"{_marks(now)} in the same way. Then take the clamp off"
        )
        caption += f", and drill and screw the other {'mark' if rest == 1 else f'{rest} marks'}." if rest else "."
        around = [self.tops[i][1] + vector(x, y, 0) for i in now for x in (-110, 110) for y in (-90, 90)]
        return Action(
            "Move", caption,
            Scene([*setup.items(), *clamps], [Mark(self.tops[i][1], str(i + 1)) for i in now],
                  [*around, *(item.mesh.points for item in clamps)]),
        )

    def check(self) -> str:
        return "Every screw head is level with the wood."
