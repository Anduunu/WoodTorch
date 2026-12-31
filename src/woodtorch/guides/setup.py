from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property

import torch
from torch import Tensor

from woodtorch.clamping import ClampSpot, Solid, all_inside, clamps_needed, find_spot, outline, shared_area
from woodtorch.connections import Joint
from woodtorch.connections._depth import _depth
from woodtorch.guides._inside import _inside
from woodtorch.guides.drawing.axes import axes
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.guides.drawing.wood import wood
from woodtorch.guides.pose import Pose
from woodtorch.guides.workshop import Workshop
from woodtorch.mesh import vector
from woodtorch.placement import PlacedBoard
from woodtorch.project import Connection
from woodtorch.render import TOWARDS_VIEWER, Item
from woodtorch.tools import Clamp, Workbench


@dataclass(frozen=True, eq=False)
class Setup:
    """Connections made together, laid out with ``tops`` above ``under``."""

    shop: Workshop
    connections: tuple[Connection, ...]
    pose: Pose
    parts: dict[str, PlacedBoard]
    new: tuple[str, ...]
    places: tuple[tuple[Workbench, float, float], ...]  # Each bench and its middle. Empty if on the floor.
    held_by: tuple[Clamp, ...]  # What holds the joints while the glue is wet, if there is any.
    furniture: tuple[Item, ...] = field(default=())

    @property
    def benches(self) -> tuple[Workbench, ...]:
        return tuple(bench for bench, _, _ in self.places)

    @property
    def tops(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.a for c in self.connections))

    @property
    def under(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(c.b for c in self.connections))

    @property
    def top_is_loose(self) -> bool:
        """Whether the top part can be lifted off. If not, the lower part slides out."""
        return self.tops[0] in self.new

    def corners(self, name: str) -> Tensor:
        return self.pose(self.parts[name].corners)

    def items(
        self, *, skip: Sequence[str] = (), move: Sequence[str] = (), by: Tensor | None = None
    ) -> list[Item]:
        """The parts, with this step's in bright colours and labelled."""
        busy = (*self.tops, *self.under)
        items = list(self.furniture)
        for name in self.parts:
            if name in skip:
                continue
            corners = self.corners(name)
            if by is not None and name in move:
                corners = corners + by
            label = f"{self.shop.letter(name)}#{name}" if name in busy else ""
            items.append(wood(corners, label, bright=name in busy))
        return items

    def overlap(self, connection: Connection) -> Tensor:
        """The corners of the area where the two parts meet."""
        joint = connection.joints[0]
        a, b = (
            self.pose(part.faces[face].corners) for part, face in zip(joint.parts, joint.faces)
        )
        return shared_area(a, b)

    def screw_tops(self) -> list[tuple[Joint, Tensor]]:
        """Each screw, with the point where its head ends up."""
        tops = []
        for joint in (s for c in self.connections for s in c.screws):
            point = torch.stack(torch.broadcast_tensors(*joint.params[:3])).detach().double()
            into = joint.parts[0].faces[joint.faces[0]].normal.detach()
            through = _depth(joint.parts[0], point, -into).detach()
            tops.append((joint, self.pose(point - into * through)))
        return tops

    @cached_property
    def _clamping(self) -> tuple[list[tuple[Connection, ClampSpot]], bool]:
        """Which joints to clamp and where, and whether they must hang over the edge of the bench."""
        if not any(joint.kind == "glue" for c in self.connections for joint in c.joints):
            return [], False  # Only wet glue slides about.
        wood_in_the_way = [Solid.around(self.corners(name)) for name in self.parts]
        benches = []
        for bench, x, y in self.places:
            half = vector(bench.top_length / 2, bench.top_width / 2, 0)
            corners = torch.stack([vector(x, y, 0) + half * vector(*sign, 0) for sign in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            benches.append(replace(Solid.around(corners), low=-bench.top_thickness))

        def reached(clamp: Clamp, benches: Sequence[Solid]) -> list[tuple[Connection, ClampSpot]]:
            found = []
            for c in self.connections:
                screws = [point for joint, point in self.screw_tops() if joint in c.joints]
                spot = find_spot(
                    self.overlap(c), self.corners(c.a)[:, 2].max().item(), self.corners(c.b)[:, 2].min().item(),
                    wood_in_the_way, benches, screws, clamp=clamp,
                )
                # Before a clamp can move on, a screw must hold the joint.
                if spot is not None and (not self.takes_turns or any(spot.clear_of(point) for point in screws)):
                    found.append((c, spot))
            return found

        def find(benches: Sequence[Solid]) -> list[tuple[Connection, ClampSpot]]:
            first = reached(self.held_by[0], benches)
            second = first if self.held_by[-1] is self.held_by[0] else reached(self.held_by[-1], benches)
            if clamps_needed(len(self.connections)) == 1:
                return first[:1]
            # The outer two hold the rest.
            pairs = [(a, b) for a in first for b in second if a[0] is not b[0]]
            return list(max(pairs, key=lambda pair: (pair[0][1].point - pair[1][1].point).norm().item(), default=()))

        clamped = find(benches)
        return (clamped, False) if clamped or not benches else (find(()), True)

    @property
    def takes_turns(self) -> bool:
        """Whether there is only one clamp for two joints, so that it holds each of them in turn."""
        return bool(self.held_by) and len(self.held_by) < clamps_needed(len(self.connections))

    @cached_property
    def turns(self) -> list[list[tuple[Connection, ClampSpot]]]:
        """The joints clamped at the same time, each with where its clamp goes."""
        clamped = self._clamping[0]
        if not self.takes_turns:
            return [clamped]

        def hidden(one: tuple[Connection, ClampSpot]) -> bool:
            points = [point for joint, point in self.screw_tops() if joint in one[0].joints and one[1].clear_of(point)]
            return not any(self.in_view(point) for point in points)

        return [[one] for one in sorted(clamped, key=hidden)]  # Start with one that is easy to see.

    @property
    def clamp_spots(self) -> list[ClampSpot]:
        """Where the clamps go first."""
        return [spot for _, spot in self.turns[0]]

    @property
    def hangs_off_bench(self) -> bool:
        return self._clamping[1]

    @cached_property
    def first_screws(self) -> list[int]:
        """Which screws to put in while the clamps are on. The rest are under a clamp.

        Empty if a joint has none, so the glue must set and the clamps come off before drilling.
        """
        tops = self.screw_tops()
        if self.takes_turns:
            return self.screws_in_turn(0)
        free = [i for i, (_, point) in enumerate(tops) if all(spot.clear_of(point) for spot in self.clamp_spots)]
        held = all(any(tops[i][0] in c.joints for i in free) for c in self.connections if c.screws)
        return free if held else []

    def screws_in_turn(self, turn: int) -> list[int]:
        """Which screws hold one joint, so that its clamp can move to the next."""
        ((connection, spot),) = self.turns[turn]
        return [i for i, (joint, point) in enumerate(self.screw_tops()) if joint in connection.joints and spot.clear_of(point)]

    def clamps(self, turn: int = 0) -> list[Item]:
        return [
            tool_item(
                spot.clamp, spot.point,
                axes(spot.inwards, torch.linalg.cross(vector(0, 0, 1), spot.inwards), vector(0, 0, 1)),
                slide={"upper jaw": vector(0, 0, spot.gap - spot.clamp.model_gap)},
            )
            for _, spot in self.turns[turn]
        ]

    def in_view(self, point: Tensor) -> bool:
        """Whether a tool standing at this point can be seen past the wood."""
        steps = torch.linspace(5, 600, 60, dtype=torch.float64)
        line = point + vector(0, 0, 60) + steps[:, None] * vector(*TOWARDS_VIEWER)
        for solid in (Solid.around(self.corners(name)) for name in self.parts):
            level = (line[:, 2] > solid.low) & (line[:, 2] < solid.high)
            if (level & all_inside(solid.outline, line)).any():
                return False
        return True

    def space_above(self, point: Tensor) -> float:
        """Free height above a point before another part gets in the way."""
        space = math.inf
        for name in self.parts:
            corners = self.corners(name)
            low = corners[:, 2].min().item()
            if low > point[2] + 1 and _inside(outline(corners), point):
                space = min(space, low - point[2].item())
        return space
