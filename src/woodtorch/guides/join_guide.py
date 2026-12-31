from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from woodtorch.clamping import lying
from woodtorch.guides.benches.level_with import level_with
from woodtorch.guides.benches.on_benches import on_benches
from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.drawing.piece_item import piece_item
from woodtorch.guides.drawing.tool_item import IDENTITY, tool_item
from woodtorch.guides.guide import Guide
from woodtorch.guides.methods.by_kind import METHODS
from woodtorch.guides.methods.glue_method import GlueMethod
from woodtorch.guides.pose import Pose
from woodtorch.guides.setup import Setup
from woodtorch.guides.words._describe_level import _describe_level
from woodtorch.guides.words._describe_sloping import _describe_sloping
from woodtorch.guides.words._letters import _letters
from woodtorch.guides.words.mm import mm
from woodtorch.guides.words.side_name import side_name
from woodtorch.guides.workshop import Workshop
from woodtorch.mesh import lathe, vector
from woodtorch.needs import number
from woodtorch.placement import PlacedBoard
from woodtorch.project import Connection, JoinStep
from woodtorch.render import Arrow, Item, Measure, Note, Scene
from woodtorch.tools import Clamp, Workbench

_WIDEST_GAP = 1000.0  # Between two benches with work across them.


class JoinGuide(Guide):
    """Line the parts up, then follow each method, repeat along the row and on the other side, check.

    ``rows`` has a row of setups, one for each copy, or two rows if the sides are done separately.
    """

    step: JoinStep

    def __init__(self, shop: Workshop, step: JoinStep) -> None:
        super().__init__(shop, step)
        first = step.connections[0]
        done: list[Connection] = []
        self.rows: list[list[Setup]] = []
        for row in step.rows:
            self.rows.append([])
            for group in row:
                self.rows[-1].append(self._lay_out(group, done))
                done += group
        if not all(setup.benches for row in self.rows for setup in row):
            # It gets too big for the bench on the way, so do it all on the floor.
            self.rows = [[replace(one, places=(), furniture=()) for one in row] for row in self.rows]
        self.first = self.rows[0][0]
        kinds = {joint.kind for joint in first.joints}
        unknown = kinds - set(METHODS)
        if unknown:
            raise ValueError(f"There is no guide yet for joining with: {', '.join(unknown)}")
        self.methods = [
            method(self.first, self.rows[0][1:]) for kind, method in METHODS.items() if kind in kinds
        ]

    def _lay_out(self, connections: tuple[Connection, ...], done: Sequence[Connection]) -> Setup:
        """Turn the work so that you press, drill and screw straight down.

        ``done`` has the joints already made in this step.
        """
        shop, joint = self.shop, connections[0].joints[0]
        names = {n for c in connections for n in (c.a, c.b)}
        present = shop.joined_to(*names, also=done)
        # Mirrored sides made separately may not be joined up yet.
        parts = {n: p for n, p in shop.project.parts.items() if n in present}
        up = -joint.parts[0].faces[joint.faces[0]].normal.detach().double()
        rotation = lying(up)
        corners = torch.cat([p.corners for p in parts.values()]).detach().double() @ rotation.mT
        low, high = corners.amin(0), corners.amax(0)
        shift = -(low + high) / 2
        shift[2] = -low[2]
        length, width, height = (high - low).tolist()
        pose = Pose(rotation, shift)
        places = self._choose_benches(parts, pose, (length, width, height))
        furniture = tuple(
            tool_item(bench, vector(x, y, 0), hide=("front pegs", "back pegs")) for bench, x, y in places
        )
        new = tuple(n for n in parts if shop.joined_to(n, also=done) == {n} and n in names)
        return Setup(shop, connections, pose, parts, new, tuple(places), self.step.clamps, furniture)

    def _choose_benches(
        self, parts: dict[str, PlacedBoard], pose: Pose, size: tuple[float, float, float]
    ) -> list[tuple[Workbench, float, float]]:
        """Which benches to work on, and where the middle of each goes. An empty list means the floor."""
        benches, (length, width, height) = self.tools.benches, size
        for bench in benches:
            if bench.fits(length, width, height):
                return [(bench, 0.0, 0.0)]
        for i, first in enumerate(benches):
            if height > first.max_work_height:
                continue
            for second in level_with(first, benches[i + 1 :]):
                # Side by side under wide work, or end to end under long work.
                apart_y = max(width, first.top_width + second.top_width)
                apart_x = max(length, first.top_length + second.top_length)
                beside = [
                    (first, 0.0, (first.top_width - apart_y) / 2), (second, 0.0, (apart_y - second.top_width) / 2),
                ]
                in_line = [
                    (first, (first.top_length - apart_x) / 2, 0.0), (second, (apart_x - second.top_length) / 2, 0.0),
                ]
                overhang = 1.5 if height <= 100 else 1.0  # The same as on one bench.
                shortest, narrowest = min(first.top_length, second.top_length), min(first.top_width, second.top_width)
                if (
                    length <= shortest * overhang
                    and apart_y - first.top_width - second.top_width <= _WIDEST_GAP
                    and self._is_held_up(parts, pose, beside)
                ):
                    return beside
                if (
                    width <= narrowest * overhang
                    and apart_x - first.top_length - second.top_length <= _WIDEST_GAP
                    and self._is_held_up(parts, pose, in_line)
                ):
                    return in_line
        return []

    def _is_held_up(self, parts: dict[str, PlacedBoard], pose: Pose, places) -> bool:
        """Whether everything at the bottom rests on both benches, or is balanced on one.

        Parts that are already joined count as one thing.
        """
        waiting = set(parts)
        while waiting:
            group = self.shop.joined_to(next(iter(waiting))) & set(parts)
            waiting -= group
            low = [c for c in (pose(parts[n].corners) for n in group) if c[:, 2].min() < 1]
            if not low:
                continue  # It lies on top of something else.
            boxes = [(c[c[:, 2] < 1].amin(0).tolist(), c[c[:, 2] < 1].amax(0).tolist()) for c in low]
            everything = torch.cat([pose(parts[n].corners) for n in group])
            middle = ((everything.amin(0) + everything.amax(0)) / 2).tolist()
            touching, balanced = 0, False
            for bench, x, y in places:
                left, right = x - bench.top_length / 2, x + bench.top_length / 2
                front, back = y - bench.top_width / 2, y + bench.top_width / 2
                touching += any(
                    min(b[0], right) - max(a[0], left) > 20 and min(b[1], back) - max(a[1], front) > 20
                    for a, b in boxes
                )
                balanced |= left < middle[0] < right and front < middle[1] < back
            if not balanced and touching < 2:
                return False
        return True

    # The pattern.

    def _plain_name(self, name: str) -> str:
        mirror, repeat = self.step.mirror, self.step.repeat
        for side in (mirror.side, mirror.other_side) if mirror is not None else ():
            name = name.removeprefix(f"{side} ")
        return name[:-2] if repeat is not None and repeat.applies_to(name) else name

    def title(self) -> str:
        def label(names: Sequence[str]) -> str:
            labels = (f"{self._plain_name(n)} ({self.shop.letter(n)})" for n in names)
            return " and ".join(dict.fromkeys(labels))

        setup = self.first
        if setup.top_is_loose or setup.under[0] not in setup.new:
            return f"Join {label(setup.tops)} to {label(setup.under)}"
        return f"Join {label(setup.under)} to {label(setup.tops)}"

    def badge(self) -> str:
        count = sum(len(row) for row in self.rows)
        return "" if count == 1 else f"x{count}{', mirrored' if len(self.rows) > 1 else ''}"

    def clamps(self) -> tuple[Clamp, ...]:
        return tuple(spot.clamp for spot in self.first.clamp_spots)

    def place(self) -> str:
        setup = self.first
        where = on_benches(setup.benches) if setup.benches else "On the floor"
        on_its_side = not setup.benches and setup.pose.rotation[2, 2] < 0.999
        return f"{where}, lying on its side" if on_its_side else where

    def needs(self) -> list[Need]:
        counts: dict[str, int] = {}
        for setup in (one for row in self.rows for one in row):
            for name in setup.new:
                key = self.shop.letter(name)
                counts[key] = counts.get(key, 0) + 1
        needs = [
            Need(n, self.shop.pieces[key].name, piece_item(self.shop.pieces[key].piece, key))
            for key, n in counts.items()
        ]
        return needs + [need for method in self.methods for need in method.needs(self.step)]

    def warning(self) -> str:
        advice = min((c.advice for c in self.step.connections), key=lambda one: one.worst)
        parts = [f"{advice.reason} {advice.fix}"] if advice.fix else []
        return " ".join(parts + ([self.step.note] if self.step.note else []))

    def _line_up(self, setup: Setup) -> tuple[str, Scene]:
        """Say and show where the new parts go."""
        shop, tops, under = setup.shop, setup.tops, setup.under
        on, above, first = _letters(shop, under), _letters(shop, tops), setup.corners(tops[0])
        slides = not setup.top_is_loose and under[0] in setup.new
        caption = f"Slide {on} under {above}." if slides else f"Lay {above} on {on}."
        notes: list[Note] = []
        new_under = [n for n in under if n in setup.new]
        turned = setup.pose.rotation @ setup.parts[tops[0]].rotation.detach().double()
        if new_under:
            # Say where each lower part sits against the first part above it.
            for name in new_under:
                words, more = _describe_level(setup.corners(name), first, setup.pose)
                caption += f" {shop.letter(name)} is {' and '.join(words)} of {shop.letter(tops[0])}."
                notes += more
        elif turned[:, 0].abs().max() > 0.9999:
            old = torch.cat([setup.corners(n) for n in under])
            words, notes = _describe_level(first, old, setup.pose)
            caption += f" {above} is {' and '.join(words)} of {on}."
        else:
            fixed = torch.cat([setup.corners(n) for n in setup.parts if n not in tops])
            words, notes = _describe_sloping(first, fixed, setup.pose)
            caption += f" {words}"
        by = None
        if not notes and setup.top_is_loose:
            # Nothing to measure, so show the part on its way down instead.
            by = vector(0, 0, 110)
            for connection in setup.connections:
                spot = setup.overlap(connection).mean(0)
                notes.append(Arrow(spot + by * 0.95, spot + by * 0.07))
        focus = [setup.corners(n) for n in setup.parts]
        return caption, Scene(setup.items(move=tops, by=by), notes, focus)

    def prepare(self) -> list[Action]:
        caption, scene = self._line_up(self.first)
        if any(isinstance(m, GlueMethod) for m in self.methods):
            caption += " Draw around the joint, so that you can find the place again."
        tools = (self.tools.tape, self.tools.pencil) if any(
            isinstance(n, Measure) for n in scene.notes
        ) else ()
        line_up = Action("Line up", caption, scene, (*self.first.benches, *tools))
        return [line_up, *(action for method in self.methods for action in method.prepare())]

    def perform(self) -> list[Action]:
        return [action for method in self.methods for action in method.actions()]

    def repeat(self) -> list[Action]:
        actions, row = [], self.rows[0]
        if len(row) > 1:
            actions.append(self._along_the_row())
        if len(self.rows) > 1:
            other = self.rows[1]
            scene = self._row_scene(other) if len(other) > 1 else self._line_up(other[0])[1]
            turn = "Turn it over and do" if set(row[-1].parts) & set(other[0].parts) else "Do"
            again = "it all again" if len(other) > 1 else "the same"
            actions.append(Action(
                "Repeat", f"{turn} {again} for the {self.step.mirror.other_side} side. "
                "It is a mirror image, so look carefully.", scene,
            ))
        return actions

    def _shares_a_part(self) -> bool:
        """Whether every copy is joined to the same part, so that you must measure how far apart they go."""
        return not all(map(self.step.repeat.applies_to, (*self.first.tops, *self.first.under)))

    def _along_the_row(self) -> Action:
        row, by = self.rows[0], vector(*map(number, self.step.repeat.by))
        others = "the other one" if len(row) == 2 else f"the other {len(row) - 1}"
        caption, tools = f"Do the same with {others}", ()
        second = row[1]
        if self.first.top_is_loose and not second.top_is_loose and second.under[0] in second.new:
            top = _letters(self.shop, second.tops)
            caption += f", sliding {'it' if len(row) == 2 else 'each one'} under {top}"
        if self._shares_a_part():
            ways = [by * axis for axis in IDENTITY if (by * axis).norm() > 0.5]
            words = " and ".join(f"{mm(way.norm().item())} nearer the {side_name(way)}" for way in ways)
            caption += f". " + (
                f"It goes {words}." if len(row) == 2 else f"Each one goes {words} than the last."
            )
            tools = (self.tools.tape,)
        elif set(self.first.parts) & set(row[-1].parts):
            caption += f". Work from the {side_name(-by)} to the {side_name(by)}."
        else:
            caption += "."
        return Action("Repeat", caption, self._row_scene(row), tools)

    def _row_scene(self, row: list[Setup]) -> Scene:
        """Everything after the first in a row, and how far apart they go."""
        last, repeat = row[-1], self.step.repeat
        shown = replace(last, connections=tuple(
            c for setup in row[1:] for c in setup.connections if {c.a, c.b} <= set(last.parts)
        ))
        name = next(n for n in (*row[0].under, *row[0].tops) if repeat.applies_to(n))
        notes: list[Note] = []
        if self._shares_a_part():
            here, there = last.corners(name).amin(0), last.corners(repeat.rename(name, 1)).amin(0)
            here[2] = there[2] = max(last.corners(n)[:, 2].max().item() for n in last.parts)
            for axis in (0, 1):
                end = here.clone()
                end[axis] = there[axis]
                size = (end - here).norm().item()
                if size > 0.5:
                    away = vector(0, -1, 0) if axis == 0 else vector(-1, 0, 0)
                    notes.append(Measure(here, end, away, mm(size), gap=48))  # Clear of the letters.
        return Scene(shown.items(), notes, [last.corners(n) for n in last.parts])

    def check(self) -> Action:
        caption = " ".join(method.check() for method in self.methods)
        # Show everything as it ends up, side by side if it isn't all joined together yet.
        finished: list[Setup] = []
        for row in reversed(self.rows):
            made = [c for setup in row for c in setup.connections]
            for setup in reversed(row):
                if not any(set(setup.parts) & set(other.parts) for other in finished):
                    connections = tuple(c for c in made if {c.a, c.b} <= set(setup.parts))
                    finished.insert(0, replace(setup, connections=connections))
        items = []
        for index, setup in enumerate(finished):
            corners = torch.cat([setup.corners(n) for n in setup.parts])
            depth = (corners[:, 1].max() - corners[:, 1].min()).item()
            offset = vector(0, -index * (depth + 90), 0)
            for item in setup.items()[len(setup.furniture) :]:
                label = f"{item.label}#{index}" if item.label else ""
                items.append(replace(item, mesh=item.mesh.moved(offset), label=label))
            head = lathe([(self._head(setup), 0), (self._head(setup), 0.6)], (0.86, 0.70, 0.30), 18)
            items += [Item(head.moved(top + offset)) for _, top in self._tops(setup)]
        return Action("Check", caption, Scene(items))

    @staticmethod
    def _tops(setup: Setup):
        return setup.screw_tops()

    @staticmethod
    def _head(setup: Setup) -> float:
        tops = setup.screw_tops()
        return number(tops[0][0].params[4]) if tops else 1.0
