from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor

from woodtorch.guides.cards.action import Action
from woodtorch.guides.cards.need import Need
from woodtorch.guides.colours import GLUE
from woodtorch.guides.drawing._wavy_line import _wavy_line
from woodtorch.guides.drawing.lean import lean
from woodtorch.guides.drawing.tool_item import tool_item
from woodtorch.guides.methods.method import Method
from woodtorch.guides.words._letters import _letters
from woodtorch.mesh import join, strip, vector
from woodtorch.project import JoinStep
from woodtorch.render import Arrow, Item, Scene


class GlueMethod(Method):
    """Spread the glue, press the parts together, then clamp them, because wet glue is slippery."""

    def needs(self, step: JoinStep) -> list[Need]:
        return []

    def actions(self) -> list[Action]:
        setup = self.setup
        beads, areas, tip = [], [], vector(0, 0, 0)
        for connection in setup.connections:
            area = setup.overlap(connection)
            areas.append(area)
            line = _wavy_line(area)
            beads += [strip(p, q, 5, 2.5, GLUE) for p, q in zip(line, line[1:])]
            tip = line[-1]
        line = join(beads)
        # One body with one face, so that only the edge of the whole line is drawn.
        whole = torch.zeros_like(line.faces)
        bead = Item(replace(line, faces=whole, bodies=whole), look="colour")
        under, tops = _letters(setup.shop, setup.under), _letters(setup.shop, setup.tops)
        if setup.top_is_loose:
            items = setup.items(skip=setup.tops)
            move, by = setup.tops, vector(0, 0, 90)
            arrows = [Arrow(p.mean(0) + by * 0.9, p.mean(0) + by * 0.07) for p in areas]
            press = f"Put {tops} back in place and press down hard."
            pressed = bead
        else:
            # The top is already fixed, so the lower part comes in from the side.
            items = setup.items(skip=[n for n in setup.parts if n not in setup.under])
            corners = torch.cat([setup.corners(n) for n in setup.under])
            low, high = corners.amin(0), corners.amax(0)
            move, by = setup.under, vector(0, -(high[1] - low[1]).item() - 60, 0)
            start = vector(((low[0] + high[0]) / 2).item(), low[1].item() - 50, high[2].item())
            arrows = [Arrow(start, start + vector(0, 60, 0))]
            press = f"Slide {under} back under {tops} and press them together hard."
            pressed = replace(bead, mesh=bead.mesh.moved(by))
        bottle = tool_item(self.tools.glue, tip + vector(0, 0, 3), lean(vector(1, 0.5, 0), 35))
        middle = torch.cat(areas).mean(0)
        around = [middle + vector(x, y, 0) for x in (-120, 120) for y in (-90, 90)]
        return [
            Action(
                "Glue",
                f"Spread a thin wavy line of glue on {under}, only where the parts overlap.",
                Scene([*items, bead, bottle], (), [*around, *areas, bottle.mesh.points]),
                (self.tools.glue,),
            ),
            Action(
                "Press",
                press,
                Scene([*setup.items(move=move, by=by), pressed], arrows,
                      [setup.corners(n) for n in (*setup.tops, *setup.under)]),
            ),
            self._clamp(areas),
        ]

    def _clamp(self, areas: list[Tensor]) -> Action:
        setup, spots = self.setup, self.setup.clamp_spots
        joints = len(setup.connections)
        what = {1: "the joint", 2: "both joints"}.get(joints, "the two outer joints")
        if setup.takes_turns:
            what = "one joint" if joints == 2 else "one of the outer joints"
        if all(spot.on_bench for spot in spots):
            what += " to the bench"
        it = "it" if len(spots) == 1 else "them"
        caption = f"Clamp {what}, so that nothing can slide. Wipe off any extra glue."
        if setup.hangs_off_bench:
            caption += f" Let the wood hang over the edge of the bench to fit {it} on."
        elif not setup.benches and any(spot.point[2] < spot.clamp.lower_jaw for spot in spots):
            caption += f" Lift the wood a little to fit {it} on."
        if not setup.screw_tops():
            caption += f" Leave {it} on until the glue is dry."
        elif not setup.first_screws:
            caption += (
                f" There's no room to drill beside {it}, so leave {it} until the glue sets, "
                f"for as long as the bottle says. Then take {it} off."
            )
        clamps = setup.clamps()
        items = setup.items()[len(setup.furniture) if setup.hangs_off_bench else 0 :]
        around = [area + vector(x, y, 0) for area in areas for x in (-90, 90) for y in (-90, 90)]
        return Action(
            "Clamp", caption, Scene([*items, *clamps], (), [*around, *(item.mesh.points for item in clamps)]),
            tuple(dict.fromkeys(spot.clamp for spot in spots)),
        )

    def check(self) -> str:
        return "There are no gaps in the joint."
